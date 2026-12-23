/*
 * hexrex_ufs.h — Bounded-RAM UFS 4.0 Direct Streaming Engine & LRU Expert Slab Cache
 *
 * Designed for Samsung Galaxy Z Fold8 Ultra (12 GB LPDDR5X, UFS 4.0, 6 GB RAM ceiling):
 *   1. Zero-RAM-pinning UFS streaming for multi-GB Engram 3-gram tables (up to 11.5+ GB)
 *      via pread() + posix_fadvise(POSIX_FADV_RANDOM / POSIX_FADV_DONTNEED) — avoids
 *      mmap page-cache bloat and O_DIRECT alignment overhead on Android UFS 4.0.
 *   2. Strictly bounded LRU Expert Slab Cache for 30B-class MoE (256 experts x 40 layers),
 *      enforcing hard RAM cap (<= 6 GiB total) and Unsigned PD DMA-BUF cap (<= 2.80 GiB).
 */
#ifndef HEXREX_UFS_H
#define HEXREX_UFS_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <pthread.h>
#include "hexrex_types.h"
#include "hexrex_fastrpc.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Bounded O(1) Zero-Copy LRU Slab Cache for UFS-Streamed MoE Experts
 *    - O(1) doubly-linked hash bucket chains (ZERO ht_rebuild on eviction!)
 *    - pread() executes OUTSIDE the global mutex for concurrent QD=8 UFS IOPS
 *    - DMA-BUF-backed arena (hexrex_ufs_cache_init_shared) enables zero-copy
 *      CDSP Arena Slot 2 direct expert execution (ZERO slab memcpy!)
 * ============================================================================ */
typedef struct {
    uint64_t key;        /* (layer << 32) | expert_id */
    uint8_t *data;       /* Resident slab buffer */
    int32_t prev;        /* LRU doubly-linked list prev */
    int32_t next;        /* LRU doubly-linked list next */
    int32_t ht_prev;     /* Hash bucket doubly-linked chain prev */
    int32_t ht_next;     /* Hash bucket doubly-linked chain next */
    int32_t ht_bucket;   /* Active bucket index (-1 if not hashed) */
    uint32_t pin_count;  /* > 0 while pinned for in-flight DSP execution */
    bool valid;
    bool loading;        /* true while a thread is streaming pread() without mu */
} hexrex_slab_slot_t;

typedef struct {
    int fd;
    uint64_t base_offset;
    size_t slab_bytes;       /* Fixed byte size per expert slab */
    size_t slot_stride;      /* 128B-aligned byte stride between resident slots */
    uint32_t num_slots;      /* floor(ram_budget / slot_stride) */
    size_t ram_budget_bytes;

    hexrex_dsp_session_t *dsp; /* Non-NULL if arena is DMA-BUF shared with CDSP */
    uint8_t *arena;            /* Contiguous arena: num_slots * slot_stride */
    size_t arena_bytes;
    int arena_fd;              /* DMA-BUF fd when dsp != NULL, else -1 */
    hexrex_slab_slot_t *slots;
    int32_t lru_head;          /* Most recently used */
    int32_t lru_tail;          /* Least recently used */

    /* O(1) separate-chaining hash table: power-of-2 bucket heads (-1 empty) */
    uint32_t ht_mask;
    int32_t *ht_heads;

    /* Live telemetry counters */
    uint64_t hits;
    uint64_t misses;
    uint64_t bytes_read;
    double read_sec;
    bool evict_page_cache;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} hexrex_ufs_cache_t;

int hexrex_ufs_cache_init(hexrex_ufs_cache_t *c, int fd, size_t slab_bytes, size_t ram_budget_bytes,
                          bool evict_page_cache);
int hexrex_ufs_cache_init_shared(hexrex_ufs_cache_t *c, hexrex_dsp_session_t *dsp, int fd, size_t slab_bytes,
                                 size_t ram_budget_bytes, bool evict_page_cache);
void hexrex_ufs_cache_free(hexrex_ufs_cache_t *c);

/* Copy-out fetch (thread-safe, pread outside mutex, O(1) eviction) */
int hexrex_ufs_cache_read_copy(hexrex_ufs_cache_t *c, uint32_t layer, uint32_t expert, uint64_t file_offset,
                               void *dst_buf);

/* Zero-copy pin/unpin: returns resident slot index + pointer (guaranteed un-evicted until unpin!). */
int hexrex_ufs_cache_pin_slot(hexrex_ufs_cache_t *c, uint32_t layer, uint32_t expert, uint64_t file_offset,
                              uint32_t *out_slot_idx, const uint8_t **out_ptr);
void hexrex_ufs_cache_unpin_slot(hexrex_ufs_cache_t *c, uint32_t slot_idx);

/* Parallel QD=N batch pin: streams all missing unique experts concurrently via pread()
 * outside mutex, then flushes DMA-BUF once so CDSP Arena Slot 2 reads zero-copy! */
int hexrex_ufs_cache_pin_batch(hexrex_ufs_cache_t *c, uint32_t layer, const uint32_t *experts,
                               const uint64_t *file_offsets, uint32_t count, uint32_t *out_slot_idxs,
                               const uint8_t **out_ptrs);
void hexrex_ufs_cache_unpin_batch(hexrex_ufs_cache_t *c, const uint32_t *slot_idxs, uint32_t count);

double hexrex_ufs_cache_hit_rate(const hexrex_ufs_cache_t *c);

/* ============================================================================
 * 2. Direct UFS 4-bit Engram 3-gram Table Container (.hxen)
 *    On-disk format: 4096-byte aligned header + `num_slots` packed 4-bit rows.
 *    Each row holds `head_dim` values quantized in symmetric group-32 4-bit:
 *      per group of 32: [uint16_t fp16 scale] + [16 bytes packed int4 nibbles] = 18 bytes.
 *    Zero bytes of the table are ever mmap'd or pinned in RAM!
 * ============================================================================ */
#define HXEN_MAGIC   0x4E455848u /* 'HXEN' */
#define HXEN_VERSION 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t num_heads;       /* e.g. 8 hash heads per 3-gram */
    uint32_t head_dim;        /* e.g. 256 (multiple of 32) -> 8 * 256 = 2048 hidden! */
    uint64_t num_slots;       /* Total rows per head (or shared hash table slots) */
    uint32_t row_bytes;       /* (head_dim / 32) * 18 bytes */
    uint32_t flags;
    uint64_t data_offset;     /* 4096-byte aligned start of table */
    uint64_t table_bytes;     /* Total byte size on UFS (can be 11.5+ GB!) */
} hxen_header_t;

typedef struct {
    int fd;
    hxen_header_t hdr;
    bool evict_page_cache;
    uint64_t lookups;
    uint64_t bytes_read;
    double read_sec;
} hexrex_engram_ufs_t;

/* Deterministic 64-bit trigram hash for head h */
uint64_t hexrex_engram_hash3(int32_t t0, int32_t t1, int32_t t2, uint32_t head_idx);

/* Quantize/dequantize a single group-32 4-bit Engram row (head_dim must be multiple of 32) */
void hexrex_engram_quant_row(uint8_t *dst_row, const float *src_f32, uint32_t dim);
void hexrex_engram_dequant_row(float *dst_f32, const uint8_t *src_row, uint32_t dim);

int hexrex_engram_open(hexrex_engram_ufs_t *e, const char *path, bool evict_page_cache);
void hexrex_engram_close(hexrex_engram_ufs_t *e);

/* Stream `num_heads` 4-bit rows directly from UFS in parallel (QD=num_heads) and
 * dequantize concatenated output into `out_vec[num_heads * head_dim]` (FP32). */
int hexrex_engram_lookup(hexrex_engram_ufs_t *e, int32_t t0, int32_t t1, int32_t t2, float *out_vec);

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_UFS_H */
