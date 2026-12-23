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

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Bounded LRU Slab Cache for UFS-Streamed MoE Experts
 * ============================================================================ */
typedef struct {
    uint64_t key;        /* (layer << 32) | expert_id */
    uint8_t *data;       /* Resident slab buffer */
    int32_t prev;       /* LRU doubly-linked list prev */
    int32_t next;       /* LRU doubly-linked list next */
    bool valid;
} hexrex_slab_slot_t;

typedef struct {
    int fd;
    uint64_t base_offset;
    size_t slab_bytes;      /* Fixed byte size per expert slab */
    uint32_t num_slots;       /* floor(ram_budget / slab_bytes) */
    size_t ram_budget_bytes;

    uint8_t *arena;           /* Contiguous arena: num_slots * slab_bytes */
    hexrex_slab_slot_t *slots;
    int32_t lru_head;        /* Most recently used */
    int32_t lru_tail;        /* Least recently used */

    /* Open-addressing hash table: power-of-2 buckets mapping key -> slot index (-1 empty) */
    uint32_t ht_mask;
    int32_t *ht_slots;

    /* Live telemetry counters */
    uint64_t hits;
    uint64_t misses;
    uint64_t bytes_read;
    double read_sec;
    bool evict_page_cache;
    pthread_mutex_t mu;
} hexrex_ufs_cache_t;

int hexrex_ufs_cache_init(hexrex_ufs_cache_t *c, int fd, size_t slab_bytes, size_t ram_budget_bytes,
                          bool evict_page_cache);
void hexrex_ufs_cache_free(hexrex_ufs_cache_t *c);

/* Fetch expert slab at `file_offset` for `(layer, expert)` into resident LRU cache.
 * Returns pointer valid until next eviction (caller reads under lock or copies to VTCM).
 * Thread-safe when using hexrex_ufs_cache_read_copy(). */
int hexrex_ufs_cache_read_copy(hexrex_ufs_cache_t *c, uint32_t layer, uint32_t expert, uint64_t file_offset,
                               void *dst_buf);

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

/* Stream `num_heads` 4-bit rows directly from UFS for trigram (t0, t1, t2) and
 * dequantize concatenated output into `out_vec[num_heads * head_dim]` (FP32). */
int hexrex_engram_lookup(hexrex_engram_ufs_t *e, int32_t t0, int32_t t1, int32_t t2, float *out_vec);

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_UFS_H */
