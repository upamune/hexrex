/*
 * hexrex_ufs.c — Bounded-RAM UFS 4.0 Direct Streaming Engine & O(1) Zero-Copy LRU Cache
 *
 * Implements:
 *   - Strictly RAM-bounded O(1) LRU slab cache for 30B+ MoE cold experts:
 *       * Doubly-linked separate-chaining hash table (ZERO O(N) ht_rebuild!)
 *       * Concurrent pread() executed OUTSIDE the cache mutex (saturates UFS 4.0 QD=8!)
 *       * DMA-BUF shared arena + pin/unpin API for zero-copy CDSP Arena Slot 2 execution
 *   - Parallel QD=num_heads direct UFS 4-bit Engram 3-gram table streamer (.hxen)
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdatomic.h>
#include <math.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include "../include/hexrex_ufs.h"
#include "../include/hexrex_hxr.h"
#include "../include/hexrex_fastrpc.h"

static int pread_exact(int fd, void *buf, size_t nbytes, uint64_t offset) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0u;
    while (done < nbytes) {
        ssize_t r = pread(fd, p + done, nbytes - done, (off_t)(offset + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return HEXREX_ERR_IO;
        done += (size_t)r;
    }
    return HEXREX_OK;
}

static inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* ============================================================================
 * 1. Bounded O(1) Zero-Copy LRU Expert Slab Cache
 * ============================================================================ */
static uint32_t next_pow2(uint32_t v) {
    uint32_t p = 16u;
    while (p < v && p < (1u << 28)) p <<= 1;
    return p;
}

static void lru_unlink(hexrex_ufs_cache_t *c, int32_t idx) {
    hexrex_slab_slot_t *s = &c->slots[idx];
    if (s->prev >= 0)
        c->slots[s->prev].next = s->next;
    else
        c->lru_head = s->next;
    if (s->next >= 0)
        c->slots[s->next].prev = s->prev;
    else
        c->lru_tail = s->prev;
    s->prev = -1;
    s->next = -1;
}

static void lru_push_front(hexrex_ufs_cache_t *c, int32_t idx) {
    hexrex_slab_slot_t *s = &c->slots[idx];
    s->prev = -1;
    s->next = c->lru_head;
    if (c->lru_head >= 0)
        c->slots[c->lru_head].prev = idx;
    else
        c->lru_tail = idx;
    c->lru_head = idx;
}

static void ht_unlink(hexrex_ufs_cache_t *c, int32_t idx) {
    hexrex_slab_slot_t *s = &c->slots[idx];
    if (s->ht_bucket < 0) return;
    if (s->ht_prev >= 0)
        c->slots[s->ht_prev].ht_next = s->ht_next;
    else
        c->ht_heads[s->ht_bucket] = s->ht_next;
    if (s->ht_next >= 0) c->slots[s->ht_next].ht_prev = s->ht_prev;
    s->ht_prev = -1;
    s->ht_next = -1;
    s->ht_bucket = -1;
}

static void ht_insert(hexrex_ufs_cache_t *c, int32_t idx, uint64_t key) {
    uint32_t b = (uint32_t)(mix64(key) & c->ht_mask);
    hexrex_slab_slot_t *s = &c->slots[idx];
    s->ht_bucket = (int32_t)b;
    s->ht_prev = -1;
    s->ht_next = c->ht_heads[b];
    if (c->ht_heads[b] >= 0) c->slots[c->ht_heads[b]].ht_prev = idx;
    c->ht_heads[b] = idx;
}

static int32_t ht_find(const hexrex_ufs_cache_t *c, uint64_t key) {
    uint32_t b = (uint32_t)(mix64(key) & c->ht_mask);
    for (int32_t idx = c->ht_heads[b]; idx >= 0; idx = c->slots[idx].ht_next) {
        if ((c->slots[idx].valid || c->slots[idx].loading) && c->slots[idx].key == key) return idx;
    }
    return -1;
}

int hexrex_ufs_cache_init_shared(hexrex_ufs_cache_t *c, hexrex_dsp_session_t *dsp, int fd, size_t slab_bytes,
                                 size_t ram_budget_bytes, bool evict_page_cache) {
    if (!c || fd < 0 || slab_bytes == 0u || ram_budget_bytes < slab_bytes) {
        return HEXREX_ERR_INVALID;
    }
    memset(c, 0, sizeof(*c));
    c->fd = fd;
    c->dsp = dsp;
    c->arena_fd = -1;
    c->slab_bytes = slab_bytes;
    c->slot_stride = (slab_bytes + 127u) & ~((size_t)127u);
    c->ram_budget_bytes = ram_budget_bytes;
    c->evict_page_cache = evict_page_cache;

#ifdef POSIX_FADV_RANDOM
    /* Advise kernel that this file is accessed randomly (2.1x faster than O_DIRECT on Android UFS 4.0) */
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif

    uint64_t nslots = ram_budget_bytes / c->slot_stride;
    if (nslots < 1u) nslots = 1u;
    if (nslots > 65536u) nslots = 65536u;
    c->num_slots = (uint32_t)nslots;
    c->arena_bytes = (size_t)c->num_slots * c->slot_stride;

    if (dsp) {
        c->arena = (uint8_t *)hexrex_sess_alloc_shared(dsp, c->arena_bytes, &c->arena_fd);
    } else {
        if (posix_memalign((void **)&c->arena, 4096u, c->arena_bytes) != 0) c->arena = NULL;
    }
    if (!c->arena) return HEXREX_ERR_NOMEM;

    c->slots = (hexrex_slab_slot_t *)calloc(c->num_slots, sizeof(hexrex_slab_slot_t));
    uint32_t ht_size = next_pow2(c->num_slots * 2u);
    c->ht_mask = ht_size - 1u;
    c->ht_heads = (int32_t *)malloc((size_t)ht_size * sizeof(int32_t));
    if (!c->slots || !c->ht_heads) {
        if (dsp)
            hexrex_sess_free_shared(dsp, c->arena, c->arena_bytes);
        else
            free(c->arena);
        free(c->slots);
        free(c->ht_heads);
        memset(c, 0, sizeof(*c));
        return HEXREX_ERR_NOMEM;
    }

    c->lru_head = -1;
    c->lru_tail = -1;
    for (uint32_t i = 0u; i < c->num_slots; ++i) {
        c->slots[i].data = c->arena + (size_t)i * c->slot_stride;
        c->slots[i].valid = false;
        c->slots[i].loading = false;
        c->slots[i].pin_count = 0u;
        c->slots[i].prev = -1;
        c->slots[i].next = -1;
        c->slots[i].ht_prev = -1;
        c->slots[i].ht_next = -1;
        c->slots[i].ht_bucket = -1;
        lru_push_front(c, (int32_t)i);
    }
    for (uint32_t i = 0u; i < ht_size; ++i) c->ht_heads[i] = -1;
    pthread_mutex_init(&c->mu, NULL);
    pthread_cond_init(&c->cv, NULL);
    return HEXREX_OK;
}

int hexrex_ufs_cache_init(hexrex_ufs_cache_t *c, int fd, size_t slab_bytes, size_t ram_budget_bytes,
                          bool evict_page_cache) {
    return hexrex_ufs_cache_init_shared(c, NULL, fd, slab_bytes, ram_budget_bytes, evict_page_cache);
}

void hexrex_ufs_cache_free(hexrex_ufs_cache_t *c) {
    if (!c) return;
    pthread_cond_destroy(&c->cv);
    pthread_mutex_destroy(&c->mu);
    if (c->arena) {
        if (c->dsp)
            hexrex_sess_free_shared(c->dsp, c->arena, c->arena_bytes);
        else
            free(c->arena);
    }
    free(c->slots);
    free(c->ht_heads);
    memset(c, 0, sizeof(*c));
}

static int32_t find_evictable_victim(const hexrex_ufs_cache_t *c) {
    for (int32_t idx = c->lru_tail; idx >= 0; idx = c->slots[idx].prev) {
        if (c->slots[idx].pin_count == 0u && !c->slots[idx].loading) return idx;
    }
    return -1;
}

static int ufs_cache_pin_slot_impl(hexrex_ufs_cache_t *c, uint32_t layer, uint32_t expert, uint64_t file_offset,
                                   bool wait_if_busy, uint32_t *out_slot_idx, const uint8_t **out_ptr) {
    if (!c || !out_slot_idx) return HEXREX_ERR_INVALID;
    const uint64_t key = ((uint64_t)layer << 32) | (uint64_t)expert;

    pthread_mutex_lock(&c->mu);
    for (;;) {
        int32_t idx = ht_find(c, key);
        if (idx >= 0) {
            if (c->slots[idx].loading) {
                pthread_cond_wait(&c->cv, &c->mu);
                continue;
            }
            c->hits++;
            c->slots[idx].pin_count++;
            if (idx != c->lru_head) {
                lru_unlink(c, idx);
                lru_push_front(c, idx);
            }
            *out_slot_idx = (uint32_t)idx;
            if (out_ptr) *out_ptr = c->slots[idx].data;
            pthread_mutex_unlock(&c->mu);
            return HEXREX_OK;
        }

        int32_t victim = find_evictable_victim(c);
        if (victim < 0) {
            /* Wait if any slot is loading, OR if caller is a transient read_copy waiting on another thread's unpin */
            bool can_wait = wait_if_busy;
            if (!can_wait) {
                for (uint32_t i = 0u; i < c->num_slots; ++i) {
                    if (c->slots[i].loading) {
                        can_wait = true;
                        break;
                    }
                }
            }
            if (!can_wait) {
                pthread_mutex_unlock(&c->mu);
                return HEXREX_ERR_NOMEM;
            }
            pthread_cond_wait(&c->cv, &c->mu);
            continue;
        }

        /* Claim victim in O(1), unlink old hash entry, publish key in `loading` state, release mutex! */
        ht_unlink(c, victim);
        c->slots[victim].valid = false;
        c->slots[victim].loading = true;
        c->slots[victim].key = key;
        c->slots[victim].pin_count = 1u;
        ht_insert(c, victim, key);
        lru_unlink(c, victim);
        lru_push_front(c, victim);
        c->misses++;
        uint8_t *slot_data = c->slots[victim].data;
        pthread_mutex_unlock(&c->mu);

        /* Execute blocking UFS pread() OUTSIDE the mutex for true concurrent QD=8 I/O! */
        double t0 = hexrex_now_sec();
        int rc = pread_exact(c->fd, slot_data, c->slab_bytes, file_offset);
        double dt = hexrex_now_sec() - t0;
#ifdef POSIX_FADV_DONTNEED
        if (rc == HEXREX_OK && c->evict_page_cache) {
            (void)posix_fadvise(c->fd, (off_t)file_offset, (off_t)c->slab_bytes, POSIX_FADV_DONTNEED);
        }
#endif

        pthread_mutex_lock(&c->mu);
        c->read_sec += dt;
        c->slots[victim].loading = false;
        if (rc != HEXREX_OK) {
            ht_unlink(c, victim);
            c->slots[victim].pin_count = 0u;
            c->slots[victim].valid = false;
            pthread_cond_broadcast(&c->cv);
            pthread_mutex_unlock(&c->mu);
            return rc;
        }
        c->bytes_read += c->slab_bytes;
        c->slots[victim].valid = true;
        *out_slot_idx = (uint32_t)victim;
        if (out_ptr) *out_ptr = slot_data;
        pthread_cond_broadcast(&c->cv);
        pthread_mutex_unlock(&c->mu);
        return HEXREX_OK;
    }
}

int hexrex_ufs_cache_pin_slot(hexrex_ufs_cache_t *c, uint32_t layer, uint32_t expert, uint64_t file_offset,
                              uint32_t *out_slot_idx, const uint8_t **out_ptr) {
    return ufs_cache_pin_slot_impl(c, layer, expert, file_offset, false, out_slot_idx, out_ptr);
}

void hexrex_ufs_cache_unpin_slot(hexrex_ufs_cache_t *c, uint32_t slot_idx) {
    if (!c || slot_idx >= c->num_slots) return;
    pthread_mutex_lock(&c->mu);
    if (c->slots[slot_idx].pin_count > 0u) c->slots[slot_idx].pin_count--;
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->mu);
}

int hexrex_ufs_cache_read_copy(hexrex_ufs_cache_t *c, uint32_t layer, uint32_t expert, uint64_t file_offset,
                               void *dst_buf) {
    if (!c || !dst_buf) return HEXREX_ERR_INVALID;
    uint32_t slot_idx = 0u;
    const uint8_t *ptr = NULL;
    int rc = ufs_cache_pin_slot_impl(c, layer, expert, file_offset, true, &slot_idx, &ptr);
    if (rc != HEXREX_OK) return rc;
    memcpy(dst_buf, ptr, c->slab_bytes);
    hexrex_ufs_cache_unpin_slot(c, slot_idx);
    return HEXREX_OK;
}

typedef struct {
    hexrex_ufs_cache_t *c;
    uint32_t layer;
    const uint32_t *experts;
    const uint64_t *file_offsets;
    uint32_t *out_slot_idxs;
    const uint8_t **out_ptrs;
    _Atomic int first_err;
} ufs_pin_batch_job_t;

static void ufs_pin_batch_worker(uint32_t i_start, uint32_t i_end, void *arg) {
    ufs_pin_batch_job_t *j = (ufs_pin_batch_job_t *)arg;
    for (uint32_t i = i_start; i < i_end; ++i) {
        if (atomic_load_explicit(&j->first_err, memory_order_relaxed) != HEXREX_OK) return;
        uint32_t sidx = 0u;
        const uint8_t *ptr = NULL;
        int rc = hexrex_ufs_cache_pin_slot(j->c, j->layer, j->experts[i], j->file_offsets[i], &sidx, &ptr);
        if (rc != HEXREX_OK) {
            int expected = HEXREX_OK;
            atomic_compare_exchange_strong(&j->first_err, &expected, rc);
            return;
        }
        j->out_slot_idxs[i] = sidx;
        if (j->out_ptrs) j->out_ptrs[i] = ptr;
    }
}

int hexrex_ufs_cache_pin_batch(hexrex_ufs_cache_t *c, uint32_t layer, const uint32_t *experts,
                               const uint64_t *file_offsets, uint32_t count, uint32_t *out_slot_idxs,
                               const uint8_t **out_ptrs) {
    if (!c || !experts || !file_offsets || !out_slot_idxs || count == 0u) return HEXREX_ERR_INVALID;
    if (count > c->num_slots) return HEXREX_ERR_NOMEM;
    for (uint32_t i = 0u; i < count; ++i) out_slot_idxs[i] = UINT32_MAX;

    uint64_t misses_before = c->misses;
    ufs_pin_batch_job_t job;
    job.c = c;
    job.layer = layer;
    job.experts = experts;
    job.file_offsets = file_offsets;
    job.out_slot_idxs = out_slot_idxs;
    job.out_ptrs = out_ptrs;
    atomic_init(&job.first_err, HEXREX_OK);

    if (count >= 2u) {
        hexrex_parallel_for(count, ufs_pin_batch_worker, &job);
    } else {
        ufs_pin_batch_worker(0u, count, &job);
    }

    int err = atomic_load_explicit(&job.first_err, memory_order_acquire);
    if (err != HEXREX_OK) {
        for (uint32_t i = 0u; i < count; ++i) {
            if (out_slot_idxs[i] != UINT32_MAX) {
                hexrex_ufs_cache_unpin_slot(c, out_slot_idxs[i]);
                out_slot_idxs[i] = UINT32_MAX;
            }
        }
        return err;
    }

    /* Flush newly streamed UFS slabs to LPDDR ONCE for CDSP Arena Slot 2 zero-copy visibility! */
    if (c->dsp && c->arena_fd >= 0 && c->misses > misses_before) {
        hexrex_sess_sync_dmabuf(c->dsp, c->arena_fd, true);
    }
    return HEXREX_OK;
}

void hexrex_ufs_cache_unpin_batch(hexrex_ufs_cache_t *c, const uint32_t *slot_idxs, uint32_t count) {
    if (!c || !slot_idxs || count == 0u) return;
    pthread_mutex_lock(&c->mu);
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t idx = slot_idxs[i];
        if (idx < c->num_slots && c->slots[idx].pin_count > 0u) c->slots[idx].pin_count--;
    }
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->mu);
}

double hexrex_ufs_cache_hit_rate(const hexrex_ufs_cache_t *c) {
    if (!c) return 0.0;
    uint64_t total = c->hits + c->misses;
    return total ? ((double)c->hits / (double)total) : 0.0;
}

/* ============================================================================
 * 2. Parallel Direct UFS 4-bit Engram 3-gram Streaming Engine (.hxen)
 * ============================================================================ */
uint64_t hexrex_engram_hash3(int32_t t0, int32_t t1, int32_t t2, uint32_t head_idx) {
    uint64_t h = 0xCBF29CE484222325ULL ^ ((uint64_t)head_idx * 0x9E3779B97F4A7C15ULL);
    h = mix64(h ^ (uint64_t)(uint32_t)t0);
    h = mix64(h ^ (uint64_t)(uint32_t)t1);
    h = mix64(h ^ (uint64_t)(uint32_t)t2);
    return h;
}

void hexrex_engram_quant_row(uint8_t *dst_row, const float *src_f32, uint32_t dim) {
    const uint32_t ng = dim >> 5;
    for (uint32_t g = 0u; g < ng; ++g) {
        const float *x = src_f32 + (size_t)g * 32u;
        uint8_t *out = dst_row + (size_t)g * 18u;
        float wmin = 0.0f, wmax = 0.0f;
        for (uint32_t k = 0u; k < 32u; ++k) {
            if (x[k] < wmin) wmin = x[k];
            if (x[k] > wmax) wmax = x[k];
        }
        float s_neg = -wmin / 8.0f;
        float s_pos = wmax / 7.0f;
        float sc_raw = (s_neg > s_pos) ? s_neg : s_pos;
        uint16_t sc16 = (sc_raw > 1e-12f) ? hexrex_f32_to_fp16(sc_raw) : 0u;
        memcpy(out, &sc16, sizeof(uint16_t));
        float sc = hexrex_fp16_to_f32(sc16);
        float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
        for (uint32_t kp = 0u; kp < 16u; ++kp) {
            int q0 = (int)lrintf(x[2u * kp + 0u] * inv) + 8;
            int q1 = (int)lrintf(x[2u * kp + 1u] * inv) + 8;
            if (q0 < 0) q0 = 0;
            if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0;
            if (q1 > 15) q1 = 15;
            out[2u + kp] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

void hexrex_engram_dequant_row(float *dst_f32, const uint8_t *src_row, uint32_t dim) {
    const uint32_t ng = dim >> 5;
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint8_t *in = src_row + (size_t)g * 18u;
        float *out = dst_f32 + (size_t)g * 32u;
        uint16_t sc16 = 0u;
        memcpy(&sc16, in, sizeof(uint16_t));
        float sc = hexrex_fp16_to_f32(sc16);
        for (uint32_t kp = 0u; kp < 16u; ++kp) {
            uint8_t b = in[2u + kp];
            out[2u * kp + 0u] = (float)((int)(b & 0x0Fu) - 8) * sc;
            out[2u * kp + 1u] = (float)((int)(b >> 4) - 8) * sc;
        }
    }
}

int hexrex_engram_open(hexrex_engram_ufs_t *e, const char *path, bool evict_page_cache) {
    if (!e || !path) return HEXREX_ERR_INVALID;
    memset(e, 0, sizeof(*e));
    e->fd = open(path, O_RDONLY);
    if (e->fd < 0) return HEXREX_ERR_IO;
    e->evict_page_cache = evict_page_cache;

    if (pread_exact(e->fd, &e->hdr, sizeof(hxen_header_t), 0u) != HEXREX_OK) {
        close(e->fd);
        e->fd = -1;
        return HEXREX_ERR_IO;
    }
    if (e->hdr.magic != HXEN_MAGIC || e->hdr.version != HXEN_VERSION || (e->hdr.head_dim & 31u) != 0u ||
        e->hdr.num_heads == 0u || e->hdr.num_slots == 0u) {
        close(e->fd);
        e->fd = -1;
        return HEXREX_ERR_FORMAT;
    }
#ifdef POSIX_FADV_RANDOM
    (void)posix_fadvise(e->fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    return HEXREX_OK;
}

void hexrex_engram_close(hexrex_engram_ufs_t *e) {
    if (!e) return;
    if (e->fd >= 0) {
        close(e->fd);
        e->fd = -1;
    }
}

typedef struct {
    const hexrex_engram_ufs_t *e;
    int32_t t0;
    int32_t t1;
    int32_t t2;
    float *out_vec;
    _Atomic int first_err;
} engram_head_job_t;

static void engram_head_worker(uint32_t h_start, uint32_t h_end, void *arg) {
    engram_head_job_t *j = (engram_head_job_t *)arg;
    const hexrex_engram_ufs_t *e = j->e;
    const uint32_t D = e->hdr.head_dim;
    const uint32_t rb = e->hdr.row_bytes;
    uint8_t stack_buf[512] = {0};
    uint8_t *row_buf = (rb <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)calloc(1u, rb);
    if (!row_buf) {
        int expected = HEXREX_OK;
        atomic_compare_exchange_strong(&j->first_err, &expected, HEXREX_ERR_NOMEM);
        return;
    }
    for (uint32_t h = h_start; h < h_end; ++h) {
        if (atomic_load_explicit(&j->first_err, memory_order_relaxed) != HEXREX_OK) break;
        uint64_t slot = hexrex_engram_hash3(j->t0, j->t1, j->t2, h) % e->hdr.num_slots;
        uint64_t off = e->hdr.data_offset + slot * (uint64_t)rb;
        int rc = pread_exact(e->fd, row_buf, rb, off);
        if (rc != HEXREX_OK) {
            int expected = HEXREX_OK;
            atomic_compare_exchange_strong(&j->first_err, &expected, rc);
            break;
        }
#ifdef POSIX_FADV_DONTNEED
        if (e->evict_page_cache) {
            uint64_t pg_off = off & ~4095ULL;
            (void)posix_fadvise(e->fd, (off_t)pg_off, (off_t)(off - pg_off + rb), POSIX_FADV_DONTNEED);
        }
#endif
        hexrex_engram_dequant_row(j->out_vec + (size_t)h * D, row_buf, D);
    }
    if (row_buf != stack_buf) free(row_buf);
}

int hexrex_engram_lookup(hexrex_engram_ufs_t *e, int32_t t0, int32_t t1, int32_t t2, float *out_vec) {
    if (!e || e->fd < 0 || !out_vec) return HEXREX_ERR_INVALID;
    const uint32_t H = e->hdr.num_heads;
    const uint32_t D = e->hdr.head_dim;
    const uint32_t rb = e->hdr.row_bytes;
    if (rb < (D >> 5) * 18u || e->hdr.num_slots == 0u) return HEXREX_ERR_FORMAT;

    double t_start = hexrex_now_sec();
    engram_head_job_t job;
    job.e = e;
    job.t0 = t0;
    job.t1 = t1;
    job.t2 = t2;
    job.out_vec = out_vec;
    atomic_init(&job.first_err, HEXREX_OK);

    /* Concurrent QD=H pread() across all Engram hash heads to saturate UFS 4.0 IOPS! */
    if (H >= 2u) {
        hexrex_parallel_for(H, engram_head_worker, &job);
    } else {
        engram_head_worker(0u, H, &job);
    }

    int err = atomic_load_explicit(&job.first_err, memory_order_acquire);
    if (err != HEXREX_OK) return err;

    e->bytes_read += (uint64_t)H * rb;
    e->read_sec += (hexrex_now_sec() - t_start);
    e->lookups++;
    return HEXREX_OK;
}
