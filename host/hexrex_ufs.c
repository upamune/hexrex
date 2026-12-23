/*
 * hexrex_ufs.c — Bounded-RAM UFS 4.0 Direct Streaming Engine & LRU Expert Slab Cache
 *
 * Implements:
 *   - Strictly RAM-bounded LRU slab cache for 30B+ MoE cold experts (pread + fadvise)
 *   - Zero-RAM-pinning direct UFS 4-bit Engram 3-gram table streamer (.hxen)
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include "../include/hexrex_ufs.h"
#include "../include/hexrex_fastrpc.h"

static int pread_exact(int fd, void *buf, size_t nbytes, uint64_t offset) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0u;
    while (done < nbytes) {
        ssize_t r = pread(fd, p + done, nbytes - done, (off_t)(offset + done));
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
 * 1. Bounded LRU Expert Slab Cache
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

static void ht_rebuild(hexrex_ufs_cache_t *c) {
    uint32_t n = c->ht_mask + 1u;
    for (uint32_t i = 0; i < n; ++i) c->ht_slots[i] = -1;
    for (uint32_t i = 0; i < c->num_slots; ++i) {
        if (!c->slots[i].valid) continue;
        uint32_t b = (uint32_t)(mix64(c->slots[i].key) & c->ht_mask);
        while (c->ht_slots[b] >= 0) b = (b + 1u) & c->ht_mask;
        c->ht_slots[b] = (int32_t)i;
    }
}

static int32_t ht_find(const hexrex_ufs_cache_t *c, uint64_t key) {
    uint32_t b = (uint32_t)(mix64(key) & c->ht_mask);
    for (uint32_t probe = 0; probe <= c->ht_mask; ++probe) {
        int32_t idx = c->ht_slots[b];
        if (idx < 0) return -1;
        if (c->slots[idx].valid && c->slots[idx].key == key) return idx;
        b = (b + 1u) & c->ht_mask;
    }
    return -1;
}

int hexrex_ufs_cache_init(hexrex_ufs_cache_t *c, int fd, size_t slab_bytes, size_t ram_budget_bytes,
                          bool evict_page_cache) {
    if (!c || fd < 0 || slab_bytes == 0u || ram_budget_bytes < slab_bytes) {
        return HEXREX_ERR_INVALID;
    }
    memset(c, 0, sizeof(*c));
    c->fd = fd;
    c->slab_bytes = slab_bytes;
    c->ram_budget_bytes = ram_budget_bytes;
    c->evict_page_cache = evict_page_cache;

    /* Advise kernel that this file is accessed randomly (2.1x faster than O_DIRECT on Android UFS 4.0) */
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);

    uint64_t nslots = ram_budget_bytes / slab_bytes;
    if (nslots < 1u) nslots = 1u;
    if (nslots > 65536u) nslots = 65536u;
    c->num_slots = (uint32_t)nslots;

    if (posix_memalign((void **)&c->arena, 4096u, (size_t)c->num_slots * slab_bytes) != 0) {
        return HEXREX_ERR_NOMEM;
    }
    c->slots = (hexrex_slab_slot_t *)calloc(c->num_slots, sizeof(hexrex_slab_slot_t));
    uint32_t ht_size = next_pow2(c->num_slots * 2u);
    c->ht_mask = ht_size - 1u;
    c->ht_slots = (int32_t *)malloc((size_t)ht_size * sizeof(int32_t));
    if (!c->slots || !c->ht_slots) {
        free(c->arena);
        free(c->slots);
        free(c->ht_slots);
        memset(c, 0, sizeof(*c));
        return HEXREX_ERR_NOMEM;
    }

    c->lru_head = -1;
    c->lru_tail = -1;
    for (uint32_t i = 0; i < c->num_slots; ++i) {
        c->slots[i].data = c->arena + (size_t)i * slab_bytes;
        c->slots[i].valid = false;
        c->slots[i].prev = -1;
        c->slots[i].next = -1;
        lru_push_front(c, (int32_t)i);
    }
    for (uint32_t i = 0; i < ht_size; ++i) c->ht_slots[i] = -1;
    pthread_mutex_init(&c->mu, NULL);
    return HEXREX_OK;
}

void hexrex_ufs_cache_free(hexrex_ufs_cache_t *c) {
    if (!c) return;
    pthread_mutex_destroy(&c->mu);
    free(c->arena);
    free(c->slots);
    free(c->ht_slots);
    memset(c, 0, sizeof(*c));
}

int hexrex_ufs_cache_read_copy(hexrex_ufs_cache_t *c, uint32_t layer, uint32_t expert, uint64_t file_offset,
                               void *dst_buf) {
    if (!c || !dst_buf) return HEXREX_ERR_INVALID;
    const uint64_t key = ((uint64_t)layer << 32) | (uint64_t)expert;

    pthread_mutex_lock(&c->mu);
    int32_t idx = ht_find(c, key);
    if (idx >= 0) {
        c->hits++;
        if (idx != c->lru_head) {
            lru_unlink(c, idx);
            lru_push_front(c, idx);
        }
        memcpy(dst_buf, c->slots[idx].data, c->slab_bytes);
        pthread_mutex_unlock(&c->mu);
        return HEXREX_OK;
    }

    /* Cache miss: evict LRU tail and stream slab directly from UFS via pread() */
    int32_t victim = c->lru_tail;
    bool had_valid = c->slots[victim].valid;
    c->slots[victim].valid = false;
    c->misses++;

    double t0 = hexrex_now_sec();
    int rc = pread_exact(c->fd, c->slots[victim].data, c->slab_bytes, file_offset);
    c->read_sec += (hexrex_now_sec() - t0);
    if (rc != HEXREX_OK) {
        if (had_valid) ht_rebuild(c);
        pthread_mutex_unlock(&c->mu);
        return rc;
    }
    c->bytes_read += c->slab_bytes;

    if (c->evict_page_cache) {
        /* Drop kernel page-cache copy immediately so RSS stays strictly bounded! */
        (void)posix_fadvise(c->fd, (off_t)file_offset, (off_t)c->slab_bytes, POSIX_FADV_DONTNEED);
    }

    c->slots[victim].key = key;
    c->slots[victim].valid = true;
    lru_unlink(c, victim);
    lru_push_front(c, victim);

    if (had_valid) {
        ht_rebuild(c);
    } else {
        uint32_t b = (uint32_t)(mix64(key) & c->ht_mask);
        while (c->ht_slots[b] >= 0) b = (b + 1u) & c->ht_mask;
        c->ht_slots[b] = victim;
    }

    memcpy(dst_buf, c->slots[victim].data, c->slab_bytes);
    pthread_mutex_unlock(&c->mu);
    return HEXREX_OK;
}

double hexrex_ufs_cache_hit_rate(const hexrex_ufs_cache_t *c) {
    if (!c) return 0.0;
    uint64_t total = c->hits + c->misses;
    return total ? ((double)c->hits / (double)total) : 0.0;
}

/* ============================================================================
 * 2. Direct UFS 4-bit Engram 3-gram Streaming Engine (.hxen)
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
    for (uint32_t g = 0; g < ng; ++g) {
        const float *x = src_f32 + (size_t)g * 32u;
        uint8_t *out = dst_row + (size_t)g * 18u;
        float wmin = 0.0f, wmax = 0.0f;
        for (uint32_t k = 0; k < 32u; ++k) {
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
        for (uint32_t kp = 0; kp < 16u; ++kp) {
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
    for (uint32_t g = 0; g < ng; ++g) {
        const uint8_t *in = src_row + (size_t)g * 18u;
        float *out = dst_f32 + (size_t)g * 32u;
        uint16_t sc16 = 0u;
        memcpy(&sc16, in, sizeof(uint16_t));
        float sc = hexrex_fp16_to_f32(sc16);
        for (uint32_t kp = 0; kp < 16u; ++kp) {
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
    (void)posix_fadvise(e->fd, 0, 0, POSIX_FADV_RANDOM);
    return HEXREX_OK;
}

void hexrex_engram_close(hexrex_engram_ufs_t *e) {
    if (!e) return;
    if (e->fd >= 0) {
        close(e->fd);
        e->fd = -1;
    }
}

int hexrex_engram_lookup(hexrex_engram_ufs_t *e, int32_t t0, int32_t t1, int32_t t2, float *out_vec) {
    if (!e || e->fd < 0 || !out_vec) return HEXREX_ERR_INVALID;
    const uint32_t H = e->hdr.num_heads;
    const uint32_t D = e->hdr.head_dim;
    const uint32_t rb = e->hdr.row_bytes;
    if (rb < (D >> 5) * 18u || e->hdr.num_slots == 0u) return HEXREX_ERR_FORMAT;

    uint8_t stack_buf[512] = {0};
    uint8_t *row_buf = (rb <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)calloc(1u, rb);
    if (!row_buf) return HEXREX_ERR_NOMEM;

    double t_start = hexrex_now_sec();
    for (uint32_t h = 0; h < H; ++h) {
        uint64_t slot = hexrex_engram_hash3(t0, t1, t2, h) % e->hdr.num_slots;
        uint64_t off = e->hdr.data_offset + slot * (uint64_t)rb;
        int rc = pread_exact(e->fd, row_buf, rb, off);
        if (rc != HEXREX_OK) {
            if (row_buf != stack_buf) free(row_buf);
            return rc;
        }
        if (e->evict_page_cache) {
            uint64_t pg_off = off & ~4095ULL;
            (void)posix_fadvise(e->fd, (off_t)pg_off, (off_t)(off - pg_off + rb), POSIX_FADV_DONTNEED);
        }
        hexrex_engram_dequant_row(out_vec + (size_t)h * D, row_buf, D);
        e->bytes_read += rb;
    }
    e->read_sec += (hexrex_now_sec() - t_start);
    e->lookups++;

    if (row_buf != stack_buf) free(row_buf);
    return HEXREX_OK;
}
