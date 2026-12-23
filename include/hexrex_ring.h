/*
 * hexrex_ring.h — Lock-free C11 (<stdatomic.h>) SPSC Ring Buffer for
 * ultra-low-latency Host ARM64 <-> Hexagon v81 CDSP communication over
 * shared DMA-BUF (rpcmem) memory.
 *
 * Design:
 * - Single-Producer Single-Consumer (Host -> DSP command ring, DSP -> Host
 *   completion ring), 128-byte cache-line separated head/tail pointers so
 *   ARM64 (64B lines) and Hexagon v81 L2 (64B/128B lines) experience zero
 *   false sharing.
 * - Acquire/release C11 atomics + optional explicit DMA cache sync hook for
 *   non-coherent SMMU segments on Snapdragon 8 Elite Gen 5.
 */
#ifndef HEXREX_RING_H
#define HEXREX_RING_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdatomic.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HEXREX_RING_CAPACITY 64u   /* Power of 2 */
#define HEXREX_RING_MASK     (HEXREX_RING_CAPACITY - 1u)
#define HEXREX_CACHELINE     128u

/* Command slot (128 bytes = 1 HVX line, 2 ARM64 cache lines) */
typedef struct __attribute__((aligned(128))) {
    uint32_t seq;           /* Monotonic request sequence ID */
    uint32_t opcode;        /* hexrex_dsp_op_t */
    uint32_t flags;         /* Bitmask: fuse_swiglu, use_hmx, use_vtcm_persist, etc. */
    uint32_t m;             /* Batch / spatial rows */
    uint32_t n;             /* Output features */
    uint32_t k;             /* Inner / reduction dim */
    uint32_t aux0;          /* Aux param (e.g., layer_idx, num_experts, group_size) */
    uint32_t aux1;          /* Aux param (e.g., top_k, chunk_size, pos0) */
    uint64_t a_va;          /* Input A DSP/shared VA (or offset into DMA-BUF arena) */
    uint64_t b_va;          /* Weight B DSP/shared VA */
    uint64_t c_va;          /* Output C DSP/shared VA */
    uint64_t d_va;          /* Optional 4th buffer (residual, bias, state, indices) */
    uint64_t e_va;          /* Optional 5th buffer (scales / gate / expert_weights) */
    float fparam0;       /* Scalar float param (e.g., eps, scale) */
    float fparam1;       /* Scalar float param (e.g., theta) */
    uint32_t sync_in_bytes;  /* Optional surgical DCACHE inval range from a_va (0 = full arena) */
    uint32_t sync_out_bytes; /* Optional surgical DCACHE flush range from c_va (0 = full arena) */
    uint32_t reserved[8];
} hexrex_cmd_t;

_Static_assert(sizeof(hexrex_cmd_t) == 128, "hexrex_cmd_t must be 128 bytes");

/* Completion slot (64 bytes) */
typedef struct __attribute__((aligned(64))) {
    uint32_t seq;           /* Completed request sequence ID */
    int32_t status;        /* hexrex_status_t */
    uint64_t pcycles;       /* Hexagon v81 hardware pcycles elapsed */
    uint64_t hmx_cycles;    /* HMX active cycles (if PMU enabled) */
    uint32_t vtcm_used;     /* Peak VTCM bytes used for op */
    uint32_t checksum;      /* Optional fast verification CRC */
    uint32_t reserved[8];
} hexrex_cpl_t;

_Static_assert(sizeof(hexrex_cpl_t) == 64, "hexrex_cpl_t must be 64 bytes");

/* Shared memory control block placed at offset 0 of the DMA-BUF control slab */
typedef struct __attribute__((aligned(128))) {
    uint32_t magic;
    uint32_t version;
    uint32_t dsp_arch;      /* e.g. 0x81 for Hexagon v81 */
    uint32_t vtcm_bytes;    /* Reported VTCM size (8 MiB on Fold8 Ultra) */
    uint32_t num_hvx;       /* Reported HVX contexts (6 on v79/v81) */
    uint32_t has_hmx;       /* 1 if HMX locked and ready */
    uint32_t features; /* Advertised by the worker before dsp_ready */
    uint32_t pad0[25];

    /* Submission ring (Host writes tail, DSP writes head) */
    _Alignas(128) _Atomic uint32_t sq_tail;
    _Alignas(128) _Atomic uint32_t sq_head;

    /* Completion ring (DSP writes tail, Host writes head) */
    _Alignas(128) _Atomic uint32_t cq_tail;
    _Alignas(128) _Atomic uint32_t cq_head;

    /* Worker shutdown / telemetry flags */
    _Alignas(128) _Atomic uint32_t dsp_ready;
    _Alignas(128) _Atomic uint32_t shutdown;

    hexrex_cmd_t sq[HEXREX_RING_CAPACITY];
    hexrex_cpl_t cq[HEXREX_RING_CAPACITY];
} hexrex_ring_shm_t;

#define HEXREX_RING_MAGIC 0x52494E47u /* "RING" */

static inline void hexrex_ring_init(hexrex_ring_shm_t *shm) {
    shm->magic = HEXREX_RING_MAGIC;
    shm->version = 1u;
    shm->dsp_arch = 0u;
    shm->vtcm_bytes = 0u;
    shm->num_hvx = 0u;
    shm->has_hmx = 0u;
    shm->features = 0u;
    atomic_init(&shm->sq_tail, 0u);
    atomic_init(&shm->sq_head, 0u);
    atomic_init(&shm->cq_tail, 0u);
    atomic_init(&shm->cq_head, 0u);
    atomic_init(&shm->dsp_ready, 0u);
    atomic_init(&shm->shutdown, 0u);
}

/* Host -> DSP push (non-blocking). Returns true if enqueued. */
static inline bool hexrex_ring_sq_push(hexrex_ring_shm_t *shm, const hexrex_cmd_t *cmd) {
    uint32_t tail = atomic_load_explicit(&shm->sq_tail, memory_order_relaxed);
    uint32_t head = atomic_load_explicit(&shm->sq_head, memory_order_acquire);
    if ((tail - head) >= HEXREX_RING_CAPACITY) {
        return false;
    }
    shm->sq[tail & HEXREX_RING_MASK] = *cmd;
    atomic_store_explicit(&shm->sq_tail, tail + 1u, memory_order_release);
    return true;
}

/* DSP pop from Host -> DSP queue (non-blocking). Returns true if popped. */
static inline bool hexrex_ring_sq_pop(hexrex_ring_shm_t *shm, hexrex_cmd_t *out) {
    uint32_t head = atomic_load_explicit(&shm->sq_head, memory_order_relaxed);
    uint32_t tail = atomic_load_explicit(&shm->sq_tail, memory_order_acquire);
    if (head == tail) {
        return false;
    }
    *out = shm->sq[head & HEXREX_RING_MASK];
    atomic_store_explicit(&shm->sq_head, head + 1u, memory_order_release);
    return true;
}

/* DSP -> Host push completion (non-blocking). */
static inline bool hexrex_ring_cq_push(hexrex_ring_shm_t *shm, const hexrex_cpl_t *cpl) {
    uint32_t tail = atomic_load_explicit(&shm->cq_tail, memory_order_relaxed);
    uint32_t head = atomic_load_explicit(&shm->cq_head, memory_order_acquire);
    if ((tail - head) >= HEXREX_RING_CAPACITY) {
        return false;
    }
    shm->cq[tail & HEXREX_RING_MASK] = *cpl;
    atomic_store_explicit(&shm->cq_tail, tail + 1u, memory_order_release);
    return true;
}

/* Host pop completion (non-blocking). */
static inline bool hexrex_ring_cq_pop(hexrex_ring_shm_t *shm, hexrex_cpl_t *out) {
    uint32_t head = atomic_load_explicit(&shm->cq_head, memory_order_relaxed);
    uint32_t tail = atomic_load_explicit(&shm->cq_tail, memory_order_acquire);
    if (head == tail) {
        return false;
    }
    *out = shm->cq[head & HEXREX_RING_MASK];
    atomic_store_explicit(&shm->cq_head, head + 1u, memory_order_release);
    return true;
}

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_RING_H */
