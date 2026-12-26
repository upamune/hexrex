/*
 * hexrex_hmx_kernels.c — Hyper-Tuned Bare-Metal Hexagon v81 Compute Kernels
 * executing inside 8 MiB VTCM using HMX (32x32 systolic) + Pure HVX-128B:
 *
 *   - Phase 0: Tiled FP16 HMX matmul with HVX vshuff/vdeal crouton packing
 *   - Phase 1/2: Fold8 HMX for LFM3 decode and verification, with
 *                HVX GEMV for small batches of other shapes
 *   - Phase 3: VTCM-fused Top-8 MoE with pure-HVX GEMV + pure-HVX vector SwiGLU
 *   - Phase 3: VTCM-resident pure-HVX + HMX Chunk-32 Gated DeltaNet (0 DRAM spills)
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "../include/hexrex_types.h"
#include "../include/hexrex_dsp_abi.h"
#include "hexrex_vtcm.h"
#include "hexrex_hmx_v81.h"
#include "hexrex_hvx_v81.h"
#include "hexrex_dsp_pool.h"

#if defined(__hexagon__)

static hexrex_dsp_pool_t *g_active_hvx_pool = NULL;
static int g_hmx_enabled = 1;

void hexrex_v81_set_active_pool(hexrex_dsp_pool_t *pool) {
    g_active_hvx_pool = pool;
}

void hexrex_v81_set_hmx_active(int active) {
    g_hmx_enabled = active ? 1 : 0;
}

/* ============================================================================
 * Phase 0 Kernel: Tiled FP16 GEMM C[M, N] = A[M, K] * B[K, N] on Hexagon v81 HMX
 * ============================================================================ */
int hexrex_v81_matmul_fp16_hmx(const hexrex_vtcm_t *vtcm, const uint16_t *a_fp16, const uint16_t *b_kn_fp16,
                               uint16_t *c_fp16, uint32_t M, uint32_t N, uint32_t K) {
    if ((K & 31u) != 0u || K == 0u || M == 0u || N == 0u) return HEXREX_ERR_INVALID;
    const uint32_t n_ktiles = K >> 5;
    if (n_ktiles * 2048u > VTCM_SIZE_WGT_SLOT || n_ktiles * 2048u > VTCM_SIZE_ACT) {
        return HEXREX_ERR_VTCM;
    }

    uint8_t *vtcm_bias = hexrex_vtcm_bias_ptr(vtcm);
    uint8_t *vtcm_act = hexrex_vtcm_act_ptr(vtcm);
    uint8_t *vtcm_wgt[2] = {hexrex_vtcm_wgt_a(vtcm), hexrex_vtcm_wgt_b(vtcm)};
    uint8_t *vtcm_out = hexrex_vtcm_out_ptr(vtcm);

    hexrex_hmx_init_identity_bias(vtcm_bias);

    for (uint32_t m0 = 0; m0 < M; m0 += 32u) {
        const uint32_t m_valid = (M - m0 < 32u) ? (M - m0) : 32u;
        hexrex_pack_act_fp16_to_vtcm(vtcm_act, a_fp16 + (size_t)m0 * K, m_valid, K, K);

        uint32_t bank = 0u;
        for (uint32_t n0 = 0; n0 < N; n0 += 32u) {
            const uint32_t n_valid = (N - n0 < 32u) ? (N - n0) : 32u;
            uint8_t *wslot = vtcm_wgt[bank];
            hexrex_pack_wgt_kn_fp16_to_vtcm(wslot, b_kn_fp16 + n0, K, N, n_valid);
            hexrex_hmx_mpy_fp16_32x32(vtcm_act, wslot, vtcm_out, vtcm_bias, n_ktiles);
            hexrex_unpack_out_vtcm_to_fp16(c_fp16 + (size_t)m0 * N + n0, vtcm_out, m_valid, n_valid, N);
            bank ^= 1u;
        }
    }
    return HEXREX_OK;
}

/* ============================================================================
 * Phase 1/2 Kernels: Multi-HVX Parallel HX4_V81 GEMV (M <= 2) + HMX GEMM (M >= 3)
 *   - Supports both FP16 activations (hexrex_v81_matmul_hx4_hmx) and direct
 *     FP32 activations (hexrex_v81_matmul_hx4_f32_hmx, zero DRAM FP16 pass!).
 *   - When g_active_hvx_pool is active, M <= 2 GEMV fans out across 4..6 HVX-128B
 *     units in parallel across N tiles to saturate Fold8 LPDDR5X bandwidth!
 * ============================================================================ */
typedef struct {
    const void *a_ptr;
    const hx4_v81_tile_t *w_hx4;
    float *c_fp32;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t n_ktiles;
    int is_f32;
} dsp_hx4_gemv_job_t;

static void dsp_hx4_gemv_worker(uint32_t nt_start, uint32_t nt_end, void *arg) {
    const dsp_hx4_gemv_job_t *j = (const dsp_hx4_gemv_job_t *)arg;
    const uint32_t n_ktiles = j->n_ktiles;
    const uint32_t K = j->K;
    const uint32_t N = j->N;

    for (uint32_t m = 0u; m < j->M; ++m) {
        if (j->is_f32) {
            const float *arow = (const float *)j->a_ptr + (size_t)m * K;
            for (uint32_t nt = nt_start; nt < nt_end; ++nt) {
                HVX_Vector v_acc = Q6_V_vzero();
                const hx4_v81_tile_t *trow = j->w_hx4 + (size_t)nt * n_ktiles;
                if (nt + 1u < nt_end) {
                    hexrex_l2fetch_tile(trow + n_ktiles, n_ktiles * HX4_TILE_BYTES);
                }
                for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                    v_acc = hexrex_hvx_gemv_hx4_tile_sf(v_acc, arow + (kt << 5), &trow[kt]);
                }
                hexrex_vstoreu(j->c_fp32 + (size_t)m * N + (nt << 5), v_acc);
            }
        } else {
            const uint16_t *arow = (const uint16_t *)j->a_ptr + (size_t)m * K;
            for (uint32_t nt = nt_start; nt < nt_end; ++nt) {
                HVX_Vector v_acc = Q6_V_vzero();
                const hx4_v81_tile_t *trow = j->w_hx4 + (size_t)nt * n_ktiles;
                if (nt + 1u < nt_end) {
                    hexrex_l2fetch_tile(trow + n_ktiles, n_ktiles * HX4_TILE_BYTES);
                }
                for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                    v_acc = hexrex_hvx_gemv_hx4_tile_hf_sf(v_acc, arow + (kt << 5), &trow[kt]);
                }
                hexrex_vstoreu(j->c_fp32 + (size_t)m * N + (nt << 5), v_acc);
            }
        }
    }
}

typedef struct {
    uint8_t *wslot;
    const hx4_v81_tile_t *trow;
    int staged;
} dsp_unpack_hx4_job_t;

static void dsp_unpack_hx4_worker(uint32_t k0, uint32_t k1, void *arg) {
    const dsp_unpack_hx4_job_t *j = (const dsp_unpack_hx4_job_t *)arg;
    if (!j->staged && k1 > k0) hexrex_l2fetch_tile(j->trow + k0, (k1 - k0) * HX4_TILE_BYTES);
    for (uint32_t kti = k0; kti < k1; ++kti) {
        hexrex_hvx_unpack_hx4_tile_to_hmx_fp16(j->wslot + (size_t)kti * 2048u, &j->trow[kti]);
    }
}

static __attribute__((noinline)) void fold8_unpack_pairs(uint32_t count, const HVX_Vector *src, HVX_Vector *dst) {
    for (uint32_t i = 0; i < count; ++i) {
        hexrex_hvx_expand_hx4(dst + i * 32u, src + i * 9u, HX4_FIRST);
        hexrex_hvx_expand_hx4(dst + i * 32u + 16u, src + i * 9u, HX4_SECOND);
    }
}

static inline void fold8_unpack(uint8_t *dst, const uint8_t *src, uint32_t count, int staged) {
    /* Aligned direct reads can use the same nine bounded loads as DMA. */
    if (staged || ((uintptr_t)src & 127u) == 0u)
        fold8_unpack_pairs(count, (const HVX_Vector *)src, (HVX_Vector *)dst);
    else {
        dsp_unpack_hx4_job_t job = {dst, (const hx4_v81_tile_t *)src, 0};
        dsp_unpack_hx4_worker(0u, 2u * count, &job);
    }
}

static inline void dsp_unpack_hx4_strip_parallel(uint8_t *wslot, const hx4_v81_tile_t *trow, uint32_t kt_cnt) {
    if (kt_cnt >= 32u && g_active_hvx_pool && g_active_hvx_pool->active_workers > 0u) {
        dsp_unpack_hx4_job_t ujob = {wslot, trow, 0};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, kt_cnt, 8u, dsp_unpack_hx4_worker, &ujob);
    } else {
        for (uint32_t kti = 0u; kti < kt_cnt; ++kti) {
            hexrex_hvx_unpack_hx4_tile_to_hmx_fp16(wslot + (size_t)kti * 2048u, &trow[kti]);
        }
    }
}

typedef struct {
    uint8_t *wslot;
    const uint16_t *w_sub;
    uint32_t n_valid;
    uint32_t k_stride;
} dsp_pack_f16_wgt_job_t;

static void dsp_pack_f16_wgt_worker(uint32_t kt0, uint32_t kt1, void *arg) {
    const dsp_pack_f16_wgt_job_t *j = (const dsp_pack_f16_wgt_job_t *)arg;
    const uint32_t cnt = kt1 - kt0;
    if (cnt == 0u) return;
    hexrex_pack_wgt_nk_fp16_to_vtcm(j->wslot + (size_t)kt0 * 2048u, j->w_sub + (kt0 << 5), j->n_valid, cnt << 5,
                                    j->k_stride);
}

/* Normal projections use at most one weight slot per panel. OUT holds
 * two FP16 results followed by the DMA queue. LM reduction uses MOE.
 * A worker owns complete pairs of HX4 tiles (128-byte aligned) or complete
 * 32x2048 FP16 blocks, since each transpose reads all 32 input rows. */
#define FOLD8_RESULT_BYTES (2u * 2048u)
#define FOLD8_FP16_BLOCK   (32u * 2048u * sizeof(uint16_t))
#define FOLD8_FP16_GROUP   5u
_Static_assert(FOLD8_FP16_GROUP *FOLD8_FP16_BLOCK <= VTCM_SIZE_WGT_SLOT, "FP16 panel");
_Static_assert(FOLD8_RESULT_BYTES + 2u * FOLD8_FP16_GROUP * FOLD8_FP16_BLOCK <= VTCM_SIZE_OUT, "FP16 staging");
_Static_assert(FOLD8_RESULT_BYTES + 3u * (VTCM_SIZE_WGT_SLOT / 2048u) * HX4_TILE_BYTES <= VTCM_SIZE_OUT, "HX4 staging");
_Static_assert(64u * 10240u * sizeof(uint16_t) <= VTCM_SIZE_ACT, "two activation tiles");

/* Short 2048-wide projections can start HMX after two output tiles.
 * Queue six 72 KiB panels across the workers to keep DMA busy. The
 * seventh slot still belongs to the panel currently being unpacked. */
#define FOLD8_SHORT_TILES 2u
#define FOLD8_SHORT_DEPTH 7u
_Static_assert(FOLD8_RESULT_BYTES + FOLD8_SHORT_DEPTH * FOLD8_SHORT_TILES * 64u * HX4_TILE_BYTES <= VTCM_SIZE_OUT,
               "short HX4 staging");
_Static_assert(FOLD8_SHORT_TILES * 64u * 2048u <= VTCM_SIZE_WGT_SLOT, "short HX4 panel");
/* Six tiles let all HVX contexts process a SwiGLU tile. */
#define FOLD8_FFN_TILES 6u
_Static_assert(FOLD8_RESULT_BYTES + FOLD8_SHORT_DEPTH * FOLD8_FFN_TILES * 64u * HX4_TILE_BYTES <= VTCM_SIZE_OUT,
               "FFN gate/up staging");
_Static_assert(FOLD8_FFN_TILES * 64u * 2048u <= VTCM_SIZE_WGT_SLOT, "FFN gate/up panel");
_Static_assert(6144u / 32u >= (FOLD8_SHORT_DEPTH - 1u) * FOLD8_FFN_TILES,
               "initial DMA submissions stay in the gate projection");
_Static_assert((6144u / 32u) % FOLD8_FFN_TILES == 0u && (7680u / 32u) % FOLD8_FFN_TILES == 0u,
               "no panel may cross the gate/up boundary");
/* Each worker maintains its own queue of read-only DMA transfers.
 * Reuse a descriptor only after the corresponding packed panel has
 * been consumed. The expanded weight banks still alternate separately. */
typedef struct __attribute__((aligned(128))) {
    hexagon_udma_descriptor_type0_t desc;
} fold8_dma_slot_t;

static inline void fold8_submit(fold8_dma_slot_t *slot, fold8_dma_slot_t *prev, uint8_t *dst, const uint8_t *src,
                                uint32_t bytes) {
    slot->desc =
        (hexagon_udma_descriptor_type0_t){.length = bytes, .srcbypass = 1, .order = 0, .src = (void *)src, .dst = dst};
    __asm__ __volatile__("" ::: "memory");
    if (prev)
        Q6_dmlink_AA(&prev->desc, &slot->desc);
    else
        Q6_dmstart_A(&slot->desc);
}

static inline int fold8_ready(fold8_dma_slot_t *slot) {
    volatile hexagon_udma_descriptor_type0_t *d = &slot->desc;
    while (!d->dstate && (Q6_R_dmpoll() & 3u) == HEXAGON_UDMA_DM0_STATUS_RUN) {}
    __asm__ __volatile__("" ::: "memory");
    return d->dstate == HEXAGON_UDMA_DESC_DSTATE_COMPLETE;
}

#include "hexrex_w4a8_v81.h"

/* LM projection only needs 256 KiB of activations. Borrow the front of
 * ACT to double-buffer 14 output tiles per bank without touching OUT. */
#define LM_BANK_TILES   14u
#define LM_GREEDY_TILES 12u
#define LM_BANK_BYTES   (LM_BANK_TILES * 64u * 2048u)
_Static_assert(LM_GREEDY_TILES <= LM_BANK_TILES, "LM greedy panel");
_Static_assert(2u * LM_BANK_BYTES + 64u * 2048u * sizeof(uint16_t) <= VTCM_OFF_OUT - VTCM_OFF_WGT_A, "LM VTCM");
_Static_assert(FOLD8_RESULT_BYTES + 3u * LM_BANK_TILES * 64u * HX4_TILE_BYTES <= VTCM_SIZE_OUT, "LM DMA staging");

static void fold8_pack_input(const hexrex_vtcm_t *vtcm, uint8_t *act, const float *x, uint32_t rows, uint32_t K) {
    hexrex_hmx_init_identity_bias(hexrex_vtcm_bias_ptr(vtcm));
    for (uint32_t m = 0; m < rows; m += 32u) {
        const uint32_t valid = rows - m < 32u ? rows - m : 32u;
        hexrex_pack_act_f32_to_vtcm(act + m * K * 2u, x + m * K, valid, K, K);
    }
}

/* HMX interleaves two rows of 32 logits in each vector. Each lane
 * remembers the first tile that attained its maximum. A 16-bit tile
 * index covers all 4,000 tiles of the 128k vocabulary. */
typedef struct {
    HVX_Vector score[16];
    HVX_Vector tile[16];
} fold8_top1_t;
_Static_assert(sizeof(fold8_top1_t) <= VTCM_SIZE_MOE, "LM greedy scratch");

static inline void fold8_top1_update(fold8_top1_t *best, const HVX_Vector *scores, uint32_t index, uint32_t rows) {
    HVX_Vector tile = Q6_Vh_vsplat_R(index);
#pragma unroll 2
    for (uint32_t p = 0; p < (rows + 1u) / 2u; ++p) {
        HVX_Vector x = scores[p], prev = best->score[p];
        HVX_VectorPred take = Q6_Q_vcmp_gt_VhfVhf(x, prev);
        best->score[p] = Q6_V_vmux_QVV(take, x, prev);
        best->tile[p] = Q6_V_vmux_QVV(take, tile, best->tile[p]);
    }
}

typedef struct {
    const hexrex_vtcm_t *vtcm;
    const float *x;
    const void *w;
    float *out;
    fold8_top1_t *top1;
    uint32_t rows, width, stride, kt, threads;
    int hx4, lm_head;
    const void *up, *down;
    _Atomic uint32_t consumed;
    _Atomic uint32_t done[HEXREX_DSP_MAX_WORKERS];
} fold8_product_job_t;

/* Each FFN projection has a whole number of panels. The
 * gate and up projections share the same input and DMA pipeline. */
#define FOLD8_FFN_INPUT (1024u * 1024u)
_Static_assert(2u * 32u * 7680u * sizeof(uint16_t) <= VTCM_SIZE_MOE, "FFN gate and up");
_Static_assert(32u * 7680u * sizeof(uint16_t) <= FOLD8_FFN_INPUT, "FFN down input");
_Static_assert(FOLD8_FFN_INPUT + 32u * 2048u * sizeof(uint16_t) <= VTCM_SIZE_ACT, "FFN shared input");

/* HMX stores interleaved pairs of rows, exactly the order consumed by
 * the next HMX activation load. Keep the FP32 SwiGLU and both FP16
 * rounding points of the four-command path. */
static inline __attribute__((always_inline)) void fold8_glu(const fold8_product_job_t *j, uint32_t n) {
    const HVX_Vector *gate = (const HVX_Vector *)hexrex_vtcm_moe_ptr(j->vtcm);
    const HVX_Vector *up = gate + (j->width / 32u) * 16u;
    HVX_Vector *dst = (HVX_Vector *)hexrex_vtcm_act_ptr(j->vtcm);
    const HVX_Vector one = Q6_V_vsplat_R(0x3c003c00);
    const uint32_t pairs = (j->rows + 1u) >> 1;

#pragma unroll 2
    for (uint32_t r = 0; r < pairs; r++) {
        uint32_t i = n * 16u + r;
        HVX_VectorPair g = Q6_Wqf32_vmpy_VhfVhf(gate[i], one);
        HVX_VectorPair u = Q6_Wqf32_vmpy_VhfVhf(up[i], one);
        HVX_Vector v0 = hexrex_hvx_swiglu_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(g)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(u)));
        HVX_Vector v1 = hexrex_hvx_swiglu_f32(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(g)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(u)));
        dst[i] = Q6_Vhf_equals_Wqf32(
            Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(v1, Q6_V_vzero()), Q6_Vqf32_vadd_VsfVsf(v0, Q6_V_vzero())));
    }
}

/* Start the next HMX tile before draining the previous result. Retire
 * tiles in order so ties in the vocabulary projection keep the first ID. */
static inline void fold8_store(const fold8_product_job_t *j, uint8_t *tile, uint32_t index) {
    const uint8_t *src = tile + (index & 1u) * 2048u;
    if (j->top1)
        fold8_top1_update(j->top1, (const HVX_Vector *)src, index, j->rows);
    else
        hexrex_accum_out_vtcm_to_f32(j->out + index * 32u, src, j->rows, j->stride, 0);
}

/* One worker per contiguous stripe. The controller owns the HMX lock.
 * The next packed stripe can be fetched while the current stripe unpacks;
 * its expanded bank may be reused only after HMX has consumed it. */
static void fold8_run(uint32_t lane, uint32_t end, void *arg) {
    (void)end;
    fold8_product_job_t *j = arg;
    const hexrex_vtcm_t *vtcm = j->vtcm;
    uint32_t kt = j->kt, rows = j->rows;
    const int hx4 = j->hx4;
    uint32_t lanes = j->threads > 1u ? j->threads - 1u : 1u;
    uint32_t tile_bytes = kt * 2048u;
    uint32_t group = hx4 ? VTCM_SIZE_WGT_SLOT / tile_bytes : FOLD8_FP16_GROUP;
    const int lm = j->lm_head && hx4 && kt == 64u;
    /* The long LM projection sustains throughput with wider panels. */
    const int small = hx4 && kt == 64u && !lm && rows <= 32u;
    if (small) group = FOLD8_SHORT_TILES;
    if (lm) group = j->top1 ? LM_GREEDY_TILES : LM_BANK_TILES;
    uint32_t tiles = j->width / 32u;
    uint32_t unit_bytes = hx4 ? 2u * HX4_TILE_BYTES : FOLD8_FP16_BLOCK;
    uint32_t units = hx4 ? kt / 2u : 1u;
    uint32_t chunk = group * units * unit_bytes;
    uint8_t *tile = hexrex_vtcm_out_ptr(vtcm);
    uint8_t *panel[2] = {hexrex_vtcm_wgt_a(vtcm), hexrex_vtcm_wgt_b(vtcm)};
    uint8_t *act = hexrex_vtcm_act_ptr(vtcm);
    if (lm) {
        panel[1] = panel[0] + LM_BANK_BYTES;
        act = panel[1] + LM_BANK_BYTES;
    }
    int controller = lane == 0u;
    /* With all six HVX contexts, the controller unpacks the final stripe
     * while waiting for the five workers. Counts are pairs of HX4 tiles.
     * The longer reductions leave less time to help on large LM batches. */
    uint32_t assist = 0u;
    if (j->threads == 6u) {
        if (small)
            assist = 4u;
        else if (lm && rows <= 16u)
            assist = 44u;
    }
    int worker = lane || j->threads == 1u || assist;
    uint32_t id = lane ? lane - 1u : 0u;
    /* A fast worker can start the last DMA while a slower worker still
     * unpacks the previous use of that bank. Never repartition a tail:
     * truncate each worker's own stripe to the remaining units. */
    const uint32_t shared = group * units - assist;
    const uint32_t lo = controller && assist ? shared : shared * id / lanes;
    const uint32_t limit = controller && assist ? group * units : shared * (id + 1u) / lanes;
    const uint32_t depth = small ? FOLD8_SHORT_DEPTH : hx4 ? 3u : 2u;
    const uint32_t lead = depth - 1u;
    uint8_t *stage = tile + FOLD8_RESULT_BYTES;
    fold8_dma_slot_t slots[FOLD8_SHORT_DEPTH];
    uint32_t read = 0u, tail = 0u;
    const int active = worker && lo < tiles * units;
    int staged = active;
    if (active) {
        for (uint32_t q = 0u; q < lead; ++q) {
            if (tiles * units <= q * group * units + lo) break;
            uint32_t rem = tiles * units - q * group * units;
            uint32_t hi = rem < limit ? rem : limit;
            size_t off = q * chunk + lo * unit_bytes;
            fold8_submit(&slots[q], q ? &slots[q - 1u] : NULL, stage + off, (const uint8_t *)j->w + off,
                         (hi - lo) * unit_bytes);
            tail = q;
        }
    }
    if (controller && j->x) fold8_pack_input(vtcm, act, j->x, rows, kt * 32u);
    uint32_t bank = 0;
    for (uint32_t nt = 0; nt < tiles; nt += group) {
        uint32_t count = tiles - nt < group ? tiles - nt : group;
        if (worker && lo < count * units) {
            const uint8_t *src = (const uint8_t *)j->w + nt * units * unit_bytes;
            uint32_t n = count * units;
            uint32_t hi = n < limit ? n : limit;
            if (staged) staged = fold8_ready(&slots[read]);
            if (staged) {
                uint32_t next = nt + lead * group;
                if (next < tiles && (tiles - next) * units > lo) {
                    uint32_t rem = (tiles - next) * units;
                    uint32_t last = rem < limit ? rem : limit;
                    uint32_t push = tail + 1u == depth ? 0u : tail + 1u;
                    fold8_submit(&slots[push], &slots[tail], stage + push * chunk + lo * unit_bytes,
                                 (const uint8_t *)j->w + next * units * unit_bytes + lo * unit_bytes,
                                 (last - lo) * unit_bytes);
                    tail = push;
                }
                src = stage + read * chunk;
                read = read + 1u == depth ? 0u : read + 1u;
            }
            if (nt >= 2u * group) {
                while (atomic_load_explicit(&j->consumed, memory_order_acquire) < nt - group) {}
            }
            if (hx4) {
                fold8_unpack(panel[bank] + lo * 4096u, src + lo * unit_bytes, hi - lo, staged);
            } else {
                for (uint32_t i = lo; i < hi; ++i)
                    hexrex_pack_wgt_nk_fp16_to_vtcm(panel[bank] + i * unit_bytes,
                                                    (const uint16_t *)(src + i * unit_bytes), 32u, 2048u, 2048u);
            }
        }
        if (lane) atomic_store_explicit(&j->done[id], nt + count, memory_order_release);
        if (controller) {
            for (uint32_t i = 0; i + 1u < j->threads; ++i)
                while (atomic_load_explicit(&j->done[i], memory_order_acquire) <= nt) {}
            for (uint32_t t = 0; t < count; ++t) {
                if (rows <= 32u) {
                    uint32_t index = nt + t;
                    hexrex_hmx_mpy_fp16_32x32(act, panel[bank] + t * tile_bytes, tile + (index & 1u) * 2048u,
                                              hexrex_vtcm_bias_ptr(vtcm), kt);
                    if (index) fold8_store(j, tile, index - 1u);
                    continue;
                }
                for (uint32_t m = 0; m < rows; m += 32u) {
                    uint32_t valid = rows - m < 32u ? rows - m : 32u;
                    hexrex_hmx_mpy_fp16_32x32(act + m * kt * 64u, panel[bank] + t * tile_bytes, tile,
                                              hexrex_vtcm_bias_ptr(vtcm), kt);
                    hexrex_accum_out_vtcm_to_f32(j->out + m * j->stride + (nt + t) * 32u, tile, valid, j->stride, 0);
                }
            }
            atomic_store_explicit(&j->consumed, nt + count, memory_order_release);
        }
        bank ^= 1u;
    }
    if (controller && rows <= 32u && tiles) fold8_store(j, tile, tiles - 1u);
    /* Drain even if an incomplete descriptor forced direct reads. */
    if (active) (void)Q6_R_dmwait();
}

/* Gate, up and down use a single queue. One DMA unit is two HX4 tiles,
 * or nine HVX vectors. Down panels are smaller than gate/up panels.
 * Keep each thread inside its original slot even as the split changes. */
#define FFN_PAIRS       (FOLD8_FFN_TILES * 32u)
#define FFN_PAIR_BYTES  (2u * HX4_TILE_BYTES)
#define FFN_STAGE_BYTES (FFN_PAIRS * FFN_PAIR_BYTES)
_Static_assert(HEXREX_DSP_MAX_WORKERS == 5u && FOLD8_FFN_TILES == 6u, "Fold8 FFN partition");
_Static_assert(FFN_PAIRS == 192u && FFN_PAIR_BYTES == 1152u, "Fold8 staging units");

typedef struct {
    uint32_t first, count;
} fold8_stripe_t;

static inline fold8_stripe_t fold8_stripe(uint32_t pairs, uint32_t assist, uint32_t id, uint32_t threads) {
    if (threads == 6u && id == 5u) return (fold8_stripe_t){pairs - assist, assist};
    if (threads == 6u) {
        pairs -= assist;
        threads--;
    }
    uint32_t first = pairs * id / threads;
    return (fold8_stripe_t){first, pairs * (id + 1u) / threads - first};
}

static inline const uint8_t *fold8_ffn_src(const fold8_product_job_t *j, uint32_t i, uint32_t split,
                                           uint32_t down_pairs, uint32_t gate_first, uint32_t down_first) {
    if (i >= 2u * split)
        return (const uint8_t *)j->down + ((i - 2u * split) * down_pairs + down_first) * FFN_PAIR_BYTES;
    const uint8_t *weights = i < split ? j->w : j->up;
    uint32_t offset = i < split ? i : i - split;
    return weights + (offset * FFN_PAIRS + gate_first) * FFN_PAIR_BYTES;
}

static inline void fold8_glu_panel(const fold8_product_job_t *j, uint32_t panel, uint32_t id) {
    for (uint32_t t = id; t < FOLD8_FFN_TILES; t += j->threads) fold8_glu(j, panel * FOLD8_FFN_TILES + t);
}

static void fold8_ffn_run(uint32_t lane, uint32_t end, void *arg) {
    (void)end;
    fold8_product_job_t *j = arg;
    const hexrex_vtcm_t *v = j->vtcm;
    const uint32_t id = lane ? lane - 1u : j->threads - 1u;
    const uint32_t split = j->width / (32u * FOLD8_FFN_TILES);
    const uint32_t down_pairs = j->width / 64u, finish = 2u * split + 64u;
    const fold8_stripe_t gate = fold8_stripe(FFN_PAIRS, 28u, id, j->threads);
    const fold8_stripe_t down = fold8_stripe(down_pairs, down_pairs == 120u ? 10u : 6u, id, j->threads);
    /* Match the source offset modulo 1 KiB. With six threads the five
     * worker stripes shrink from 32/33 pairs to 22/18 and the controller
     * from 28 to 10/6. Smaller pools have at least 14 spare pairs each. */
    uint32_t pad = ((down.first - gate.first) & 7u) * FFN_PAIR_BYTES;
    uint8_t *out = hexrex_vtcm_out_ptr(v);
    uint8_t *input = hexrex_vtcm_act_ptr(v) + FOLD8_FFN_INPUT;
    uint8_t *stage = out + FOLD8_RESULT_BYTES + gate.first * FFN_PAIR_BYTES;
    fold8_dma_slot_t slots[FOLD8_SHORT_DEPTH];
    const uint32_t lead = FOLD8_SHORT_DEPTH - 1u;
    for (uint32_t i = 0; i < lead; i++) {
        fold8_submit(&slots[i], i ? &slots[i - 1u] : NULL, stage + i * FFN_STAGE_BYTES,
                     (const uint8_t *)j->w + i * FFN_STAGE_BYTES + gate.first * FFN_PAIR_BYTES,
                     gate.count * FFN_PAIR_BYTES);
    }
    if (!lane) fold8_pack_input(v, input, j->x, j->rows, 2048u);
    uint32_t read = 0, push = lead, tail = lead - 1u;
    int staged = 1;
    for (uint32_t i = 0; i < finish; i++) {
        const int is_down = i >= 2u * split;
        const fold8_stripe_t stripe = is_down ? down : gate;
        if (staged) staged = fold8_ready(slots + read);
        const uint8_t *src;
        if (staged) {
            uint32_t p = i + lead;
            if (p < finish) {
                const uint8_t *w = fold8_ffn_src(j, p, split, down_pairs, gate.first, down.first);
                uint8_t *dst = stage + push * FFN_STAGE_BYTES + (p < 2u * split ? 0u : pad);
                fold8_submit(slots + push, slots + tail, dst, w,
                             FFN_PAIR_BYTES * (p < 2u * split ? gate.count : down.count));
                tail = push;
                push = push + 1u == FOLD8_SHORT_DEPTH ? 0u : push + 1u;
            }
            src = stage + read * FFN_STAGE_BYTES + (is_down ? pad : 0u);
            read = read + 1u == FOLD8_SHORT_DEPTH ? 0u : read + 1u;
        } else {
            src = fold8_ffn_src(j, i, split, down_pairs, gate.first, down.first);
        }
        /* Reusing this bank means HMX has stored the result from i-2.
         * Overlap the last two SwiGLU panels with the first down unpack. */
        if (i >= 2u)
            while (atomic_load_explicit(&j->consumed, memory_order_acquire) < i - 1u) {}
        if (i >= split + 2u && i <= 2u * split) fold8_glu_panel(j, i - split - 2u, id);
        uint8_t *bank = i & 1u ? hexrex_vtcm_wgt_b(v) : hexrex_vtcm_wgt_a(v);
        fold8_unpack(bank + stripe.first * 4096u, src, stripe.count, staged);
        if (i == 2u * split) {
            while (atomic_load_explicit(&j->consumed, memory_order_acquire) < i) {}
            fold8_glu_panel(j, split - 1u, id);
        }
        if (lane)
            atomic_store_explicit(&j->done[id], i + 1u, memory_order_release);
        else {
            for (uint32_t k = 0; k + 1u < j->threads; k++)
                while (atomic_load_explicit(&j->done[k], memory_order_acquire) <= i) {}
            if (!is_down) {
                for (uint32_t t = 0; t < FOLD8_FFN_TILES; ++t)
                    hexrex_hmx_mpy_fp16_32x32(input, bank + t * 64u * 2048u,
                                              hexrex_vtcm_moe_ptr(v) + (i * FOLD8_FFN_TILES + t) * 2048u,
                                              hexrex_vtcm_bias_ptr(v), 64u);
            } else {
                uint32_t index = i - 2u * split;
                hexrex_hmx_mpy_fp16_32x32(hexrex_vtcm_act_ptr(v), bank, out + (index & 1u) * 2048u,
                                          hexrex_vtcm_bias_ptr(v), 2u * down_pairs);
                if (index) fold8_store(j, out, index - 1u);
            }
            atomic_store_explicit(&j->consumed, i + 1u, memory_order_release);
        }
    }
    if (!lane) fold8_store(j, out, 63u);
    (void)Q6_R_dmwait();
}

static void fold8_product(const hexrex_vtcm_t *vtcm, const float *x, const void *w, float *out, uint32_t rows,
                          uint32_t width, uint32_t stride, uint32_t kt, int hx4, int lm_head) {
    uint32_t threads = g_active_hvx_pool ? g_active_hvx_pool->active_workers + 1u : 1u;
    fold8_product_job_t job = {.vtcm = vtcm,
                               .x = x,
                               .w = w,
                               .out = out,
                               .rows = rows,
                               .width = width,
                               .stride = stride,
                               .kt = kt,
                               .threads = threads,
                               .hx4 = hx4,
                               .lm_head = lm_head};
    hexrex_dsp_pool_parallel_for(g_active_hvx_pool, threads, 1u, fold8_run, &job);
}

int hexrex_v81_ffn_hx4(const hexrex_vtcm_t *vtcm, const float *x, const void *gate, const void *up, const void *down,
                       float *out, uint32_t rows, uint32_t width) {
    if (!g_hmx_enabled || !vtcm || !vtcm->base || vtcm->size < VTCM_OFF_STATE || !rows || rows > 32u ||
        (width != 6144u && width != 7680u))
        return HEXREX_ERR_INVALID;
    uint32_t threads = g_active_hvx_pool ? g_active_hvx_pool->active_workers + 1u : 1u;
    fold8_product_job_t job = {.vtcm = vtcm,
                               .x = x,
                               .w = gate,
                               .up = up,
                               .down = down,
                               .out = out,
                               .stride = 2048u,
                               .rows = rows,
                               .width = width,
                               .threads = threads};
    hexrex_dsp_pool_parallel_for(g_active_hvx_pool, threads, 1u, fold8_ffn_run, &job);
    return HEXREX_OK;
}

static int matmul_hx4_impl(const hexrex_vtcm_t *vtcm, const void *a_ptr, int is_f32, const hx4_v81_tile_t *w_hx4,
                           float *c_fp32, uint32_t M, uint32_t N, uint32_t K) {
    if ((K & 31u) != 0u || (N & 31u) != 0u || K == 0u || N == 0u || M == 0u) {
        return HEXREX_ERR_INVALID;
    }
    const uint32_t n_ktiles = K >> 5;
    const uint32_t n_ntiles = N >> 5;

    /* Use the same FP16 accumulation and rounding for single-token
     * decode and tree verification, including the two-row tail. */
    if (g_hmx_enabled && vtcm && vtcm->base && is_f32 && M <= 64u &&
        (K == 2048u || K == 6144u || K == 7680u || K == 10240u)) {
        fold8_product(vtcm, a_ptr, w_hx4, c_fp32, M, N, N, n_ktiles, 1, 0);
        return HEXREX_OK;
    }

    if (M <= 2u || !g_hmx_enabled || !vtcm || !vtcm->base) {
        dsp_hx4_gemv_job_t job = {a_ptr, w_hx4, c_fp32, M, N, K, n_ktiles, is_f32};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, n_ntiles, 2u, dsp_hx4_gemv_worker, &job);
        return HEXREX_OK;
    }

    /* HMX path for prefill & DFlash2 tree verification (M >= 3) with 6x HVX unpack & tail dispatch! */
    uint8_t *vtcm_bias = hexrex_vtcm_bias_ptr(vtcm);
    uint8_t *vtcm_act = hexrex_vtcm_act_ptr(vtcm);
    uint8_t *vtcm_wgt[2] = {hexrex_vtcm_wgt_a(vtcm), hexrex_vtcm_wgt_b(vtcm)};
    uint8_t *vtcm_out = hexrex_vtcm_out_ptr(vtcm);

    hexrex_hmx_init_identity_bias(vtcm_bias);

    const uint32_t max_k_tiles = VTCM_SIZE_WGT_SLOT / 2048u;
    const uint32_t chunk_kt = (n_ktiles < max_k_tiles) ? n_ktiles : max_k_tiles;

    for (uint32_t m0 = 0; m0 < M; m0 += 32u) {
        const uint32_t m_valid = (M - m0 < 32u) ? (M - m0) : 32u;
        if (m_valid <= 2u) {
            const void *a_sub = is_f32 ? (const void *)((const float *)a_ptr + (size_t)m0 * K)
                                       : (const void *)((const uint16_t *)a_ptr + (size_t)m0 * K);
            dsp_hx4_gemv_job_t job = {a_sub, w_hx4, c_fp32 + (size_t)m0 * N, m_valid, N, K, n_ktiles, is_f32};
            hexrex_dsp_pool_parallel_for(g_active_hvx_pool, n_ntiles, 2u, dsp_hx4_gemv_worker, &job);
            continue;
        }

        for (uint32_t kt0 = 0; kt0 < n_ktiles; kt0 += chunk_kt) {
            const uint32_t kt_cnt = (n_ktiles - kt0 < chunk_kt) ? (n_ktiles - kt0) : chunk_kt;
            const uint32_t k_sub = kt_cnt << 5;
            const int accum = (kt0 > 0u) ? 1 : 0;
            if (is_f32) {
                hexrex_pack_act_f32_to_vtcm(vtcm_act, (const float *)a_ptr + (size_t)m0 * K + (kt0 << 5), m_valid,
                                            k_sub, K);
            } else {
                hexrex_pack_act_fp16_to_vtcm(vtcm_act, (const uint16_t *)a_ptr + (size_t)m0 * K + (kt0 << 5), m_valid,
                                             k_sub, K);
            }

            uint32_t bank = 0u;
            const uint32_t group = kt_cnt == n_ktiles ? max_k_tiles / kt_cnt : 1u;
            for (uint32_t nt = 0; nt < n_ntiles; nt += group) {
                const hx4_v81_tile_t *trow = w_hx4 + (size_t)nt * n_ktiles + kt0;
                uint32_t cnt = n_ntiles - nt < group ? n_ntiles - nt : group;
                uint8_t *wslot = vtcm_wgt[bank];
                if (nt + group < n_ntiles) {
                    uint32_t next = n_ntiles - nt - group;
                    hexrex_l2fetch_tile(trow + group * n_ktiles,
                                        (next < group ? next : group) * kt_cnt * HX4_TILE_BYTES);
                }
                dsp_unpack_hx4_strip_parallel(wslot, trow, kt_cnt * cnt);
                for (uint32_t t = 0; t < cnt; ++t) {
                    hexrex_hmx_mpy_fp16_32x32(vtcm_act, wslot + t * kt_cnt * 2048u, vtcm_out, vtcm_bias, kt_cnt);
                    hexrex_accum_out_vtcm_to_f32(c_fp32 + (size_t)m0 * N + ((nt + t) << 5), vtcm_out, m_valid, N,
                                                 accum);
                }
                bank ^= 1u;
            }
        }
    }
    return HEXREX_OK;
}

int hexrex_v81_matmul_hx4_hmx(const hexrex_vtcm_t *vtcm, const uint16_t *a_fp16, const hx4_v81_tile_t *w_hx4,
                              float *c_fp32, uint32_t M, uint32_t N, uint32_t K) {
    return matmul_hx4_impl(vtcm, a_fp16, 0, w_hx4, c_fp32, M, N, K);
}

int hexrex_v81_matmul_hx4_f32_hmx(const hexrex_vtcm_t *vtcm, const float *a_f32, const hx4_v81_tile_t *w_hx4,
                                  float *c_fp32, uint32_t M, uint32_t N, uint32_t K) {
    return matmul_hx4_impl(vtcm, a_f32, 1, w_hx4, c_fp32, M, N, K);
}

/* Fast pure-HVX IEEE-754 reciprocal for positive lanes (0 where x <= 1e-20f): 23-bit exact in ~12 cycles */
static inline HVX_Vector hvx_rcp_pos_sf(HVX_Vector x) {
    const HVX_Vector v_magic = Q6_V_vsplat_R(0x7EF311C3);
    const HVX_Vector v_two = hexrex_hvx_splat_f32(2.0f);
    const HVX_Vector v_one = hexrex_hvx_splat_f32(1.0f);
    const HVX_Vector v_eps = hexrex_hvx_splat_f32(1e-20f);
    HVX_VectorPred p_gt = Q6_Q_vcmp_gt_VsfVsf(x, v_eps);
    HVX_Vector xs = Q6_V_vmux_QVV(p_gt, x, v_one);
    HVX_Vector y = Q6_Vw_vsub_VwVw(v_magic, xs);
    HVX_Vector xy0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xs, y));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_two, xy0))));
    HVX_Vector xy1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xs, y));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_two, xy1))));
    return Q6_V_vmux_QVV(p_gt, y, Q6_V_vzero());
}

/* Amortize dispatch over output columns. The per-channel correction and
 * scale travel with each panel, after the packed HMX weights. */
typedef struct {
    const hx4_v81_tile_t *weights;
    uint8_t *panel;
    HVX_Vector *meta;
    uint32_t kt_stride;
    uint32_t kt_count;
} i8_panel_job_t;

static void i8_panel_worker(uint32_t start, uint32_t end, void *arg) {
    const i8_panel_job_t *job = arg;
    const uint32_t count = job->kt_count;
    const HVX_Vector half = hexrex_hvx_splat_f32(0.5f);
    const HVX_Vector limit = hexrex_hvx_splat_f32(15.0f);
    for (uint32_t n = start; n < end; ++n) {
        const hx4_v81_tile_t *row = job->weights + n * job->kt_stride;
        if (n + 1 < end) hexrex_l2fetch_tile(row + job->kt_stride, count * HX4_TILE_BYTES);
        HVX_Vector scales[16];
        HVX_Vector peak = Q6_V_vzero();
        for (uint32_t t = 0; t < count; ++t) {
            scales[t] = hexrex_hvx_scales_hf_to_sf(hexrex_hvx_load_tile_scales_hf(row + t));
            peak = Q6_Vsf_vmax_VsfVsf(peak, scales[t]);
        }
        HVX_Vector factor = Q6_Vsf_vmpy_VsfVsf(hvx_rcp_pos_sf(peak), limit);
        HVX_Vector sum = Q6_V_vzero();
        for (uint32_t t = 0; t < count; ++t) {
            HVX_Vector v = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmpy_VsfVsf(scales[t], factor), limit);
            HVX_Vector q = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(v, half));
            q = Q6_V_vor_VV(q, Q6_Vw_vasl_VwR(q, 8));
            q = Q6_V_vor_VV(q, Q6_Vw_vasl_VwR(q, 16));
            hexrex_hvx_unpack_hx4_tile_to_hmx_i8(job->panel + (n * count + t) * 1024u, row + t, q, &sum);
        }
        job->meta[2u * n] = Q6_Vsf_vmpy_VsfVsf(peak, hexrex_hvx_splat_f32(128.0f / 15.0f));
        job->meta[2u * n + 1u] = Q6_Vsf_equals_Vw(sum);
    }
}

int hexrex_v81_matmul_hx4_w8a8_hmx(const hexrex_vtcm_t *vtcm, const float *a_f32, const hx4_v81_tile_t *w_hx4,
                                   float *c_fp32, uint32_t M, uint32_t N, uint32_t K) {
    if (!a_f32 || !w_hx4 || !c_fp32 || (K & 31u) != 0u || (N & 31u) != 0u || K == 0u || N == 0u || M == 0u) {
        return HEXREX_ERR_INVALID;
    }
    const uint32_t n_ktiles = K >> 5;
    const uint32_t n_ntiles = N >> 5;
    if (M <= 2u || !g_hmx_enabled || !vtcm || !vtcm->base) {
        dsp_hx4_gemv_job_t job = {a_f32, w_hx4, c_fp32, M, N, K, n_ktiles, 1};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, n_ntiles, 2u, dsp_hx4_gemv_worker, &job);
        return HEXREX_OK;
    }

    uint8_t *vtcm_bias = hexrex_vtcm_bias_ptr(vtcm);
    uint8_t *vtcm_act = hexrex_vtcm_act_ptr(vtcm);
    uint8_t *vtcm_wgt[2] = {hexrex_vtcm_wgt_a(vtcm), hexrex_vtcm_wgt_b(vtcm)};
    uint8_t *vtcm_out = hexrex_vtcm_out_ptr(vtcm);

    /* bias = 0x1C00 (FP16 2^-8 => sum >> 9, i.e., 512 * o16 = sum((q_a + 128) * w8)):
     * With K_sub <= 512, |sum| <= 512*255*120 = 15,667,200 => |o16| <= 30,600 < 32,767! */
    hexrex_hmx_init_w8a16_bias(vtcm_bias, 0x1C00u);

    for (uint32_t m0 = 0; m0 < M; m0 += 32u) {
        uint32_t rows = M - m0 < 32u ? M - m0 : 32u;
        if (rows <= 2u) {
            dsp_hx4_gemv_job_t job = {a_f32 + (size_t)m0 * K, w_hx4, c_fp32 + (size_t)m0 * N, rows, N, K, n_ktiles, 1};
            hexrex_dsp_pool_parallel_for(g_active_hvx_pool, n_ntiles, 2u, dsp_hx4_gemv_worker, &job);
            continue;
        }
        for (uint32_t k0 = 0; k0 < n_ktiles; k0 += 16u) {
            uint32_t count = n_ktiles - k0 < 16u ? n_ktiles - k0 : 16u;
            float a_scales[32];
            hexrex_pack_act_f32_to_u16_vtcm(vtcm_act, a_f32 + (size_t)m0 * K + k0 * 32u, rows, count * 32u, K,
                                            a_scales);
            for (uint32_t nt = 0; nt < n_ntiles; nt += 60u) {
                uint32_t width = n_ntiles - nt < 60u ? n_ntiles - nt : 60u;
                uint8_t *slot = vtcm_wgt[(nt / 60u) & 1u];
                HVX_Vector *meta = (HVX_Vector *)(slot + width * count * 1024u);
                i8_panel_job_t job = {w_hx4 + nt * n_ktiles + k0, slot, meta, n_ktiles, count};
                hexrex_dsp_pool_parallel_for(g_active_hvx_pool, width, 1u, i8_panel_worker, &job);
                for (uint32_t i = 0; i < width; ++i) {
                    hexrex_hmx_mpy_u16s8_32x32(vtcm_act, slot + i * count * 1024u, vtcm_out, vtcm_bias, count);
                    hexrex_accum_out_vtcm_i16_to_f32(c_fp32 + (size_t)m0 * N + (nt + i) * 32u, vtcm_out, rows, N,
                                                     a_scales, meta[2u * i], meta[2u * i + 1u], 4.0f, k0 != 0u);
                }
            }
        }
    }
    return HEXREX_OK;
}

/* ============================================================================
 * Multi-HVX-128B FP16-Weight Linear Kernel: Y[M, N] = X_f32[M, K] * W_f16[N, K]^T
 * Used by LFM3-1.7B high-precision FP16 projections (conv.out_proj, k_proj, v_proj)
 * directly inside zero-copy fused SPSC ring batches across up to 6 HVX threads!
 * ============================================================================ */
static inline float hvx_reduce_sum_sf(HVX_Vector v_sf) {
    v_sf = hexrex_hvx_vadd_sf_ror(v_sf, 64);
    v_sf = hexrex_hvx_vadd_sf_ror(v_sf, 32);
    v_sf = hexrex_hvx_vadd_sf_ror(v_sf, 16);
    v_sf = hexrex_hvx_vadd_sf_ror(v_sf, 8);
    v_sf = hexrex_hvx_vadd_sf_ror(v_sf, 4);
    float partial[32] __attribute__((aligned(128)));
    *(HVX_Vector *)partial = v_sf;
    return partial[0];
}

typedef struct {
    const float *x_f32;
    const uint16_t *w_f16;
    float *y_f32;
    uint32_t M;
    uint32_t N;
    uint32_t K;
} dsp_linear_f16_job_t;

static void dsp_linear_f16_worker(uint32_t n_start, uint32_t n_end, void *arg) {
    const dsp_linear_f16_job_t *j = (const dsp_linear_f16_job_t *)arg;
    const uint32_t M = j->M;
    const uint32_t N = j->N;
    const uint32_t K = j->K;
    const uint32_t k_vec = K & ~63u;
    const HVX_Vector v_one_hf = Q6_V_vsplat_R(0x3C003C00);

    for (uint32_t n = n_start; n < n_end; ++n) {
        const uint16_t *wrow = j->w_f16 + (size_t)n * K;
        if (n + 1u < n_end) {
            hexrex_l2fetch_tile(wrow + K, K * sizeof(uint16_t));
        }

        uint32_t m = 0u;
        for (; m + 4u <= M; m += 4u) {
            const float *x0 = j->x_f32 + (size_t)(m + 0u) * K;
            const float *x1 = j->x_f32 + (size_t)(m + 1u) * K;
            const float *x2 = j->x_f32 + (size_t)(m + 2u) * K;
            const float *x3 = j->x_f32 + (size_t)(m + 3u) * K;
            HVX_Vector a0 = Q6_V_vzero();
            HVX_Vector a1 = Q6_V_vzero();
            HVX_Vector a2 = Q6_V_vzero();
            HVX_Vector a3 = Q6_V_vzero();
            for (uint32_t k = 0u; k < k_vec; k += 64u) {
                HVX_Vector vw_hf = hexrex_vloadu(wrow + k);
                HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(vw_hf, v_one_hf);
                HVX_Vector v_ev = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
                HVX_Vector v_od = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
                HVX_VectorPair seq = Q6_W_vshuff_VVR(v_od, v_ev, -4);
                HVX_Vector w0 = Q6_V_lo_W(seq);
                HVX_Vector w1 = Q6_V_hi_W(seq);

                a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w0, hexrex_vloadu(x0 + k)), a0));
                a0 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w1, hexrex_vloadu(x0 + k + 32u)), a0));
                a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w0, hexrex_vloadu(x1 + k)), a1));
                a1 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w1, hexrex_vloadu(x1 + k + 32u)), a1));
                a2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w0, hexrex_vloadu(x2 + k)), a2));
                a2 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w1, hexrex_vloadu(x2 + k + 32u)), a2));
                a3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w0, hexrex_vloadu(x3 + k)), a3));
                a3 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w1, hexrex_vloadu(x3 + k + 32u)), a3));
            }
            float s0 = hvx_reduce_sum_sf(a0);
            float s1 = hvx_reduce_sum_sf(a1);
            float s2 = hvx_reduce_sum_sf(a2);
            float s3 = hvx_reduce_sum_sf(a3);
            for (uint32_t k = k_vec; k < K; ++k) {
                float wf = hexrex_fp16_to_f32(wrow[k]);
                s0 += wf * x0[k];
                s1 += wf * x1[k];
                s2 += wf * x2[k];
                s3 += wf * x3[k];
            }
            j->y_f32[(size_t)(m + 0u) * N + n] = s0;
            j->y_f32[(size_t)(m + 1u) * N + n] = s1;
            j->y_f32[(size_t)(m + 2u) * N + n] = s2;
            j->y_f32[(size_t)(m + 3u) * N + n] = s3;
        }
        for (; m < M; ++m) {
            const float *xm = j->x_f32 + (size_t)m * K;
            HVX_Vector a0 = Q6_V_vzero();
            for (uint32_t k = 0u; k < k_vec; k += 64u) {
                HVX_Vector vw_hf = hexrex_vloadu(wrow + k);
                HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(vw_hf, v_one_hf);
                HVX_Vector v_ev = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
                HVX_Vector v_od = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
                HVX_VectorPair seq = Q6_W_vshuff_VVR(v_od, v_ev, -4);
                HVX_Vector w0 = Q6_V_lo_W(seq);
                HVX_Vector w1 = Q6_V_hi_W(seq);
                a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w0, hexrex_vloadu(xm + k)), a0));
                a0 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w1, hexrex_vloadu(xm + k + 32u)), a0));
            }
            float s0 = hvx_reduce_sum_sf(a0);
            for (uint32_t k = k_vec; k < K; ++k) {
                s0 += hexrex_fp16_to_f32(wrow[k]) * xm[k];
            }
            j->y_f32[(size_t)m * N + n] = s0;
        }
    }
}

int hexrex_v81_linear_f16_f32_hvx(const float *x_f32, const uint16_t *w_f16, float *y_f32, uint32_t M, uint32_t N,
                                  uint32_t K) {
    if (!x_f32 || !w_f16 || !y_f32 || M == 0u || N == 0u || K == 0u) return HEXREX_ERR_INVALID;
    dsp_linear_f16_job_t job = {x_f32, w_f16, y_f32, M, N, K};
    hexrex_dsp_pool_parallel_for(g_active_hvx_pool, N, 32u, dsp_linear_f16_worker, &job);
    return HEXREX_OK;
}

static inline void dsp_pack_f16_wgt_strip_parallel(uint8_t *wslot, const uint16_t *w_sub, uint32_t n_valid,
                                                   uint32_t kt_cnt, uint32_t k_stride) {
    if (kt_cnt >= 16u && g_active_hvx_pool && g_active_hvx_pool->active_workers > 0u) {
        dsp_pack_f16_wgt_job_t pjob = {wslot, w_sub, n_valid, k_stride};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, kt_cnt, 4u, dsp_pack_f16_wgt_worker, &pjob);
    } else {
        hexrex_pack_wgt_nk_fp16_to_vtcm(wslot, w_sub, n_valid, kt_cnt << 5, k_stride);
    }
}

/* K=2048 projections use HMX even for a single token on Fold8. */
int hexrex_v81_linear_f16_f32_hmx(const hexrex_vtcm_t *vtcm, const float *x_f32, const uint16_t *w_f16, float *y_f32,
                                  uint32_t M, uint32_t N, uint32_t K) {
    if (!x_f32 || !w_f16 || !y_f32 || M == 0u || N == 0u || K == 0u) return HEXREX_ERR_INVALID;
    if (vtcm && vtcm->base && g_hmx_enabled && M <= 64u && K == 2048u && (N & 31u) == 0u) {
        fold8_product(vtcm, x_f32, w_f16, y_f32, M, N, N, 64u, 0, 0);
        return HEXREX_OK;
    }

    if (!vtcm || !vtcm->base || !g_hmx_enabled || M < 4u || (K & 31u) != 0u) {
        return hexrex_v81_linear_f16_f32_hvx(x_f32, w_f16, y_f32, M, N, K);
    }

    uint8_t *vtcm_bias = hexrex_vtcm_bias_ptr(vtcm);
    uint8_t *vtcm_act = hexrex_vtcm_act_ptr(vtcm);
    uint8_t *vtcm_wgt[2] = {hexrex_vtcm_wgt_a(vtcm), hexrex_vtcm_wgt_b(vtcm)};
    uint8_t *vtcm_out = hexrex_vtcm_out_ptr(vtcm);
    hexrex_hmx_init_identity_bias(vtcm_bias);

    const uint32_t n_ktiles = K >> 5;
    const uint32_t max_k_tiles = VTCM_SIZE_WGT_SLOT / 2048u;
    const uint32_t chunk_kt = (n_ktiles < max_k_tiles) ? n_ktiles : max_k_tiles;

    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        const uint32_t m_valid = (M - m0 < 32u) ? (M - m0) : 32u;
        if (m_valid <= 2u) {
            (void)hexrex_v81_linear_f16_f32_hvx(x_f32 + (size_t)m0 * K, w_f16, y_f32 + (size_t)m0 * N, m_valid, N, K);
            continue;
        }
        for (uint32_t kt0 = 0u; kt0 < n_ktiles; kt0 += chunk_kt) {
            const uint32_t kt_cnt = (n_ktiles - kt0 < chunk_kt) ? (n_ktiles - kt0) : chunk_kt;
            const uint32_t k_sub = kt_cnt << 5;
            const int accum = (kt0 > 0u) ? 1 : 0;
            hexrex_pack_act_f32_to_vtcm(vtcm_act, x_f32 + (size_t)m0 * K + (kt0 << 5), m_valid, k_sub, K);

            uint32_t bank = 0u;
            for (uint32_t n0 = 0u; n0 < N; n0 += 32u) {
                const uint32_t n_valid = (N - n0 < 32u) ? (N - n0) : 32u;
                const uint16_t *w_sub = w_f16 + (size_t)n0 * K + (kt0 << 5);
                if (n0 + 32u < N) {
                    hexrex_l2fetch_tile(w_f16 + (size_t)(n0 + 32u) * K + (kt0 << 5), k_sub * sizeof(uint16_t));
                }
                uint8_t *wslot = vtcm_wgt[bank];
                dsp_pack_f16_wgt_strip_parallel(wslot, w_sub, n_valid, kt_cnt, K);
                hexrex_hmx_mpy_fp16_32x32(vtcm_act, wslot, vtcm_out, vtcm_bias, kt_cnt);
                hexrex_accum_out_vtcm_to_f32_nvalid(y_f32 + (size_t)m0 * N + n0, vtcm_out, m_valid, n_valid, N, accum);
                bank ^= 1u;
            }
        }
    }
    return HEXREX_OK;
}

/* ============================================================================
 * Phase 3 Kernel: Multi-HVX VTCM-Fused MoE Expert Forward (Qwen4-35B-A3B: H=2048, I=512)
 *   100% pure HVX-128B across 4..6 HVX threads (ZERO LPDDR intermediates, ZERO spills!):
 *     - Stage 1 (parallel over i_tiles): Gate GEMV + Up GEMV + Vector SwiGLU -> VTCM mid
 *     - Stage 2 (parallel over h_tiles): Down GEMV from VTCM mid -> VTCM y_accum
 * ============================================================================ */
typedef struct {
    const float *x_in_f32;
    const hx4_v81_tile_t *w_gate_hx4;
    const hx4_v81_tile_t *w_up_hx4;
    const hx4_v81_tile_t *w_down_hx4;
    float *mid_vtcm;
    float *y_accum_vtcm_f32;
    float router_weight;
    uint32_t h_tiles;
    uint32_t i_tiles;
} dsp_moe_job_t;

static void dsp_moe_stage1_worker(uint32_t it_start, uint32_t it_end, void *arg) {
    const dsp_moe_job_t *j = (const dsp_moe_job_t *)arg;
    const uint32_t h_tiles = j->h_tiles;
    for (uint32_t it = it_start; it < it_end; ++it) {
        const hx4_v81_tile_t *tg = j->w_gate_hx4 + (size_t)it * h_tiles;
        const hx4_v81_tile_t *tu = j->w_up_hx4 + (size_t)it * h_tiles;
        if (it + 1u < it_end) {
            hexrex_l2fetch_tile(tg + h_tiles, h_tiles * HX4_TILE_BYTES);
            hexrex_l2fetch_tile(tu + h_tiles, h_tiles * HX4_TILE_BYTES);
        }
        HVX_Vector v_g = Q6_V_vzero();
        for (uint32_t ht = 0u; ht < h_tiles; ++ht) {
            v_g = hexrex_hvx_gemv_hx4_tile_sf(v_g, j->x_in_f32 + (ht << 5), &tg[ht]);
        }
        HVX_Vector v_u = Q6_V_vzero();
        for (uint32_t ht = 0u; ht < h_tiles; ++ht) {
            v_u = hexrex_hvx_gemv_hx4_tile_sf(v_u, j->x_in_f32 + (ht << 5), &tu[ht]);
        }
        *(HVX_Vector *)(j->mid_vtcm + (it << 5)) = hexrex_hvx_swiglu_f32(v_g, v_u);
    }
}

static void dsp_moe_stage2_worker(uint32_t ht_start, uint32_t ht_end, void *arg) {
    const dsp_moe_job_t *j = (const dsp_moe_job_t *)arg;
    const uint32_t i_tiles = j->i_tiles;
    const HVX_Vector v_rw = hexrex_hvx_splat_f32(j->router_weight);
    for (uint32_t ht = ht_start; ht < ht_end; ++ht) {
        HVX_Vector vd_sf = Q6_V_vzero();
        const hx4_v81_tile_t *td = j->w_down_hx4 + (size_t)ht * i_tiles;
        if (ht + 1u < ht_end) {
            hexrex_l2fetch_tile(td + i_tiles, i_tiles * HX4_TILE_BYTES);
        }
        for (uint32_t it = 0u; it < i_tiles; ++it) {
            vd_sf = hexrex_hvx_gemv_hx4_tile_sf(vd_sf, j->mid_vtcm + (it << 5), &td[it]);
        }
        HVX_Vector v_prev = *(const HVX_Vector *)(j->y_accum_vtcm_f32 + (ht << 5));
        HVX_Vector v_delta = Q6_Vqf32_vmpy_VsfVsf(vd_sf, v_rw);
        HVX_Vector v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_delta, v_prev);
        *(HVX_Vector *)(j->y_accum_vtcm_f32 + (ht << 5)) = Q6_Vsf_equals_Vqf32(v_sum);
    }
}

int hexrex_v81_moe_vtcm_fused_expert(const hexrex_vtcm_t *vtcm, const float *x_in_f32, const hx4_v81_tile_t *w_gate_hx4,
                                     const hx4_v81_tile_t *w_up_hx4, const hx4_v81_tile_t *w_down_hx4,
                                     float router_weight, float *y_accum_vtcm_f32, uint32_t H, uint32_t I) {
    if ((H & 31u) != 0u || (I & 31u) != 0u || I > 2048u) return HEXREX_ERR_INVALID;
    float *mid_vtcm = (float *)hexrex_vtcm_moe_ptr(vtcm);
    const uint32_t h_tiles = H >> 5;
    const uint32_t i_tiles = I >> 5;

    dsp_moe_job_t job = {x_in_f32,         w_gate_hx4,    w_up_hx4, w_down_hx4, mid_vtcm,
                         y_accum_vtcm_f32, router_weight, h_tiles,  i_tiles};
    hexrex_dsp_pool_parallel_for(g_active_hvx_pool, i_tiles, 2u, dsp_moe_stage1_worker, &job);
    hexrex_dsp_pool_parallel_for(g_active_hvx_pool, h_tiles, 2u, dsp_moe_stage2_worker, &job);
    return HEXREX_OK;
}

/* ============================================================================
 * Phase 3 Kernel: TRUE WY-Representation HMX Chunk-32 Gated DeltaNet (C=32, D=128)
 *
 * Exact algebraic reformulation of the sequential DeltaNet recurrence:
 *   S_t = g_t * S_{t-1} + k_t * (beta_t * (v_t - g_t * S_{t-1}^T * k_t))^T
 *   o_t = S_t^T * q_t
 *
 * Executed with 6 REAL Hexagon v81 HMX 32x32 systolic GEMMs + 1 tiny VTCM solve:
 *   1. HMX #1: K * K^T [32,128]x[128,32] -> [32,32] (HVX vshuff packed K^T)
 *   2. HMX #2: Q * K^T [32,128]x[128,32] -> [32,32] (reuses packed K^T)
 *   3. HMX #3 & #4: P = K*S_0 and R_0 = Q*S_0 [32,128]x[128,128] (skipped if S_0==0)
 *   4. VTCM HVX FP32 solve: (I + L) U = B, L_{t,i} = beta_t * Gamma_{t,i} * (K K^T)_{t,i}
 *   5. HMX #5: O = diag(Gamma_{.,-1})*R_0 + (Gamma .* tril(Q K^T)) * U  ([32,32]x[32,128])
 *   6. HMX #6: S_32 = Gamma_{31,-1}*S_0 + K_dec^T * U                   ([128,32]x[32,128])
 *
 * Cuts 33 full sweeps of 64 KB state S down to 2 sweeps, keeping ALL heavy O(C*D^2)
 * compute on the HMX systolic array with dynamic FP16 block scaling (zero overflow!).
 * ============================================================================ */
static inline void hvx_convert_fp16_128_to_f32(const uint16_t *restrict src, float *restrict dst) {
    const HVX_Vector v_one_hf = Q6_V_vsplat_R(0x3C003C00);
    for (uint32_t c = 0u; c < 2u; ++c) {
        HVX_Vector vh = hexrex_vloadu(src + c * 64u);
        HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(vh, v_one_hf);
        HVX_Vector v_ev = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
        HVX_Vector v_od = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
        HVX_VectorPair seq = Q6_W_vshuff_VVR(v_od, v_ev, -4);
        *(HVX_Vector *)(dst + c * 64u + 0u) = Q6_V_lo_W(seq);
        *(HVX_Vector *)(dst + c * 64u + 32u) = Q6_V_hi_W(seq);
    }
}

static inline void hvx_f32_scaled_to_fp16_128(uint16_t *restrict dst, const float *restrict src, float scale) {
    const HVX_Vector v_sc = hexrex_hvx_splat_f32(scale);
    for (uint32_t c = 0u; c < 2u; ++c) {
        HVX_Vector v0 = hexrex_vloadu(src + c * 64u + 0u);
        HVX_Vector v1 = hexrex_vloadu(src + c * 64u + 32u);
        HVX_VectorPair de = Q6_W_vdeal_VVR(v1, v0, -4);
        HVX_Vector q_ev = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(de), v_sc);
        HVX_Vector q_od = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(de), v_sc);
        hexrex_vstoreu(dst + c * 64u, Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q_od, q_ev)));
    }
}

static inline float hvx_max_abs_f32(const float *restrict p, uint32_t n) {
    const HVX_Vector v_mask = Q6_V_vsplat_R(0x7FFFFFFF);
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t i = 0u; i < n; i += 32u) {
        HVX_Vector va = Q6_V_vand_VV(hexrex_vloadu(p + i), v_mask);
        vmax = Q6_Vw_vmax_VwVw(vmax, va);
    }
    vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 64));
    vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 32));
    vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 16));
    vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 8));
    vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 4));
    float out[32] __attribute__((aligned(128)));
    *(HVX_Vector *)out = vmax;
    return out[0];
}

static int gdn_wy_hmx_chunk32_f32(const hexrex_vtcm_t *vtcm, const float *q_all, const float *k_all, const float *v_all,
                                  const float *decay_g, const float *beta, float *state_f32, float *out_f32) {
    uint8_t *vtcm_bias = hexrex_vtcm_bias_ptr(vtcm);
    uint8_t *vtcm_act_k = hexrex_vtcm_act_ptr(vtcm);           /* 8 KB: K_sc [32,128] */
    uint8_t *vtcm_act_q = vtcm_act_k + 8192u;                  /* 8 KB: Q_sc [32,128] */
    uint8_t *vtcm_act_m = vtcm_act_k + 16384u;                 /* 2 KB: M[32,32] or K_dec^T[32,32] */
    uint8_t *vtcm_wgt_k = hexrex_vtcm_wgt_a(vtcm);             /* 8 KB: K_sc^T [128,32] */
    uint8_t *vtcm_wgt_s = vtcm_wgt_k + 8192u;                  /* 8 KB: S_0 tile [128,32] */
    uint8_t *vtcm_wgt_u = hexrex_vtcm_wgt_b(vtcm);             /* 8 KB: U_sc [32,128] (4 croutons) */
    uint8_t *vtcm_out = hexrex_vtcm_out_ptr(vtcm);             /* 2 KB: HMX 32x32 output */
    uint8_t *scratch = hexrex_vtcm_moe_ptr(vtcm);              /* 2 MiB VTCM scratch */

    float *kkt = (float *)(scratch + 0u);                      /* 4 KB: [32,32] */
    float *qkt = (float *)(scratch + 4096u);                   /* 4 KB: [32,32] */
    float *m_mat = (float *)(scratch + 8192u);                 /* 4 KB: [32,32] */
    uint16_t *k_fp16 = (uint16_t *)(scratch + 12288u);         /* 8 KB: [32,128] */
    float *p_buf = (float *)(scratch + 20480u);                /* 16 KB: K * S_0 [32,128] */
    float *r0_buf = (float *)(scratch + 36864u);               /* 16 KB: Q * S_0 [32,128] */
    float *u_buf = (float *)(scratch + 53248u);                /* 16 KB: U [32,128] */
    uint16_t *ks_fp16 = (uint16_t *)(scratch + 69632u);        /* 8 KB: K_dec [32,128] */

    hexrex_hmx_init_identity_bias(vtcm_bias);

    /* Exact cumulative decay factors Gamma[t][i] = prod_{j=i+1..t} g_j (zero exp/log, zero overflow!) */
    float gamma_init[32];
    float gamma_mat[32][32];
    gamma_init[0] = decay_g[0];
    gamma_mat[0][0] = 1.0f;
    for (uint32_t t = 1u; t < 32u; ++t) {
        const float gt = decay_g[t];
        gamma_init[t] = gamma_init[t - 1u] * gt;
        for (uint32_t i = 0u; i < t; ++i) gamma_mat[t][i] = gamma_mat[t - 1u][i] * gt;
        gamma_mat[t][t] = 1.0f;
    }

    /* Dynamic block scales keeping all HMX FP16 operands in [-8, +8] (128*8*8 = 8192 << 65504) */
    const float k_max = hvx_max_abs_f32(k_all, 32u * 128u);
    const float q_max = hvx_max_abs_f32(q_all, 32u * 128u);
    const float k_scale = (k_max > 1e-20f) ? (k_max * 0.125f) : 1.0f;
    const float q_scale = (q_max > 1e-20f) ? (q_max * 0.125f) : 1.0f;
    const float inv_k = 1.0f / k_scale;
    const float inv_q = 1.0f / q_scale;

    /* 1. Pack K_sc & Q_sc into VTCM HMX act croutons + K_sc^T via HVX butterfly -> HMX #1 (K*K^T) & #2 (Q*K^T) */
    hexrex_pack_act_f32_scaled_to_vtcm(vtcm_act_k, k_all, 32u, 128u, 128u, inv_k);
    hexrex_pack_act_f32_scaled_to_vtcm(vtcm_act_q, q_all, 32u, 128u, 128u, inv_q);
    for (uint32_t t = 0u; t < 32u; ++t) {
        hvx_f32_scaled_to_fp16_128(k_fp16 + t * 128u, k_all + t * 128u, inv_k);
    }
    hexrex_pack_wgt_nk_fp16_to_vtcm(vtcm_wgt_k, k_fp16, 32u, 128u, 128u);

    hexrex_hmx_mpy_fp16_32x32(vtcm_act_k, vtcm_wgt_k, vtcm_out, vtcm_bias, 4u);
    hexrex_accum_out_vtcm_scaled_to_f32(kkt, vtcm_out, 32u, 32u, k_scale * k_scale, 0.0f);

    hexrex_hmx_mpy_fp16_32x32(vtcm_act_q, vtcm_wgt_k, vtcm_out, vtcm_bias, 4u);
    hexrex_accum_out_vtcm_scaled_to_f32(qkt, vtcm_out, 32u, 32u, q_scale * k_scale, 0.0f);

    /* 2. HMX #3 & #4: P = K * S_0 and R_0 = Q * S_0 [32,128]x[128,128] (reusing vtcm_act_k / vtcm_act_q!) */
    const float s_max = hvx_max_abs_f32(state_f32, 128u * 128u);
    const int has_s0 = (s_max > 1e-20f);
    if (has_s0) {
        const float s_scale = s_max * 0.125f;
        const float inv_s = 1.0f / s_scale;
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t dv0 = nt << 5;
            hexrex_pack_wgt_kn_f32_scaled_to_vtcm(vtcm_wgt_s, state_f32 + dv0, 128u, 128u, inv_s);
            hexrex_hmx_mpy_fp16_32x32(vtcm_act_k, vtcm_wgt_s, vtcm_out, vtcm_bias, 4u);
            hexrex_accum_out_vtcm_scaled_to_f32(p_buf + dv0, vtcm_out, 32u, 128u, k_scale * s_scale, 0.0f);
            hexrex_hmx_mpy_fp16_32x32(vtcm_act_q, vtcm_wgt_s, vtcm_out, vtcm_bias, 4u);
            hexrex_accum_out_vtcm_scaled_to_f32(r0_buf + dv0, vtcm_out, 32u, 128u, q_scale * s_scale, 0.0f);
        }
    }

    /* 3. VTCM HVX FP32 unit lower-triangular solve: (I + L) U = B */
    for (uint32_t t = 0u; t < 32u; ++t) {
        const float bt = beta[t];
        const HVX_Vector v_bt = hexrex_hvx_splat_f32(bt);
        const HVX_Vector *vr = (const HVX_Vector *)(v_all + t * 128u);
        HVX_Vector u0, u1, u2, u3;
        if (has_s0) {
            const HVX_Vector v_ng = hexrex_hvx_splat_f32(-gamma_init[t]);
            const HVX_Vector *pr = (const HVX_Vector *)(p_buf + t * 128u);
            u0 = Q6_Vqf32_vmpy_VsfVsf(
                v_bt, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(pr[0], v_ng), vr[0])));
            u1 = Q6_Vqf32_vmpy_VsfVsf(
                v_bt, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(pr[1], v_ng), vr[1])));
            u2 = Q6_Vqf32_vmpy_VsfVsf(
                v_bt, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(pr[2], v_ng), vr[2])));
            u3 = Q6_Vqf32_vmpy_VsfVsf(
                v_bt, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(pr[3], v_ng), vr[3])));
        } else {
            u0 = Q6_Vqf32_vmpy_VsfVsf(v_bt, vr[0]);
            u1 = Q6_Vqf32_vmpy_VsfVsf(v_bt, vr[1]);
            u2 = Q6_Vqf32_vmpy_VsfVsf(v_bt, vr[2]);
            u3 = Q6_Vqf32_vmpy_VsfVsf(v_bt, vr[3]);
        }
        const float *kkt_row = kkt + t * 32u;
        for (uint32_t i = 0u; i < t; ++i) {
            const float neg_l = -bt * gamma_mat[t][i] * kkt_row[i];
            const HVX_Vector v_nl = hexrex_hvx_splat_f32(neg_l);
            const HVX_Vector *ui = (const HVX_Vector *)(u_buf + i * 128u);
            u0 = Q6_Vqf32_vadd_Vqf32Vqf32(u0, Q6_Vqf32_vmpy_VsfVsf(v_nl, ui[0]));
            u1 = Q6_Vqf32_vadd_Vqf32Vqf32(u1, Q6_Vqf32_vmpy_VsfVsf(v_nl, ui[1]));
            u2 = Q6_Vqf32_vadd_Vqf32Vqf32(u2, Q6_Vqf32_vmpy_VsfVsf(v_nl, ui[2]));
            u3 = Q6_Vqf32_vadd_Vqf32Vqf32(u3, Q6_Vqf32_vmpy_VsfVsf(v_nl, ui[3]));
        }
        HVX_Vector *ut = (HVX_Vector *)(u_buf + t * 128u);
        ut[0] = Q6_Vsf_equals_Vqf32(u0);
        ut[1] = Q6_Vsf_equals_Vqf32(u1);
        ut[2] = Q6_Vsf_equals_Vqf32(u2);
        ut[3] = Q6_Vsf_equals_Vqf32(u3);
    }

    /* 4. HMX #5: O = diag(gamma_init) * R_0 + M * U ([32,32] x [32,128])
     *    Caches all 4 packed U weight croutons in vtcm_wgt_u for Step 5! */
    for (uint32_t t = 0u; t < 32u; ++t) {
        float *mr = m_mat + t * 32u;
        const float *qr = qkt + t * 32u;
        for (uint32_t i = 0u; i <= t; ++i) mr[i] = gamma_mat[t][i] * qr[i];
        for (uint32_t i = t + 1u; i < 32u; ++i) mr[i] = 0.0f;
    }
    const float m_max = hvx_max_abs_f32(m_mat, 32u * 32u);
    const float u_max = hvx_max_abs_f32(u_buf, 32u * 128u);
    const float m_scale = (m_max > 1e-20f) ? (m_max * 0.125f) : 1.0f;
    const float u_scale = (u_max > 1e-20f) ? (u_max * 0.125f) : 1.0f;
    const float inv_m = 1.0f / m_scale;
    const float inv_u = 1.0f / u_scale;

    hexrex_pack_act_f32_scaled_to_vtcm(vtcm_act_m, m_mat, 32u, 32u, 32u, inv_m);
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t dv0 = nt << 5;
        uint8_t *wu = vtcm_wgt_u + nt * 2048u;
        hexrex_pack_wgt_kn_f32_scaled_to_vtcm(wu, u_buf + dv0, 32u, 128u, inv_u);
        hexrex_hmx_mpy_fp16_32x32(vtcm_act_m, wu, vtcm_out, vtcm_bias, 1u);
        hexrex_accum_out_vtcm_scaled_to_f32(out_f32 + dv0, vtcm_out, 32u, 128u, m_scale * u_scale, 0.0f);
    }
    if (has_s0) {
        for (uint32_t t = 0u; t < 32u; ++t) {
            const HVX_Vector v_gi = hexrex_hvx_splat_f32(gamma_init[t]);
            const HVX_Vector *r0r = (const HVX_Vector *)(r0_buf + t * 128u);
            float *orow = out_f32 + t * 128u;
            for (uint32_t v = 0u; v < 4u; ++v) {
                HVX_Vector cur = hexrex_vloadu(orow + (v << 5));
                HVX_Vector sum = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r0r[v], v_gi), cur);
                hexrex_vstoreu(orow + (v << 5), Q6_Vsf_equals_Vqf32(sum));
            }
        }
    }

    /* 5. HMX #6: state_f32 = gamma_init[31] * state_f32 + K_dec^T * U ([128,32] x [32,128])
     *    16 HMX 32x32 tiles reusing the 4 cached U weight croutons in vtcm_wgt_u! */
    for (uint32_t i = 0u; i < 32u; ++i) {
        hvx_f32_scaled_to_fp16_128(ks_fp16 + i * 128u, k_all + i * 128u, gamma_mat[31][i] * inv_k);
    }
    const float g_end = has_s0 ? gamma_init[31] : 0.0f;
    const float ds_scale = k_scale * u_scale;
    for (uint32_t mt = 0u; mt < 4u; ++mt) {
        const uint32_t dk0 = mt << 5;
        /* HVX butterfly transpose of K_dec[0..31, dk0..dk0+31] = exact activation crouton for K_dec^T! */
        hexrex_pack_wgt_nk_fp16_to_vtcm(vtcm_act_m, ks_fp16 + dk0, 32u, 32u, 128u);
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t dv0 = nt << 5;
            hexrex_hmx_mpy_fp16_32x32(vtcm_act_m, vtcm_wgt_u + nt * 2048u, vtcm_out, vtcm_bias, 1u);
            hexrex_accum_out_vtcm_scaled_to_f32(state_f32 + (size_t)dk0 * 128u + dv0, vtcm_out, 32u, 128u, ds_scale,
                                                g_end);
        }
    }
    return HEXREX_OK;
}

int hexrex_v81_gdn_hmx_chunk32(const hexrex_vtcm_t *vtcm, const uint16_t *q_fp16, const uint16_t *k_fp16,
                               const uint16_t *v_fp16, const float *decay_g, const float *beta, float *state_f32,
                               float *out_f32) {
    if (!vtcm || !vtcm->base || !q_fp16 || !k_fp16 || !v_fp16 || !decay_g || !beta || !state_f32 || !out_f32) {
        return HEXREX_ERR_INVALID;
    }
    uint8_t *scratch = hexrex_vtcm_moe_ptr(vtcm);
    float *q_all = (float *)(scratch + 77824u);  /* 16 KB (disjoint from [0..77824)) */
    float *k_all = (float *)(scratch + 94208u);  /* 16 KB */
    float *v_all = (float *)(scratch + 110592u); /* 16 KB */
    for (uint32_t t = 0u; t < 32u; ++t) {
        hvx_convert_fp16_128_to_f32(q_fp16 + t * 128u, q_all + t * 128u);
        hvx_convert_fp16_128_to_f32(k_fp16 + t * 128u, k_all + t * 128u);
        hvx_convert_fp16_128_to_f32(v_fp16 + t * 128u, v_all + t * 128u);
    }
    return gdn_wy_hmx_chunk32_f32(vtcm, q_all, k_all, v_all, decay_g, beta, state_f32, out_f32);
}

/* ============================================================================
 * Multi-HVX-128B FP32-Weight Linear Kernel: Y[M, N] = X_f32[M, K] * W_f32[N, K]^T
 * Used for LFM3 attention gate_proj ([16, 2048] FP32) and Qwen4 FP32 dense layers.
 * ============================================================================ */
typedef struct {
    const float *x_f32;
    const float *w_f32;
    float *y_f32;
    uint32_t M;
    uint32_t N;
    uint32_t K;
} dsp_linear_f32_job_t;

static void dsp_linear_f32_worker(uint32_t n_start, uint32_t n_end, void *arg) {
    const dsp_linear_f32_job_t *j = (const dsp_linear_f32_job_t *)arg;
    const uint32_t M = j->M;
    const uint32_t N = j->N;
    const uint32_t K = j->K;
    const uint32_t k_vec = K & ~31u;

    for (uint32_t n = n_start; n < n_end; ++n) {
        const float *wrow = j->w_f32 + (size_t)n * K;
        if (n + 1u < n_end) {
            hexrex_l2fetch_tile(wrow + K, K * sizeof(float));
        }
        uint32_t m = 0u;
        for (; m + 4u <= M; m += 4u) {
            const float *x0 = j->x_f32 + (size_t)(m + 0u) * K;
            const float *x1 = j->x_f32 + (size_t)(m + 1u) * K;
            const float *x2 = j->x_f32 + (size_t)(m + 2u) * K;
            const float *x3 = j->x_f32 + (size_t)(m + 3u) * K;
            HVX_Vector a0 = Q6_V_vzero();
            HVX_Vector a1 = Q6_V_vzero();
            HVX_Vector a2 = Q6_V_vzero();
            HVX_Vector a3 = Q6_V_vzero();
            for (uint32_t k = 0u; k < k_vec; k += 32u) {
                HVX_Vector vw = hexrex_vloadu(wrow + k);
                a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vw, hexrex_vloadu(x0 + k)), a0));
                a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vw, hexrex_vloadu(x1 + k)), a1));
                a2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vw, hexrex_vloadu(x2 + k)), a2));
                a3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vw, hexrex_vloadu(x3 + k)), a3));
            }
            float s0 = hvx_reduce_sum_sf(a0);
            float s1 = hvx_reduce_sum_sf(a1);
            float s2 = hvx_reduce_sum_sf(a2);
            float s3 = hvx_reduce_sum_sf(a3);
            for (uint32_t k = k_vec; k < K; ++k) {
                float wf = wrow[k];
                s0 += wf * x0[k];
                s1 += wf * x1[k];
                s2 += wf * x2[k];
                s3 += wf * x3[k];
            }
            j->y_f32[(size_t)(m + 0u) * N + n] = s0;
            j->y_f32[(size_t)(m + 1u) * N + n] = s1;
            j->y_f32[(size_t)(m + 2u) * N + n] = s2;
            j->y_f32[(size_t)(m + 3u) * N + n] = s3;
        }
        for (; m < M; ++m) {
            const float *xm = j->x_f32 + (size_t)m * K;
            j->y_f32[(size_t)m * N + n] = hexrex_hvx_dot_f32_f32(xm, wrow, K);
        }
    }
}

int hexrex_v81_linear_f32_f32_hvx(const float *x_f32, const float *w_f32, float *y_f32, uint32_t M, uint32_t N,
                                  uint32_t K) {
    if (!x_f32 || !w_f32 || !y_f32 || M == 0u || N == 0u || K == 0u) return HEXREX_ERR_INVALID;
    dsp_linear_f32_job_t job = {x_f32, w_f32, y_f32, M, N, K};
    /* Split the 16 attention gates across workers during verification. */
    const uint32_t grain = N == 16u && K == 2048u && M >= 4u ? 2u : 16u;
    hexrex_dsp_pool_parallel_for(g_active_hvx_pool, N, grain, dsp_linear_f32_worker, &job);
    return HEXREX_OK;
}

/* Multi-HVX VTCM-Fused MoE Expert for FP32 weights (Qwen4 Gate 3A parity) */
int hexrex_v81_moe_vtcm_fused_expert_f32(const hexrex_vtcm_t *vtcm, const float *x_in_f32, const float *w_gate_f32,
                                         const float *w_up_f32, const float *w_down_f32, float router_weight,
                                         float *y_accum_f32, uint32_t H, uint32_t I) {
    if (!vtcm || !vtcm->base || !x_in_f32 || !w_gate_f32 || !w_up_f32 || !w_down_f32 || !y_accum_f32 || H == 0u ||
        I == 0u || I > 4096u || H > 8192u) {
        return HEXREX_ERR_INVALID;
    }
    float *h1_vtcm = (float *)hexrex_vtcm_moe_ptr(vtcm);
    float *h3_vtcm = h1_vtcm + 4096u;
    float *y_vtcm = h3_vtcm + 4096u;
    hexrex_v81_linear_f32_f32_hvx(x_in_f32, w_gate_f32, h1_vtcm, 1u, I, H);
    hexrex_v81_linear_f32_f32_hvx(x_in_f32, w_up_f32, h3_vtcm, 1u, I, H);
    uint32_t i_vec = I & ~31u;
    if (i_vec > 0u) hexrex_hvx_swiglu_array_f32(h1_vtcm, h1_vtcm, h3_vtcm, i_vec);
    for (uint32_t i = i_vec; i < I; ++i) {
        h1_vtcm[i] = (h1_vtcm[i] / (1.0f + hexrex_dsp_expf(-h1_vtcm[i]))) * h3_vtcm[i];
    }
    hexrex_v81_linear_f32_f32_hvx(h1_vtcm, w_down_f32, y_vtcm, 1u, H, I);
    hexrex_hvx_scaled_add_f32(y_accum_f32, y_vtcm, router_weight, H);
    return HEXREX_OK;
}

/* ============================================================================
 * Multi-HVX-128B Fused GQA Attention (Full / Sliding W=256 / Bidirectional / Tree):
 *   Stage 1: Per-row Q/K RMSNorm + Cody-Waite NeoX/Interleaved RoPE + FP16/FP32 KV write
 *   Stage 2: 6x HVX parallel Online FlashAttention (O(1) stack, zero malloc, any seq_len!)
 *            + optional per-head sigmoid output gate (LFM3)
 * ============================================================================ */
static inline void dsp_apply_rope_precomp(float *restrict v, const float *restrict rc, const float *restrict rs,
                                          uint32_t head_dim, int interleaved, uint32_t active) {
    const uint32_t half = head_dim >> 1;
    if (interleaved && head_dim == 128u && active == 64u) {
#pragma unroll
        for (uint32_t i = 0; i < 64u; i += 32u) {
            HVX_Vector c = hexrex_vloadu(rc + i), s = hexrex_vloadu(rs + i);
            HVX_VectorPair p = Q6_W_vdeal_VVR(hexrex_vloadu(v + 2u * i + 32u), hexrex_vloadu(v + 2u * i), -4);
            HVX_Vector a = Q6_V_lo_W(p), b = Q6_V_hi_W(p);
            HVX_Vector x = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a, c), Q6_Vsf_vmpy_VsfVsf(b, s));
            HVX_Vector y = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(b, c), Q6_Vsf_vmpy_VsfVsf(a, s));
            p = Q6_W_vshuff_VVR(y, x, -4);
            hexrex_vstoreu(v + 2u * i, Q6_V_lo_W(p));
            hexrex_vstoreu(v + 2u * i + 32u, Q6_V_hi_W(p));
        }
    } else if (interleaved) {
        for (uint32_t i = 0u; i < active; ++i) {
            float x0 = v[2u * i + 0u];
            float x1 = v[2u * i + 1u];
            v[2u * i + 0u] = x0 * rc[i] - x1 * rs[i];
            v[2u * i + 1u] = x1 * rc[i] + x0 * rs[i];
        }
    } else {
        for (uint32_t i = 0u; i < active; ++i) {
            float x0 = v[i];
            float x1 = v[i + half];
            v[i] = x0 * rc[i] - x1 * rs[i];
            v[i + half] = x1 * rc[i] + x0 * rs[i];
        }
    }
}

/* A complete block of keys visits every query before the next block.
 * Keep the unnormalized output, running max and denominator in VTCM. */
/* No projection runs during attention. Use the scratch span between bias
 * and persistent state for longer blocks, including a full 34-row tree. */
enum { FOLD8_GQA_BLOCK = 1792, FOLD8_PREFILL_BLOCK = 1280, FOLD8_PREFILL_ROWS = 256 };
typedef struct __attribute__((aligned(128))) {
    float acc[128];
    float peak, sum;
} fold8_carry_t;
_Static_assert(34u * 16u * sizeof(fold8_carry_t) + FOLD8_GQA_BLOCK * 4096u <= VTCM_OFF_STATE - VTCM_OFF_WGT_A,
               "tree attention scratch");
_Static_assert(FOLD8_PREFILL_ROWS * 16u * sizeof(fold8_carry_t) + FOLD8_PREFILL_BLOCK * 4096u <=
                   VTCM_OFF_STATE - VTCM_OFF_WGT_A,
               "causal attention scratch");
typedef struct {
    const hexrex_gqa_desc_t *desc;
    const uint8_t *a_base;
    float *q_all;
    float *out_all;
    const float *gate_all;
    const hexrex_tree_meta_t *tmeta;
    uint32_t M;
    uint32_t cur_pos;
    uint32_t pos0;
    uint32_t flags;
    float *expanded; /* [K/V][4 heads][expanded_len][128] in VTCM */
    uint32_t expanded_len, expanded_base;
    fold8_carry_t *carry;
} dsp_gqa_job_t;

/* Expand committed KV once, retaining the conversion used for each dot
 * and each value. A KV head then serves every row and four query heads. */
static void fold8_unpack_kv(uint32_t begin, uint32_t end, void *arg) {
    const dsp_gqa_job_t *j = arg;
    const hexrex_gqa_desc_t *desc = j->desc;
    const uint16_t *k = (const uint16_t *)(j->a_base + desc->k_cache_off);
    const uint16_t *v = (const uint16_t *)(j->a_base + desc->v_cache_off);
    uint32_t len = j->expanded_len;
    for (uint32_t p = begin; p < end; ++p) {
        for (uint32_t h = 0; h < 4u; ++h) {
            const uint32_t from = ((j->expanded_base + p) * 4u + h) * 128u;
            const uint32_t to = (h * len + p) * 128u;
#pragma unroll
            for (uint32_t which = 0; which < 2u; ++which) {
                const uint16_t *src = which ? v : k;
                float *dst = j->expanded + to + which * (4u * 128u) * len;
#pragma unroll
                for (uint32_t part = 0; part < 2u; ++part) {
                    HVX_Vector f = hexrex_vloadu(src + from + 64 * part);
                    HVX_VectorPair z = Q6_Wqf32_vmpy_VhfVhf(f, Q6_V_vsplat_R(0x3c003c00));
                    HVX_VectorPair seq =
                        Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(z)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(z)), -4);
                    *(HVX_Vector *)(dst + 64 * part) = Q6_V_lo_W(seq);
                    *(HVX_Vector *)(dst + 64 * part + 32) = Q6_V_hi_W(seq);
                }
            }
        }
    }
}

/* Same Cody-Waite reduction as hexrex_dsp_expf, specialized for
 * x = logit - max_logit <= 0. Attention uses the full range, top-k LSE uses its -20 cutoff. */
static inline HVX_Vector hvx_exp_reduce(HVX_Vector x, float cutoff, HVX_Vector *fk, HVX_Vector *factor) {
    HVX_VectorPred keep = Q6_Q_vcmp_gt_VsfVsf(x, hexrex_hvx_splat_f32(cutoff));
    x = Q6_V_vmux_QVV(keep, x, Q6_V_vzero());
    HVX_Vector k = Q6_Vw_equals_Vsf(
        Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, hexrex_hvx_splat_f32(1.44269504f)), hexrex_hvx_splat_f32(0.5f)));
    HVX_Vector f = Q6_Vsf_equals_Vw(k);
    HVX_Vector r = Q6_Vsf_vsub_VsfVsf(x, Q6_Vsf_vmpy_VsfVsf(f, hexrex_hvx_splat_f32(0.693359375f)));
    HVX_Vector scale = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k, Q6_V_vsplat_R(127)), 23);
    *fk = f;
    *factor = Q6_V_vmux_QVV(keep, scale, Q6_V_vzero());
    return r;
}

static inline HVX_Vector hvx_exp_neg(HVX_Vector x, float cutoff) {
    HVX_Vector f, scale;
    HVX_Vector r = hvx_exp_reduce(x, cutoff, &f, &scale);
    r = Q6_Vsf_vadd_VsfVsf(r, Q6_Vsf_vmpy_VsfVsf(f, hexrex_hvx_splat_f32(2.12194440e-4f)));
    HVX_Vector p = hexrex_hvx_splat_f32(0.0083333338f);
    p = Q6_Vsf_vadd_VsfVsf(hexrex_hvx_splat_f32(0.041666668f), Q6_Vsf_vmpy_VsfVsf(p, r));
    p = Q6_Vsf_vadd_VsfVsf(hexrex_hvx_splat_f32(0.16666667f), Q6_Vsf_vmpy_VsfVsf(p, r));
    p = Q6_Vsf_vadd_VsfVsf(hexrex_hvx_splat_f32(0.5f), Q6_Vsf_vmpy_VsfVsf(p, r));
    p = Q6_Vsf_vadd_VsfVsf(hexrex_hvx_splat_f32(1.0f), Q6_Vsf_vmpy_VsfVsf(p, r));
    p = Q6_Vsf_vadd_VsfVsf(hexrex_hvx_splat_f32(1.0f), Q6_Vsf_vmpy_VsfVsf(p, r));
    return Q6_Vsf_vmpy_VsfVsf(p, scale);
}

/* The online maximum guarantees x <= 0. Process independent entries
 * together while retaining scalar FMA rounding on the target. */
static __attribute__((noinline)) void target_weights(float *x, uint32_t n) {
#pragma unroll 4
    for (uint32_t i = 0; i < n; ++i) {
        float raw = x[i];
        float v = raw > -87.0f ? raw : 0.0f;
        float z = v * 1.4426950408889634f;
        float e = hexrex_dsp_exp_reduced(v, (int32_t)(z - 0.5f));
        x[i] = raw > -87.0f ? e : 0.0f;
    }
}

/* Work in one aligned score block. k * 0.693359375 is exact for k in
 * [-126, 0], so the high part can be reduced in HVX. Keep the low
 * correction and polynomial in scalar FMAs for target rounding. Tail
 * lanes are initialized by fold8_online_max and never enter the sum. */
static __attribute__((noinline)) void expanded_weights(float *x, uint32_t n) {
    HVX_Vector f, scale;
    HVX_Vector r0 = hvx_exp_reduce(*(HVX_Vector *)x, -87.0f, &f, &scale);
    float hi[32] __attribute__((aligned(128)));
    float fk[32] __attribute__((aligned(128)));
    *(HVX_Vector *)hi = r0;
    *(HVX_Vector *)fk = f;
#pragma unroll 4
    for (uint32_t i = 0; i < ((n + 3u) & ~3u); ++i) {
        float r = hi[i] + fk[i] * 2.12194440e-4f;
        x[i] = hexrex_dsp_exp_poly(r);
    }
    *(HVX_Vector *)x = Q6_Vsf_vmpy_VsfVsf(*(HVX_Vector *)x, scale);
}

/* Reduce eight independent dot products in the same 64/32/16/8/4-byte
 * order as hexrex_hvx_reduce_sum_sf_inline. Each deal halves the number
 * of live vectors without changing the addition order within a row. */
static inline HVX_Vector fold8_pair_reduce(HVX_Vector a, HVX_Vector b, int step) {
    HVX_VectorPair v = Q6_W_vdeal_VVR(b, a, step);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(v), Q6_V_hi_W(v)));
}

static inline __attribute__((always_inline)) HVX_Vector fold8_dot_group(const float *q, const void *keys,
                                                                        uint32_t stride, bool fp32) {
    HVX_Vector dot[8] = {0};
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        HVX_Vector q0 = hexrex_vloadu(q + 64 * t), q1 = hexrex_vloadu(q + 64 * t + 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            HVX_Vector k0, k1;
            if (fp32) {
                const HVX_Vector *data = (const HVX_Vector *)((const float *)keys + stride * i + 64 * t);
                k0 = data[0];
                k1 = data[1];
            } else {
                HVX_Vector f = hexrex_vloadu((const uint16_t *)keys + stride * i + 64 * t);
                HVX_VectorPair v = Q6_Wqf32_vmpy_VhfVhf(f, Q6_V_vsplat_R(0x3c003c00));
                HVX_VectorPair seq =
                    Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(v)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(v)), -4);
                k0 = Q6_V_lo_W(seq);
                k1 = Q6_V_hi_W(seq);
            }
            HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(k0, q0);
            HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(k1, q1);
            dot[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0, dot[i]));
            dot[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1, dot[i]));
        }
    }
    HVX_Vector a = fold8_pair_reduce(dot[0], dot[1], -64);
    HVX_Vector b = fold8_pair_reduce(dot[2], dot[3], -64);
    HVX_Vector c = fold8_pair_reduce(dot[4], dot[5], -64);
    HVX_Vector d = fold8_pair_reduce(dot[6], dot[7], -64);
    return fold8_pair_reduce(fold8_pair_reduce(a, b, -32), fold8_pair_reduce(c, d, -32), -16);
}

static inline __attribute__((always_inline)) void fold8_dots_f16(float *out, const float *q, const uint16_t *keys,
                                                                 uint32_t stride, float scale) {
    HVX_Vector sum = fold8_dot_group(q, keys, stride, false);
    sum = hexrex_hvx_vadd_sf_ror(sum, 8);
    sum = hexrex_hvx_vadd_sf_ror(sum, 4);
    float tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = tmp[4 * i] * scale;
}

/* Keep all 32 dot products in HVX until the final scale. The expanded
 * head always contains at least 16 rows. For a short last group, read
 * the last eight valid keys and rotate the 16-byte partial sums so the
 * requested row is first. Only the first n lanes enter attention. */
static inline __attribute__((always_inline)) HVX_Vector fold8_prefix_dots(const float *qh, const float *keys,
                                                                          uint32_t len, uint32_t p, uint32_t n,
                                                                          float attn_scale) {
    HVX_Vector partial[4] = {0};
#pragma nounroll
    for (uint32_t i = 0; i < n; i += 8u) {
        uint32_t start = p + i;
        uint32_t at = start > len - 8u ? len - 8u : start;
        const float *base = keys + 128u * at;
        HVX_Vector v = fold8_dot_group(qh, base, 128u, true);
        partial[i / 8u] = Q6_V_vror_VR(v, 16u * (start - at));
    }
    HVX_Vector ab = fold8_pair_reduce(partial[0], partial[1], -8);
    HVX_Vector cd = fold8_pair_reduce(partial[2], partial[3], -8);
    HVX_Vector dots = fold8_pair_reduce(ab, cd, -4);
    return Q6_Vsf_vmpy_VsfVsf(dots, hexrex_hvx_splat_f32(attn_scale));
}

/* Inclusive prefix maxima in five shifts. Compare with the exclusive
 * prefix so a tie never rescales the accumulator. The final valid
 * lane carries the running maximum into the next block. */
static inline __attribute__((always_inline)) float fold8_online_max(float *scores, uint32_t *higher, uint32_t n,
                                                                    float max_s) {
    const HVX_Vector logits = *(const HVX_Vector *)scores;
    const HVX_Vector fill = hexrex_hvx_splat_f32(max_s);
    HVX_Vector scan = Q6_Vsf_vfmax_VsfVsf(logits, fill);
#pragma unroll
    for (uint32_t step = 4u; step <= 64u; step <<= 1)
        scan = Q6_Vsf_vfmax_VsfVsf(scan, Q6_V_vlalign_VVR(scan, fill, step));
    HVX_Vector before = Q6_V_vlalign_VVR(scan, fill, 4);
    HVX_VectorPred take = Q6_Q_vcmp_gt_VsfVsf(logits, before);
    *(HVX_Vector *)higher = Q6_V_vand_QR(take, -1);
    *(HVX_Vector *)scores = Q6_Vsf_vsub_VsfVsf(Q6_V_vmux_QVV(take, before, logits), scan);
    union {
        float f;
        int i;
    } last = {.i = Q6_R_vextract_VR(scan, 4u * (n - 1u))};
    return last.f;
}

static inline __attribute__((always_inline)) void fold8_add_value(HVX_Vector *acc, const HVX_Vector *v, float w) {
    /* Each key has one FP32 weight. Feed its bits directly from a scalar
     * register to all four HVX multiplies without a vector broadcast. */
    int32_t bits;
    memcpy(&bits, &w, sizeof(bits));
#pragma unroll
    for (uint32_t l = 0; l < 4; ++l) {
        HVX_Vector part = Q6_Vqf32_vmpy_VsfRsf(v[l], bits);
        acc[l] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(part, acc[l]));
    }
}

static inline __attribute__((always_inline)) void dsp_gqa_heads(uint32_t idx_start, uint32_t idx_end, void *arg,
                                                                int fold8) {
    /* Specialize the generic, FP16 and expanded FP32 cache paths at compile time. */
    const int expanded = fold8 == 2;
    const dsp_gqa_job_t *j = (const dsp_gqa_job_t *)arg;
    const hexrex_gqa_desc_t *desc = j->desc;
    const uint32_t H = desc->num_heads;
    const uint32_t KVH = desc->num_kv_heads;
    const uint32_t D = fold8 ? 128u : desc->head_dim;
    const uint32_t gqa = H / KVH;
    const uint32_t q_dim = H * D;
    const uint32_t kv_dim = KVH * D;
    const int tree_mode = (j->flags & HEXREX_FLAG_TREE_VERIFY) != 0u;
    const int kv_f32 = !fold8 && (j->flags & HEXREX_FLAG_KV_F32) != 0u;
    const int bidir = (j->flags & HEXREX_FLAG_ATTN_BIDIR) != 0u;
    const int has_gate = (j->flags & HEXREX_FLAG_ATTN_HAS_GATE) != 0u;
    const float attn_scale = desc->attn_scale;

    const uint16_t *kc16 = kv_f32 ? NULL : (const uint16_t *)(j->a_base + desc->k_cache_off);
    const uint16_t *vc16 = kv_f32 ? NULL : (const uint16_t *)(j->a_base + desc->v_cache_off);
    const float *kc32 = kv_f32 ? (const float *)(j->a_base + desc->k_cache_off) : NULL;
    const float *vc32 = kv_f32 ? (const float *)(j->a_base + desc->v_cache_off) : NULL;
    const uint16_t *tk16 = tree_mode ? (const uint16_t *)(j->a_base + desc->tree_k_off) : NULL;
    const uint16_t *tv16 = tree_mode ? (const uint16_t *)(j->a_base + desc->tree_v_off) : NULL;

    for (uint32_t idx = idx_start; idx < idx_end; ++idx) {
        const uint32_t r = idx / H;
        const uint32_t h = idx % H;
        const uint32_t kvh = h / gqa;
        const uint32_t pos_r = tree_mode ? j->tmeta->pos_ids[r] : (j->pos0 + r);
        const uint32_t min_pos =
            (desc->sliding_win > 0u && pos_r >= desc->sliding_win) ? (pos_r - (desc->sliding_win - 1u)) : 0u;
        const float *qh = j->q_all + (size_t)r * q_dim + (size_t)h * D;
        float local[128] __attribute__((aligned(128)));
        float *dst = j->out_all + (size_t)r * q_dim + (size_t)h * D;
        float *oh = fold8 ? local : dst;
        const float gate = has_gate ? (1.0f / (1.0f + hexrex_dsp_expf(-j->gate_all[(size_t)r * H + h]))) : 1.0f;

        float max_s = -1e30f;
        float sum_e = 0.0f;
        uint32_t n_seen = 0u;
        memset(oh, 0, (size_t)D * sizeof(float));

        /* Keep the 128-channel output in aligned scratch and separate
         * independent dot products from the serial online softmax. */
        if (fold8) {
            uint32_t stop = tree_mode ? j->cur_pos : (bidir ? j->pos0 + j->M : pos_r + 1u);
            uint32_t from = min_pos;
            int partial = 0;
            if (expanded && j->carry) {
                /* In a causal batch each row finishes at its own key.
                 * Leave completed outputs untouched in subsequent blocks. */
                if (stop <= j->expanded_base) continue;
                if (j->expanded_base) {
                    from = j->expanded_base;
                    n_seen = from;
                    max_s = j->carry[idx].peak;
                    sum_e = j->carry[idx].sum;
                    memcpy(oh, j->carry[idx].acc, sizeof(local));
                }
                const uint32_t end = j->expanded_base + j->expanded_len;
                if (end < stop) {
                    stop = end;
                    partial = 1;
                }
            }
            for (uint32_t p = from; p < stop; p += 32u) {
                uint32_t n = stop - p < 32u ? stop - p : 32u;
                const uint16_t *key = kc16 + (size_t)p * kv_dim + kvh * 128u;
                const uint16_t *val = vc16 + (size_t)p * kv_dim + kvh * 128u;
                float scores[32] __attribute__((aligned(128))) = {0};
                uint32_t h0 = 0u;
                const float *ek = NULL;
                if (expanded) {
                    ek = j->expanded + 128u * (kvh * j->expanded_len + (p - j->expanded_base));
                    *(HVX_Vector *)scores = fold8_prefix_dots(qh, j->expanded + 128u * kvh * j->expanded_len,
                                                              j->expanded_len, p - j->expanded_base, n, attn_scale);
                } else {
                    for (; h0 + 8u <= n; h0 += 8u)
                        fold8_dots_f16(scores + h0, qh, key + h0 * kv_dim, kv_dim, attn_scale);
                    for (uint32_t i = h0; i < n; ++i)
                        scores[i] = hexrex_hvx_dot_f32_f16(qh, key + i * kv_dim, 128u) * attn_scale;
                }
                /* Save the online rescale decisions before batching the exponentials.
                 * Apply the weights in their original order. */
                uint32_t higher[32] __attribute__((aligned(128)));
                uint32_t rescale = 0;
                const float previous_max = max_s;
                if (expanded) {
                    max_s = fold8_online_max(scores, higher, n, max_s);
                } else {
                    for (uint32_t i = 0; i < n; ++i) {
                        float s = scores[i];
                        if (s > max_s) {
                            rescale |= 1u << i;
                            scores[i] = max_s - s;
                            max_s = s;
                        } else {
                            scores[i] = s - max_s;
                        }
                    }
                }
                if (bidir)
                    *(HVX_Vector *)scores = hvx_exp_neg(*(HVX_Vector *)scores, -87.0f);
                else if (!expanded)
                    target_weights(scores, n);
                else if (max_s != previous_max)
                    expanded_weights(scores, n);
                if (expanded) {
                    /* Four vectors hold all 128 channels across this block of values. */
                    HVX_Vector acc[4];
#pragma unroll
                    for (uint32_t l = 0; l < 4u; ++l) acc[l] = *(const HVX_Vector *)(local + l * 32u);
                    const HVX_Vector *values = (const HVX_Vector *)(ek + 512u * j->expanded_len);
                    /* Online maxima are monotone. A tie means no value in
                     * this block could have triggered a rescale. */
                    if (!bidir && max_s == previous_max) {
                        /* Interleave scalar target FMAs with the HVX value
                         * reduction. Keep the original key order and the
                         * exact power-of-two scale from the range reduction. */
                        HVX_Vector f, scale;
                        HVX_Vector reduced = hvx_exp_reduce(*(HVX_Vector *)scores, -87.f, &f, &scale);
                        float high[32] __attribute__((aligned(128)));
                        float exponents[32] __attribute__((aligned(128)));
                        float factors[32] __attribute__((aligned(128)));
                        *(HVX_Vector *)high = reduced;
                        *(HVX_Vector *)exponents = f;
                        *(HVX_Vector *)factors = scale;
#pragma unroll 4
                        for (uint32_t i = 0; i < n; ++i) {
                            float r = high[i] + exponents[i] * 2.12194440e-4f;
                            float w = hexrex_dsp_exp_poly(r) * factors[i];
                            sum_e += w;
                            fold8_add_value(acc, values + 4u * i, w);
                        }
                    } else if (max_s == previous_max) {
#pragma unroll 2
                        for (uint32_t i = 0; i < n; ++i) {
                            const float w = scores[i];
                            sum_e += w;
                            fold8_add_value(acc, values + 4u * i, w);
                        }
                    } else {
                        for (uint32_t i = 0; i < n; ++i) {
                            float w = scores[i];
                            if (higher[i]) {
                                sum_e = sum_e * w + 1.0f;
                                HVX_Vector vs = hexrex_hvx_splat_f32(w);
#pragma unroll
                                for (uint32_t l = 0; l < 4; ++l)
                                    acc[l] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc[l], vs));
                                w = 1.f;
                            } else
                                sum_e += w;
                            fold8_add_value(acc, values + 4u * i, w);
                        }
                    }
#pragma unroll
                    for (uint32_t l = 0; l < 4u; ++l) *(HVX_Vector *)(local + l * 32u) = acc[l];
                } else {
                    for (uint32_t i = 0; i < n; ++i) {
                        float w = scores[i];
                        if (rescale & (1u << i)) {
                            sum_e = sum_e * w + 1.0f;
                            hexrex_hvx_scale_f32(oh, w, 128u);
                            w = 1.0f;
                        } else {
                            sum_e += w;
                        }
                        hexrex_hvx_axpy_f32_f16(oh, w, val + i * kv_dim, 128u);
                    }
                }
                n_seen += n;
            }
            if (expanded && partial) {
                j->carry[idx].peak = max_s;
                j->carry[idx].sum = sum_e;
                memcpy(j->carry[idx].acc, oh, sizeof(local));
                continue;
            }
        }
        if (!tree_mode && !fold8) {
            const uint32_t end_p = bidir ? (j->pos0 + j->M) : (pos_r + 1u);
            for (uint32_t p = min_pos; p < end_p; ++p) {
                float dot;
                if (kv_f32) {
                    dot = hexrex_hvx_dot_f32_f32(qh, kc32 + (size_t)p * kv_dim + (size_t)kvh * D, D);
                } else {
                    dot = hexrex_hvx_dot_f32_f16(qh, kc16 + (size_t)p * kv_dim + (size_t)kvh * D, D);
                }
                float s = dot * attn_scale;
                if (n_seen == 0u) {
                    max_s = s;
                    sum_e = 1.0f;
                    if (kv_f32) {
                        memcpy(oh, vc32 + (size_t)p * kv_dim + (size_t)kvh * D, (size_t)D * sizeof(float));
                    } else {
                        hexrex_hvx_axpy_f32_f16(oh, 1.0f, vc16 + (size_t)p * kv_dim + (size_t)kvh * D, D);
                    }
                } else if (s > max_s) {
                    float rescale = hexrex_dsp_expf(max_s - s);
                    sum_e = sum_e * rescale + 1.0f;
                    hexrex_hvx_scale_f32(oh, rescale, D);
                    if (kv_f32) {
                        hexrex_hvx_axpy_f32_f32(oh, 1.0f, vc32 + (size_t)p * kv_dim + (size_t)kvh * D, D);
                    } else {
                        hexrex_hvx_axpy_f32_f16(oh, 1.0f, vc16 + (size_t)p * kv_dim + (size_t)kvh * D, D);
                    }
                    max_s = s;
                } else {
                    float w = hexrex_dsp_expf(s - max_s);
                    sum_e += w;
                    if (kv_f32) {
                        hexrex_hvx_axpy_f32_f32(oh, w, vc32 + (size_t)p * kv_dim + (size_t)kvh * D, D);
                    } else {
                        hexrex_hvx_axpy_f32_f16(oh, w, vc16 + (size_t)p * kv_dim + (size_t)kvh * D, D);
                    }
                }
                n_seen++;
            }
        } else if (tree_mode) {
            int32_t anc_nodes[64];
            uint32_t num_anc = 0u;
            int32_t cur = (int32_t)r;
            while (cur >= 0 && num_anc < 64u) {
                if (j->tmeta->pos_ids[cur] >= min_pos) anc_nodes[num_anc++] = cur;
                cur = j->tmeta->parent_idx[cur];
            }
            for (uint32_t a = 0u; a < num_anc / 2u; ++a) {
                int32_t tmp = anc_nodes[a];
                anc_nodes[a] = anc_nodes[num_anc - 1u - a];
                anc_nodes[num_anc - 1u - a] = tmp;
            }
            const uint32_t c_start = (min_pos < j->cur_pos) ? min_pos : j->cur_pos;
            const uint32_t c_cnt = fold8 ? 0u : j->cur_pos - c_start;
            const uint32_t total_k = c_cnt + num_anc;
            for (uint32_t ki = 0u; ki < total_k; ++ki) {
                const uint16_t *kp = (ki < c_cnt) ? (kc16 + (size_t)(c_start + ki) * kv_dim + (size_t)kvh * D)
                                                  : (tk16 + (size_t)anc_nodes[ki - c_cnt] * kv_dim + (size_t)kvh * D);
                const uint16_t *vp = (ki < c_cnt) ? (vc16 + (size_t)(c_start + ki) * kv_dim + (size_t)kvh * D)
                                                  : (tv16 + (size_t)anc_nodes[ki - c_cnt] * kv_dim + (size_t)kvh * D);
                float s = hexrex_hvx_dot_f32_f16(qh, kp, D) * attn_scale;
                if (n_seen == 0u) {
                    max_s = s;
                    sum_e = 1.0f;
                    hexrex_hvx_axpy_f32_f16(oh, 1.0f, vp, D);
                } else if (s > max_s) {
                    float rescale = hexrex_dsp_expf(max_s - s);
                    sum_e = sum_e * rescale + 1.0f;
                    hexrex_hvx_scale_f32(oh, rescale, D);
                    hexrex_hvx_axpy_f32_f16(oh, 1.0f, vp, D);
                    max_s = s;
                } else {
                    float w = hexrex_dsp_expf(s - max_s);
                    sum_e += w;
                    hexrex_hvx_axpy_f32_f16(oh, w, vp, D);
                }
                n_seen++;
            }
        }
        if (sum_e > 0.0f) {
            hexrex_hvx_scale_f32(oh, gate / sum_e, D);
        }
        if (fold8) memcpy(dst, oh, sizeof(local));
    }
}

static void dsp_gqa_head_worker(uint32_t begin, uint32_t end, void *arg) {
    const dsp_gqa_job_t *j = arg;
    if (j->expanded)
        dsp_gqa_heads(begin, end, arg, 2);
    else if (j->desc->head_dim == 128u && !(j->flags & HEXREX_FLAG_KV_F32))
        dsp_gqa_heads(begin, end, arg, 1);
    else
        dsp_gqa_heads(begin, end, arg, 0);
}

/* Parallel Stage 1 worker for GQA: per-row or per-head Q/K RMSNorm + RoPE + KV write */
typedef struct {
    const hexrex_gqa_desc_t *desc;
    uint8_t *a_base;
    float *q_all;
    float *k_all;
    const float *v_all;
    const hexrex_tree_meta_t *tmeta;
    const float *q_norm_w;
    const float *k_norm_w;
    const float *inv_freq;
    const float *rc_m1;
    const float *rs_m1;
    uint32_t M;
    uint32_t pos0;
    uint32_t flags;
} dsp_gqa_prep_job_t;

static void dsp_gqa_prep_row_worker(uint32_t r_start, uint32_t r_end, void *arg) {
    const dsp_gqa_prep_job_t *j = (const dsp_gqa_prep_job_t *)arg;
    const hexrex_gqa_desc_t *desc = j->desc;
    const uint32_t H = desc->num_heads;
    const uint32_t KVH = desc->num_kv_heads;
    const uint32_t D = desc->head_dim;
    const uint32_t half = D >> 1;
    const uint32_t q_dim = H * D;
    const uint32_t kv_dim = KVH * D;
    const int tree_mode = (j->flags & HEXREX_FLAG_TREE_VERIFY) != 0u;
    const int kv_f32 = (j->flags & HEXREX_FLAG_KV_F32) != 0u;
    const int interleaved = (j->flags & HEXREX_FLAG_ROPE_INTERLEAVED) != 0u;
    const int kv_only = (j->flags & HEXREX_FLAG_ATTN_KV_ONLY) != 0u;
    float rc[128] __attribute__((aligned(128))), rs[128] __attribute__((aligned(128)));
    /* Full-attention LFM3 layers leave the upper frequency pairs unchanged. */
    uint32_t active = half;
    while (active && j->inv_freq[active - 1u] == 0.0f) --active;

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t pos = tree_mode ? j->tmeta->pos_ids[r] : (j->pos0 + r);
        for (uint32_t i = 0u; i < active; ++i) {
            const float f = j->inv_freq[i];
            if (f == 0.0f) {
                rc[i] = 1.0f;
                rs[i] = 0.0f;
            } else {
                hexrex_dsp_sincosf((float)pos * f, &rc[i], &rs[i]);
            }
        }
        if (!kv_only) {
            float *qr = j->q_all + (size_t)r * q_dim;
            for (uint32_t h = 0u; h < H; ++h) {
                float *qh = qr + (size_t)h * D;
                hexrex_hvx_rmsnorm_f32(qh, qh, j->q_norm_w, D, desc->norm_eps);
                dsp_apply_rope_precomp(qh, rc, rs, D, interleaved, active);
            }
        }
        float *kr = j->k_all + (size_t)r * kv_dim;
        const float *vr = j->v_all + (size_t)r * kv_dim;
        for (uint32_t kvh = 0u; kvh < KVH; ++kvh) {
            float *kh = kr + (size_t)kvh * D;
            const float *vh = vr + (size_t)kvh * D;
            hexrex_hvx_rmsnorm_f32(kh, kh, j->k_norm_w, D, desc->norm_eps);
            dsp_apply_rope_precomp(kh, rc, rs, D, interleaved, active);
            if (kv_f32) {
                float *kd = (float *)(j->a_base + desc->k_cache_off) + (size_t)pos * kv_dim + (size_t)kvh * D;
                float *vd = (float *)(j->a_base + desc->v_cache_off) + (size_t)pos * kv_dim + (size_t)kvh * D;
                memcpy(kd, kh, (size_t)D * sizeof(float));
                memcpy(vd, vh, (size_t)D * sizeof(float));
            } else {
                uint16_t *k_dst = tree_mode ? ((uint16_t *)(j->a_base + desc->tree_k_off) + (size_t)r * kv_dim)
                                            : ((uint16_t *)(j->a_base + desc->k_cache_off) + (size_t)pos * kv_dim);
                uint16_t *v_dst = tree_mode ? ((uint16_t *)(j->a_base + desc->tree_v_off) + (size_t)r * kv_dim)
                                            : ((uint16_t *)(j->a_base + desc->v_cache_off) + (size_t)pos * kv_dim);
                hexrex_hvx_f32_to_fp16_row(k_dst + (size_t)kvh * D, kh, D);
                hexrex_hvx_f32_to_fp16_row(v_dst + (size_t)kvh * D, vh, D);
            }
        }
    }
}

static void dsp_gqa_prep_m1_worker(uint32_t h_start, uint32_t h_end, void *arg) {
    const dsp_gqa_prep_job_t *j = (const dsp_gqa_prep_job_t *)arg;
    const hexrex_gqa_desc_t *desc = j->desc;
    const uint32_t H = desc->num_heads;
    const uint32_t KVH = desc->num_kv_heads;
    const uint32_t D = desc->head_dim;
    const uint32_t kv_dim = KVH * D;
    const int tree_mode = (j->flags & HEXREX_FLAG_TREE_VERIFY) != 0u;
    const int kv_f32 = (j->flags & HEXREX_FLAG_KV_F32) != 0u;
    const int interleaved = (j->flags & HEXREX_FLAG_ROPE_INTERLEAVED) != 0u;
    const int kv_only = (j->flags & HEXREX_FLAG_ATTN_KV_ONLY) != 0u;
    const uint32_t pos = tree_mode ? j->tmeta->pos_ids[0] : j->pos0;
    const uint32_t q_cnt = kv_only ? 0u : H;

    for (uint32_t idx = h_start; idx < h_end; ++idx) {
        if (idx < q_cnt) {
            float *qh = j->q_all + (size_t)idx * D;
            hexrex_hvx_rmsnorm_f32(qh, qh, j->q_norm_w, D, desc->norm_eps);
            dsp_apply_rope_precomp(qh, j->rc_m1, j->rs_m1, D, interleaved, D / 2u);
        } else {
            const uint32_t kvh = idx - q_cnt;
            float *kh = j->k_all + (size_t)kvh * D;
            const float *vh = j->v_all + (size_t)kvh * D;
            hexrex_hvx_rmsnorm_f32(kh, kh, j->k_norm_w, D, desc->norm_eps);
            dsp_apply_rope_precomp(kh, j->rc_m1, j->rs_m1, D, interleaved, D / 2u);
            if (kv_f32) {
                float *kd = (float *)(j->a_base + desc->k_cache_off) + (size_t)pos * kv_dim + (size_t)kvh * D;
                float *vd = (float *)(j->a_base + desc->v_cache_off) + (size_t)pos * kv_dim + (size_t)kvh * D;
                memcpy(kd, kh, (size_t)D * sizeof(float));
                memcpy(vd, vh, (size_t)D * sizeof(float));
            } else {
                uint16_t *k_dst = tree_mode ? (uint16_t *)(j->a_base + desc->tree_k_off)
                                            : ((uint16_t *)(j->a_base + desc->k_cache_off) + (size_t)pos * kv_dim);
                uint16_t *v_dst = tree_mode ? (uint16_t *)(j->a_base + desc->tree_v_off)
                                            : ((uint16_t *)(j->a_base + desc->v_cache_off) + (size_t)pos * kv_dim);
                hexrex_hvx_f32_to_fp16_row(k_dst + (size_t)kvh * D, kh, D);
                hexrex_hvx_f32_to_fp16_row(v_dst + (size_t)kvh * D, vh, D);
            }
        }
    }
}

/* One DFlash2 block shares its entire prefix across 16 positions and
 * four query heads per KV head. Each KV head therefore supplies two
 * complete 32-row HMX tiles. The causal target retains online FP32 GQA.
 * Share the tile budget among four, two, or one KV head at a time.
 * Keep a complete softmax and a single HMX accumulator for each query
 * regardless of the prefix length. */
#define DRAFT_KV_TILES 368u
typedef struct __attribute__((aligned(128))) {
    uint8_t query[8][8192];
    /* All QK products finish before softmax. Their keys occupy exactly
     * the space for the widened score pairs, off the worker stacks. */
    union {
        uint8_t key[DRAFT_KV_TILES][8192];
        HVX_Vector rows[32 * DRAFT_KV_TILES][2];
    };
    uint8_t value[4 * DRAFT_KV_TILES][2048];
    union {
        uint16_t tail[4][32 * 128];
        uint8_t scores[2 * DRAFT_KV_TILES][2048];
    };
    uint8_t out[8][4][2048];
} draft_gqa_scratch_t;
_Static_assert(sizeof(draft_gqa_scratch_t) <= VTCM_OFF_STATE - VTCM_OFF_WGT_A, "draft GQA scratch");

typedef struct {
    const dsp_gqa_job_t *j;
    draft_gqa_scratch_t *work;
    uint32_t len, nt, heads, first;
} draft_gqa_t;

/* Each KV head has 16 tasks to pack four query heads at each position,
 * then one task per 32-key tile to transpose keys and pack values. */
static void draft_gqa_pack(uint32_t start, uint32_t end, void *arg) {
    const draft_gqa_t *b = arg;
    const dsp_gqa_job_t *j = b->j;
    const uint16_t *kc = (const uint16_t *)(j->a_base + j->desc->k_cache_off);
    const uint16_t *vc = (const uint16_t *)(j->a_base + j->desc->v_cache_off);
    for (uint32_t ix = start; ix < end; ix++) {
        if (ix < 16u * b->heads) {
            uint32_t kv = b->first + ix / 16, r = ix % 16;
            const HVX_Vector *x = (const HVX_Vector *)(j->q_all + r * 2048 + kv * 512);
            HVX_Vector *dst = (HVX_Vector *)(b->work->query[kv * 2 + r / 8]) + (r % 8) * 2;
#pragma unroll
            for (uint32_t i = 0; i < 2; i++) {
#pragma unroll
                for (uint32_t u = 0; u < 4; u++) {
                    HVX_Vector z = Q6_V_vzero();
                    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(x[8 * i + u], z);
                    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(x[8 * i + u + 4], z);
                    dst[16 * u + i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
                }
            }
        } else {
            uint32_t head = ix % b->heads, t = ix / b->heads - 16u;
            uint32_t kv = b->first + head;
            uint32_t n = b->len - 32 * t;
            const uint16_t *key = kc + 32 * t * 512 + 128 * kv, *val = vc + 32 * t * 512 + 128 * kv;
            uint8_t *packed = b->work->key[head * b->nt + t];
            if (n < 32) {
                /* Each head owns its last block until all pack tasks finish. */
                uint16_t *tail = b->work->tail[kv];
                for (uint32_t r = 0; r < 32; r++) {
                    HVX_Vector *p = (HVX_Vector *)(tail + r * 128);
                    p[0] = r < n ? *(const HVX_Vector *)(key + r * 512) : Q6_V_vzero();
                    p[1] = r < n ? *(const HVX_Vector *)(key + r * 512 + 64) : Q6_V_vzero();
                }
                hexrex_pack_wgt_nk_fp16_to_vtcm(packed, tail, 32, 128, 128);
            } else
                hexrex_pack_wgt_nk_fp16_to_vtcm(packed, key, 32, 128, 512);
            for (uint32_t r = 0; r < 16; r++) {
                const HVX_Vector *src = (const HVX_Vector *)val;
                /* Two positions per vector pair, eight vectors per cache row. */
                const uint32_t row = r * 16u;
#pragma unroll
                for (uint32_t u = 0; u < 2; u++) {
                    HVX_Vector v0 = 2 * r < n ? src[row + u] : Q6_V_vzero(),
                               v1 = 2 * r + 1 < n ? src[row + 8 + u] : Q6_V_vzero();
                    HVX_VectorPair pair = Q6_W_vshuff_VVR(v1, v0, -2);
                    ((HVX_Vector *)(b->work->value[(head * 4 + u * 2) * b->nt + t]))[r] = Q6_V_lo_W(pair);
                    ((HVX_Vector *)(b->work->value[(head * 4 + u * 2 + 1) * b->nt + t]))[r] = Q6_V_hi_W(pair);
                }
            }
        }
    }
}

/* Mask the tail before reducing. Widen both rows of each HMX pair to
 * FP32 for softmax, then replace the logits with packed FP16 weights. */
static void draft_gqa_softmax(uint32_t start, uint32_t end, void *arg) {
    const draft_gqa_t *b = arg;
    HVX_Vector scale = hexrex_hvx_splat_f32(b->j->desc->attn_scale);
    for (uint32_t ix = start; ix < end; ++ix) {
        HVX_Vector *base = (HVX_Vector *)(b->work->scores[(ix / 16) * b->nt]) + (ix % 16);
        HVX_Vector(*s)[2] = b->work->rows + ix * b->nt;
        HVX_Vector z = Q6_V_vzero(), lo = hexrex_hvx_splat_f32(-1e10f);
        HVX_Vector peak[2] = {lo, lo};
        for (uint32_t t = 0; t < b->nt; t++) {
            HVX_VectorPair v = Q6_Wqf32_vmpy_VhfVhf(base[16 * t], Q6_V_vsplat_R(0x3c003c00));
#pragma unroll
            for (int u = 0; u < 2; u++) {
                HVX_Vector x = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(u ? Q6_V_hi_W(v) : Q6_V_lo_W(v)), scale);
                if (32 * (t + 1) > b->len) x = Q6_V_vmux_QVV(Q6_Q_vsetq_R(4 * (b->len - 32 * t)), x, lo);
                s[t][u] = x;
                peak[u] = Q6_Vsf_vmax_VsfVsf(x, peak[u]);
            }
        }
        HVX_Vector factor[2];
#pragma unroll
        for (int u = 0; u < 2; u++) {
            HVX_Vector sum = z, max = hexrex_hvx_splat_f32(hexrex_hvx_reduce_max_sf_inline(peak[u]));
            for (uint32_t t = 0; t < b->nt; ++t) {
                s[t][u] = hvx_exp_neg(Q6_Vsf_vsub_VsfVsf(s[t][u], max), -87.0f);
                sum = Q6_Vsf_vadd_VsfVsf(sum, s[t][u]);
            }
            factor[u] = hexrex_hvx_splat_f32(1.f / hexrex_hvx_reduce_sum_sf_inline(sum));
        }
        for (uint32_t t = 0; t < b->nt; t++) {
            HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(s[t][0], factor[0]);
            HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(s[t][1], factor[1]);
            base[16 * t] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        }
    }
}

static void draft_gqa_finish(uint32_t start, uint32_t end, void *arg) {
    const draft_gqa_t *b = arg;
    for (uint32_t ix = start; ix < end; ix++) {
        uint32_t kv = ix / 16, r = ix % 16;
        float *dst = b->j->out_all + r * 2048 + kv * 512;
        for (uint32_t u = 0; u < 4; u++) {
            const uint8_t *src = b->work->out[kv * 2 + r / 8][u] + (r % 8) * 256;
            hexrex_accum_out_vtcm_to_f32(dst + u * 32, src, 4, 128, 0);
        }
    }
}

static void draft_gqa_hmx(const hexrex_vtcm_t *vtcm, dsp_gqa_job_t *j, uint32_t len) {
    uint32_t nt = (len + 31) / 32;
    draft_gqa_scratch_t *work = (draft_gqa_scratch_t *)hexrex_vtcm_wgt_a(vtcm);
    const uint32_t heads = nt <= DRAFT_KV_TILES / 4u ? 4u : nt <= DRAFT_KV_TILES / 2u ? 2u : 1u;
    draft_gqa_t b = {j, work, len, nt, heads, 0};
    uint8_t *bias = hexrex_vtcm_bias_ptr(vtcm);
    hexrex_hmx_init_identity_bias(bias);
    for (b.first = 0; b.first < 4u; b.first += heads) {
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, (16u + nt) * heads, 1u, draft_gqa_pack, &b);
        /* Q and the final result retain their global head indices. All
         * intermediate tiles are contiguous and local to this group. */
        for (uint32_t q = 0; q < heads * 2; q++) {
            for (uint32_t t = 0; t < nt; t++)
                hexrex_hmx_mpy_fp16_32x32(work->query[2 * b.first + q], work->key[(q / 2) * nt + t],
                                          work->scores[q * nt + t], bias, 4u);
        }
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, 32u * heads, 2u, draft_gqa_softmax, &b);
        for (uint32_t q = 0; q < heads * 2; q++) {
            for (uint32_t u = 0; u < 4; u++)
                hexrex_hmx_mpy_fp16_32x32(work->scores[q * nt], work->value[((q / 2) * 4 + u) * nt],
                                          work->out[2 * b.first + q][u], bias, nt);
        }
    }
    hexrex_dsp_pool_parallel_for(g_active_hvx_pool, 64, 1u, draft_gqa_finish, &b);
}

int hexrex_v81_gqa_attn_hvx(const hexrex_vtcm_t *vtcm, const hexrex_gqa_desc_t *desc, const uint8_t *w_base,
                            uint8_t *a_base, uint32_t M, uint32_t cur_pos, uint32_t pos0, uint32_t flags) {
    if (!desc || !w_base || !a_base || M == 0u || desc->num_heads == 0u || desc->num_kv_heads == 0u ||
        desc->head_dim == 0u || desc->head_dim > 256u || (desc->head_dim & 31u) != 0u) {
        return HEXREX_ERR_INVALID;
    }
    const uint32_t H = desc->num_heads;
    const uint32_t KVH = desc->num_kv_heads;
    const uint32_t D = desc->head_dim;
    if ((H / KVH) == 0u) return HEXREX_ERR_INVALID;
    const int tree_mode = (flags & HEXREX_FLAG_TREE_VERIFY) != 0u;
    const int kv_only = (flags & HEXREX_FLAG_ATTN_KV_ONLY) != 0u;
    const int has_gate = (flags & HEXREX_FLAG_ATTN_HAS_GATE) != 0u;

    float *q_all = kv_only ? NULL : (float *)(a_base + desc->q_off);
    float *k_all = (float *)(a_base + desc->k_off);
    const float *v_all = (const float *)(a_base + desc->v_off);
    const float *gate_all = has_gate ? (const float *)(a_base + desc->gate_off) : NULL;
    float *out_all = kv_only ? NULL : (float *)(a_base + desc->out_off);
    const hexrex_tree_meta_t *tmeta = tree_mode ? (const hexrex_tree_meta_t *)(a_base + desc->tree_meta_off) : NULL;
    const float *q_norm_w = kv_only ? NULL : (const float *)(w_base + desc->q_norm_w_off);
    const float *k_norm_w = (const float *)(w_base + desc->k_norm_w_off);
    const float *inv_freq = (const float *)(w_base + desc->inv_freq_w_off);

    /* Stage 1: 6x HVX parallel Q/K RMSNorm + Cody-Waite RoPE + KV cache write */
    if (M >= 2u) {
        dsp_gqa_prep_job_t pjob = {desc,     a_base,   q_all, k_all, v_all, tmeta, q_norm_w,
                                   k_norm_w, inv_freq, NULL,  NULL,  M,     pos0,  flags};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, M, 1u, dsp_gqa_prep_row_worker, &pjob);
    } else {
        float rc[128], rs[128];
        const uint32_t half = D >> 1;
        const uint32_t pos = tree_mode ? tmeta->pos_ids[0] : pos0;
        for (uint32_t i = 0u; i < half; ++i) {
            const float f = inv_freq[i];
            if (f == 0.0f) {
                rc[i] = 1.0f;
                rs[i] = 0.0f;
            } else {
                hexrex_dsp_sincosf((float)pos * f, &rc[i], &rs[i]);
            }
        }
        dsp_gqa_prep_job_t pjob = {desc,     a_base,   q_all, k_all, v_all, tmeta, q_norm_w,
                                   k_norm_w, inv_freq, rc,    rs,    1u,    pos0,  flags};
        const uint32_t total_h = (kv_only ? 0u : H) + KVH;
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, total_h, 2u, dsp_gqa_prep_m1_worker, &pjob);
    }

    if (kv_only) return HEXREX_OK;

    /* Stage 2: dense bidirectional draft attention or online HVX attention. */
    dsp_gqa_job_t job = {desc, a_base, q_all, out_all, gate_all, tmeta, M, cur_pos, pos0, flags, NULL, 0, 0, NULL};
    if (vtcm && vtcm->base && vtcm->size >= VTCM_OFF_STATE && M >= 5u && KVH == 4u && H == 16u && D == 128u &&
        !(flags & HEXREX_FLAG_KV_F32)) {
        /* Stage 1 has published new KV entries. Tree rows live in
         * separate buffers and must still be walked in ancestor order. */
        const uint64_t len = tree_mode ? cur_pos : (uint64_t)pos0 + M;
        if (g_hmx_enabled && M == 16u && !tree_mode && !has_gate && (flags & HEXREX_FLAG_ATTN_BIDIR) &&
            !desc->sliding_win && len <= 32u * DRAFT_KV_TILES) {
            draft_gqa_hmx(vtcm, &job, (uint32_t)len);
            return HEXREX_OK;
        }
        /* Sliding tree verification never needs positions older than
         * the earliest window. Use window-relative coordinates in VTCM. */
        if (tree_mode && desc->sliding_win && len >= desc->sliding_win) {
            uint32_t first = cur_pos;
            for (uint32_t r = 0; r < M; r++)
                if (tmeta->pos_ids[r] < first) first = tmeta->pos_ids[r];
            if (first >= desc->sliding_win) job.expanded_base = first - (desc->sliding_win - 1u);
        }
        const uint64_t span = len - job.expanded_base;
        if (span > 512u && len <= UINT32_MAX && M <= FOLD8_PREFILL_ROWS && !desc->sliding_win) {
            const uint32_t block = M <= 34u ? FOLD8_GQA_BLOCK : FOLD8_PREFILL_BLOCK;
            job.expanded = (float *)hexrex_vtcm_wgt_a(vtcm);
            job.carry = (fold8_carry_t *)(job.expanded + block * 1024u);
            for (uint32_t base = 0; base < len; base += job.expanded_len) {
                const uint32_t left = (uint32_t)len - base;
                job.expanded_base = base;
                /* Preserve 32-position reduction boundaries. Keep enough valid
                 * keys in the last block to allow an 8-position dot group. */
                job.expanded_len = left <= block ? left : left < block + 16u ? block - 32u : block;
                hexrex_dsp_pool_parallel_for(g_active_hvx_pool, job.expanded_len, 4u, fold8_unpack_kv, &job);
                hexrex_dsp_pool_parallel_for(g_active_hvx_pool, M * H, 2u, dsp_gqa_head_worker, &job);
            }
            return HEXREX_OK;
        }
        if (span >= 16u && span <= VTCM_SIZE_MOE / (2u * 4u * 128u * sizeof(float))) {
            job.expanded = (float *)hexrex_vtcm_moe_ptr(vtcm);
            job.expanded_len = (uint32_t)span;
            hexrex_dsp_pool_parallel_for(g_active_hvx_pool, job.expanded_len, 4u, fold8_unpack_kv, &job);
        }
    }
    hexrex_dsp_pool_parallel_for(g_active_hvx_pool, M * H, 2u, dsp_gqa_head_worker, &job);
    return HEXREX_OK;
}

/* ============================================================================
 * Phase 3 Kernel: Multi-HVX-128B Qwen4 Gated DeltaNet Step (6x HVX Parallel)
 *   - 6x HVX parallel Causal Conv-K + HVX SiLU -> L2-norm Q/K ->
 *     6x HVX parallel decay & delta rule (with l2fetch on S rows) -> Gated RMSNorm
 * ============================================================================ */
typedef struct {
    float *qkv;
    float *cstate;
    const float *conv_w;
    uint32_t qkv_dim;
    uint32_t ck;
} dsp_gdn_conv_job_t;

static void dsp_gdn_conv_worker(uint32_t c_start, uint32_t c_end, void *arg) {
    const dsp_gdn_conv_job_t *j = (const dsp_gdn_conv_job_t *)arg;
    const uint32_t qkv_dim = j->qkv_dim;
    const uint32_t ck = j->ck;
    const uint32_t cs = ck - 1u;
    const HVX_Vector v_one = hexrex_hvx_splat_f32(1.0f);

    for (uint32_t c = c_start; c < c_end; ++c) {
        const float *wc = j->conv_w + (size_t)c * ck;
        float raw = j->qkv[c];
        float acc = raw * wc[cs];
        for (uint32_t t = 0u; t < cs; ++t) acc += j->cstate[(size_t)t * qkv_dim + c] * wc[t];
        for (uint32_t t = 0u; t + 1u < cs; ++t) {
            j->cstate[(size_t)t * qkv_dim + c] = j->cstate[(size_t)(t + 1u) * qkv_dim + c];
        }
        if (cs > 0u) j->cstate[(size_t)(cs - 1u) * qkv_dim + c] = raw;
        j->qkv[c] = acc;
    }
    uint32_t c = c_start;
    for (; c + 32u <= c_end; c += 32u) {
        hexrex_vstoreu(j->qkv + c, hexrex_hvx_swiglu_f32(hexrex_vloadu(j->qkv + c), v_one));
    }
    for (; c < c_end; ++c) {
        j->qkv[c] = j->qkv[c] / (1.0f + hexrex_dsp_expf(-j->qkv[c]));
    }
}

typedef struct {
    const hexrex_gdn_desc_t *desc;
    const float *q_all;
    const float *k_all;
    const float *v_all;
    const float *z_row;
    const float *ba;
    float *out_row;
    float *state_s;
    const float *a_log;
    const float *dt_bias;
    const float *norm_w;
    uint32_t gqa;
} dsp_gdn_head_job_t;

static void dsp_gdn_head_worker(uint32_t vh_start, uint32_t vh_end, void *arg) {
    const dsp_gdn_head_job_t *j = (const dsp_gdn_head_job_t *)arg;
    const hexrex_gdn_desc_t *desc = j->desc;
    const uint32_t D = desc->head_dim;
    const uint32_t nvecs = D >> 5;

    for (uint32_t vh = vh_start; vh < vh_end; ++vh) {
        const uint32_t kh = vh / j->gqa;
        const float *qh = j->q_all + (size_t)kh * D;
        const float *k_vec = j->k_all + (size_t)kh * D;
        const float *v_vec = j->v_all + (size_t)vh * D;
        const float *z_vec = j->z_row + (size_t)vh * D;
        float *o_vec = j->out_row + (size_t)vh * D;

        float beta = 1.0f / (1.0f + hexrex_dsp_expf(-j->ba[vh]));
        float a_in = j->ba[desc->val_heads + vh] + j->dt_bias[vh];
        float softplus = hexrex_dsp_log1p_expf(a_in);
        float decay = hexrex_dsp_expf(-hexrex_dsp_expf(j->a_log[vh]) * softplus);

        float *Sh = j->state_s + (size_t)vh * D * D;
        const HVX_Vector v_dec = hexrex_hvx_splat_f32(decay);
        const HVX_Vector v_bet = hexrex_hvx_splat_f32(beta);

        HVX_Vector v_pred[8];
        HVX_Vector v_delta[8];
        HVX_Vector v_out[8];
        for (uint32_t v = 0u; v < nvecs; ++v) v_pred[v] = Q6_V_vzero();

        /* Sweep 1: Sh *= decay; pred += Sh^T * k (with l2fetch on next row) */
        for (uint32_t i = 0u; i < D; ++i) {
            float *row = Sh + (size_t)i * D;
            if (i + 1u < D) hexrex_l2fetch_tile(row + D, D * (uint32_t)sizeof(float));
            HVX_Vector v_ki = hexrex_hvx_splat_f32(k_vec[i]);
            for (uint32_t v = 0u; v < nvecs; ++v) {
                const uint32_t off = v << 5;
                HVX_Vector sv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hexrex_vloadu(row + off), v_dec));
                hexrex_vstoreu(row + off, sv);
                v_pred[v] = Q6_Vqf32_vadd_Vqf32Vqf32(v_pred[v], Q6_Vqf32_vmpy_VsfVsf(sv, v_ki));
            }
        }
        for (uint32_t v = 0u; v < nvecs; ++v) {
            const uint32_t off = v << 5;
            HVX_Vector diff =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hexrex_vloadu(v_vec + off), Q6_Vsf_equals_Vqf32(v_pred[v])));
            v_delta[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_bet, diff));
            v_out[v] = Q6_V_vzero();
        }
        /* Sweep 2: Sh += k * delta^T; out += Sh^T * q (with l2fetch on next row) */
        for (uint32_t i = 0u; i < D; ++i) {
            float *row = Sh + (size_t)i * D;
            if (i + 1u < D) hexrex_l2fetch_tile(row + D, D * (uint32_t)sizeof(float));
            HVX_Vector v_ki = hexrex_hvx_splat_f32(k_vec[i]);
            HVX_Vector v_qi = hexrex_hvx_splat_f32(qh[i]);
            for (uint32_t v = 0u; v < nvecs; ++v) {
                const uint32_t off = v << 5;
                HVX_Vector sv = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_ki, v_delta[v]), hexrex_vloadu(row + off)));
                hexrex_vstoreu(row + off, sv);
                v_out[v] = Q6_Vqf32_vadd_Vqf32Vqf32(v_out[v], Q6_Vqf32_vmpy_VsfVsf(sv, v_qi));
            }
        }
        for (uint32_t v = 0u; v < nvecs; ++v) {
            hexrex_vstoreu(o_vec + (v << 5), Q6_Vsf_equals_Vqf32(v_out[v]));
        }
        hexrex_hvx_rmsnorm_f32(o_vec, o_vec, j->norm_w, D, desc->norm_eps);
        for (uint32_t v = 0u; v < nvecs; ++v) {
            const uint32_t off = v << 5;
            hexrex_vstoreu(o_vec + off, hexrex_hvx_swiglu_f32(hexrex_vloadu(z_vec + off), hexrex_vloadu(o_vec + off)));
        }
    }
}

int hexrex_v81_gdn_step_hvx_vtcm(const hexrex_vtcm_t *vtcm, const hexrex_gdn_desc_t *desc, const uint8_t *w_base,
                                 uint8_t *a_base, uint32_t M) {
    if (!desc || !w_base || !a_base || M == 0u || desc->key_heads == 0u || desc->val_heads == 0u ||
        desc->head_dim == 0u || desc->head_dim > 256u || (desc->head_dim & 31u) != 0u || desc->conv_k == 0u) {
        return HEXREX_ERR_INVALID;
    }
    const uint32_t D = desc->head_dim;
    const uint32_t key_dim = desc->key_heads * D;
    const uint32_t val_dim = desc->val_heads * D;
    const uint32_t qkv_dim = 2u * key_dim + val_dim;
    const uint32_t gqa = desc->val_heads / desc->key_heads;
    if (gqa == 0u) return HEXREX_ERR_INVALID;

    float *qkv_all = (float *)(a_base + desc->qkv_off);
    const float *z_all = (const float *)(a_base + desc->z_off);
    const float *ba_all = (const float *)(a_base + desc->ba_off);
    float *out_all = (float *)(a_base + desc->out_off);
    float *state_s = (float *)(a_base + desc->state_s_off);
    float *cstate = (float *)(a_base + desc->conv_st_off);
    const float *conv_w = (const float *)(w_base + desc->conv_w_off);
    const float *a_log = (const float *)(w_base + desc->a_log_w_off);
    const float *dt_bias = (const float *)(w_base + desc->dt_bias_w_off);
    const float *norm_w = (const float *)(w_base + desc->norm_w_off);

    uint32_t m0 = 0u;
    /* TRUE WY-HMX Chunk-32 fused DSP path: ALL heads, Conv-K, L2, WY-HMX, RMSNorm+SiLU with 0 host round-trips! */
    if (vtcm && vtcm->base && g_hmx_enabled && D == 128u && M >= 32u) {
        uint8_t *scratch = hexrex_vtcm_moe_ptr(vtcm);
        float *q_head = (float *)(scratch + 77824u);  /* 16 KB: [32, 128] */
        float *k_head = (float *)(scratch + 94208u);  /* 16 KB: [32, 128] */
        float *v_head = (float *)(scratch + 110592u); /* 16 KB: [32, 128] */
        float *o_head = (float *)(scratch + 126976u); /* 16 KB: [32, 128] */
        float dec_arr[32], bet_arr[32];

        for (; m0 + 32u <= M; m0 += 32u) {
            /* 1. 6x HVX Causal Conv-K + SiLU + L2 Q/K norm across all 32 tokens */
            for (uint32_t t = 0u; t < 32u; ++t) {
                float *qkv = qkv_all + (size_t)(m0 + t) * qkv_dim;
                dsp_gdn_conv_job_t cjob = {qkv, cstate, conv_w, qkv_dim, desc->conv_k};
                hexrex_dsp_pool_parallel_for(g_active_hvx_pool, qkv_dim, 64u, dsp_gdn_conv_worker, &cjob);
                for (uint32_t kh = 0u; kh < desc->key_heads; ++kh) {
                    float *qh = qkv + (size_t)kh * 128u;
                    float *k_vec = qkv + key_dim + (size_t)kh * 128u;
                    float sq = hexrex_hvx_dot_f32_f32(qh, qh, 128u);
                    float sk = hexrex_hvx_dot_f32_f32(k_vec, k_vec, 128u);
                    hexrex_hvx_scale_f32(qh, desc->q_scale * hexrex_dsp_rsqrtf(sq + 1e-6f), 128u);
                    hexrex_hvx_scale_f32(k_vec, hexrex_dsp_rsqrtf(sk + 1e-6f), 128u);
                }
            }

            /* 2. Per-head WY-HMX Chunk-32 recurrence + gated RMSNorm inside DSP */
            for (uint32_t vh = 0u; vh < desc->val_heads; ++vh) {
                const uint32_t kh = vh / gqa;
                const float exp_alog = hexrex_dsp_expf(a_log[vh]);
                const float dtb = dt_bias[vh];
                for (uint32_t t = 0u; t < 32u; ++t) {
                    const float *qkv = qkv_all + (size_t)(m0 + t) * qkv_dim;
                    memcpy(q_head + (size_t)t * 128u, qkv + (size_t)kh * 128u, 128u * sizeof(float));
                    memcpy(k_head + (size_t)t * 128u, qkv + key_dim + (size_t)kh * 128u, 128u * sizeof(float));
                    memcpy(v_head + (size_t)t * 128u, qkv + 2u * key_dim + (size_t)vh * 128u, 128u * sizeof(float));
                    const float *ba = ba_all + (size_t)(m0 + t) * (2u * desc->val_heads);
                    bet_arr[t] = 1.0f / (1.0f + hexrex_dsp_expf(-ba[vh]));
                    float a_in = ba[desc->val_heads + vh] + dtb;
                    float sp = (a_in > 20.0f) ? a_in : hexrex_dsp_log1p_expf(a_in);
                    dec_arr[t] = hexrex_dsp_expf(-exp_alog * sp);
                }
                float *Sh = state_s + (size_t)vh * 128u * 128u;
                (void)gdn_wy_hmx_chunk32_f32(vtcm, q_head, k_head, v_head, dec_arr, bet_arr, Sh, o_head);
                for (uint32_t t = 0u; t < 32u; ++t) {
                    float *o_vec = out_all + (size_t)(m0 + t) * val_dim + (size_t)vh * 128u;
                    const float *z_vec = z_all + (size_t)(m0 + t) * val_dim + (size_t)vh * 128u;
                    hexrex_hvx_rmsnorm_f32(o_vec, o_head + (size_t)t * 128u, norm_w, 128u, desc->norm_eps);
                    for (uint32_t v = 0u; v < 4u; ++v) {
                        const uint32_t off = v << 5;
                        hexrex_vstoreu(o_vec + off,
                                       hexrex_hvx_swiglu_f32(hexrex_vloadu(z_vec + off), hexrex_vloadu(o_vec + off)));
                    }
                }
            }
        }
    }

    for (uint32_t m = m0; m < M; ++m) {
        float *qkv = qkv_all + (size_t)m * qkv_dim;
        const float *z_row = z_all + (size_t)m * val_dim;
        const float *ba = ba_all + (size_t)m * (2u * desc->val_heads);
        float *out_row = out_all + (size_t)m * val_dim;

        /* 1. 6x HVX parallel Causal Conv-K + HVX SiLU */
        dsp_gdn_conv_job_t cjob = {qkv, cstate, conv_w, qkv_dim, desc->conv_k};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, qkv_dim, 64u, dsp_gdn_conv_worker, &cjob);

        /* 2. Per-head HVX L2-normalize Q (scaled by q_scale) & K */
        float *q_all = qkv;
        float *k_all = qkv + key_dim;
        float *v_all = qkv + 2u * key_dim;
        for (uint32_t kh = 0u; kh < desc->key_heads; ++kh) {
            float *qh = q_all + (size_t)kh * D;
            float *k_vec = k_all + (size_t)kh * D;
            float sq = hexrex_hvx_dot_f32_f32(qh, qh, D);
            float sk = hexrex_hvx_dot_f32_f32(k_vec, k_vec, D);
            hexrex_hvx_scale_f32(qh, desc->q_scale * hexrex_dsp_rsqrtf(sq + 1e-6f), D);
            hexrex_hvx_scale_f32(k_vec, hexrex_dsp_rsqrtf(sk + 1e-6f), D);
        }

        /* 3. Parallel 6x HVX Gated Delta-Rule Recurrence across all val_heads */
        dsp_gdn_head_job_t job = {desc, q_all, k_all, v_all, z_row, ba, out_row, state_s, a_log, dt_bias, norm_w, gqa};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, desc->val_heads, 1u, dsp_gdn_head_worker, &job);
    }
    return HEXREX_OK;
}

int hexrex_v81_gdn_step_hvx(const hexrex_gdn_desc_t *desc, const uint8_t *w_base, uint8_t *a_base, uint32_t M) {
    return hexrex_v81_gdn_step_hvx_vtcm(NULL, desc, w_base, a_base, M);
}

/* ============================================================================
 * Phase 3 DSP-Resident mHC (Manifold Hyper-Connections) & Engram Gate Kernels
 * Eliminates host CPU round-trips between Qwen4 sublayers!
 *   - HEXREX_OP_MHC_HVX:
 *       aux0 == 0 (aggregate): out[r, d] = sum_{s=0..S-1} h_pre[s] * streams[r, s, d]
 *       aux0 == 1 (scatter):   streams[r, i, d] = sum_{j=0..S-1} h_res[i*S+j] * streams[r, j, d] + h_post[i] * y[r, d]
 *         (coeffs layout at b_va: h_pre[S] for agg; h_post[S] followed by h_res[S*S] for scatter; tmp at d_va)
 *   - HEXREX_OP_ENGRAM_GATE_HVX:
 *       u[r, d] += sigmoid(dot(norm[r], k[r]) * inv_sqH) * v[r, d]
 * ============================================================================ */
int hexrex_v81_mhc_hvx(uint32_t mode, uint32_t M, uint32_t S, uint32_t H, float *streams, const float *coeffs,
                       float *out_or_y, float *tmp) {
    if (!streams || !coeffs || !out_or_y || M == 0u || S == 0u || S > 8u || H == 0u) return HEXREX_ERR_INVALID;
    const uint32_t h_vec = H & ~31u;
    if (mode == 0u) {
        /* Aggregate: out_or_y[r] = sum_s coeffs[s] * streams[r, s] */
        for (uint32_t r = 0u; r < M; ++r) {
            const float *sr = streams + (size_t)r * S * H;
            float *u = out_or_y + (size_t)r * H;
            for (uint32_t d = 0u; d < h_vec; d += 32u) {
                HVX_Vector acc = Q6_V_vzero();
                for (uint32_t s = 0u; s < S; ++s) {
                    HVX_Vector vs = hexrex_vloadu(sr + (size_t)s * H + d);
                    HVX_Vector vw = hexrex_hvx_splat_f32(coeffs[s]);
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vs, vw));
                }
                hexrex_vstoreu(u + d, Q6_Vsf_equals_Vqf32(acc));
            }
            for (uint32_t d = h_vec; d < H; ++d) {
                float acc = 0.0f;
                for (uint32_t s = 0u; s < S; ++s) acc += coeffs[s] * sr[(size_t)s * H + d];
                u[d] = acc;
            }
        }
        return HEXREX_OK;
    }
    if (!tmp) return HEXREX_ERR_INVALID;
    const float *h_post = coeffs;
    const float *h_res = coeffs + S;
    for (uint32_t r = 0u; r < M; ++r) {
        float *sr = streams + (size_t)r * S * H;
        const float *yr = out_or_y + (size_t)r * H;
        for (uint32_t i = 0u; i < S; ++i) {
            float *dst = tmp + (size_t)i * H;
            const HVX_Vector v_hp = hexrex_hvx_splat_f32(h_post[i]);
            for (uint32_t d = 0u; d < h_vec; d += 32u) {
                HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(hexrex_vloadu(yr + d), v_hp);
                for (uint32_t j = 0u; j < S; ++j) {
                    HVX_Vector vs = hexrex_vloadu(sr + (size_t)j * H + d);
                    HVX_Vector vr = hexrex_hvx_splat_f32(h_res[i * S + j]);
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vs, vr));
                }
                hexrex_vstoreu(dst + d, Q6_Vsf_equals_Vqf32(acc));
            }
            for (uint32_t d = h_vec; d < H; ++d) {
                float acc = h_post[i] * yr[d];
                for (uint32_t j = 0u; j < S; ++j) acc += h_res[i * S + j] * sr[(size_t)j * H + d];
                dst[d] = acc;
            }
        }
        memcpy(sr, tmp, (size_t)S * H * sizeof(float));
    }
    return HEXREX_OK;
}

int hexrex_v81_engram_gate_hvx(const float *norm_all, const float *k_all, const float *v_all, float *u_all, uint32_t M,
                               uint32_t H, float inv_sqH) {
    if (!norm_all || !k_all || !v_all || !u_all || M == 0u || H == 0u) return HEXREX_ERR_INVALID;
    for (uint32_t r = 0u; r < M; ++r) {
        const float *nr = norm_all + (size_t)r * H;
        const float *kr = k_all + (size_t)r * H;
        const float *vr = v_all + (size_t)r * H;
        float *ur = u_all + (size_t)r * H;
        float dot = hexrex_hvx_dot_f32_f32(nr, kr, H);
        float alpha = 1.0f / (1.0f + hexrex_dsp_expf(-(dot * inv_sqH)));
        hexrex_hvx_scaled_add_f32(ur, vr, alpha, H);
    }
    return HEXREX_OK;
}

/* ============================================================================
 * Phase 3 Ultra-Compact Kernel: HX2_V81 2-Bit (3.00 bpw) HMX/6xHVX MatMul & VTCM MoE
 *   - Hoists FP32->FP16 activation conversion & per-K-tile sum_x ONCE outside the N loop
 *   - Parallelizes HX2 weight tile unpack across all 6 HVX threads when kt_cnt >= 16
 * ============================================================================ */
typedef struct {
    const void *a_ptr;
    const uint16_t *x_hf_pre; /* Optional preconverted [M, K] FP16 */
    const float *sum_x_pre;   /* Optional precomputed [M, n_ktiles] sums */
    const hx2_v81_tile_t *w_hx2;
    float *c_fp32;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t n_ktiles;
    int is_f32;
} dsp_hx2_gemv_job_t;

static void dsp_hx2_gemv_worker(uint32_t nt_start, uint32_t nt_end, void *arg) {
    const dsp_hx2_gemv_job_t *j = (const dsp_hx2_gemv_job_t *)arg;
    const uint32_t N = j->N;
    const uint32_t K = j->K;
    const uint32_t n_ktiles = j->n_ktiles;
    uint16_t x_hf[32] __attribute__((aligned(64)));

    for (uint32_t m = 0u; m < j->M; ++m) {
        const uint16_t *x_pre_m = j->x_hf_pre ? (j->x_hf_pre + (size_t)m * K) : NULL;
        const float *s_pre_m = j->sum_x_pre ? (j->sum_x_pre + (size_t)m * n_ktiles) : NULL;
        for (uint32_t nt = nt_start; nt < nt_end; ++nt) {
            HVX_Vector v_acc = Q6_V_vzero();
            const hx2_v81_tile_t *trow = j->w_hx2 + (size_t)nt * n_ktiles;
            if (nt + 1u < nt_end) {
                hexrex_l2fetch_tile(trow + n_ktiles, n_ktiles * HX2_TILE_BYTES);
            }
            if (x_pre_m && s_pre_m) {
                for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                    v_acc = hexrex_hvx_gemv_hx2_tile_hf_precomp_sf(v_acc, x_pre_m + (kt << 5), s_pre_m[kt], &trow[kt]);
                }
            } else {
                for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                    if (j->is_f32) {
                        const float *af = (const float *)j->a_ptr + (size_t)m * K + (kt << 5);
                        hexrex_hvx_f32_to_fp16_row(x_hf, af, 32u);
                        float sx = hexrex_hvx_reduce_sum_sf_inline(hexrex_vloadu(af));
                        v_acc = hexrex_hvx_gemv_hx2_tile_hf_precomp_sf(v_acc, x_hf, sx, &trow[kt]);
                    } else {
                        const uint16_t *xk = (const uint16_t *)j->a_ptr + (size_t)m * K + (kt << 5);
                        v_acc = hexrex_hvx_gemv_hx2_tile_hf_sf(v_acc, xk, &trow[kt]);
                    }
                }
            }
            hexrex_vstoreu(j->c_fp32 + (size_t)m * N + (nt << 5), v_acc);
        }
    }
}

static inline void dsp_hx2_precomp_act_vtcm(const hexrex_vtcm_t *vtcm, const float *a_f32, uint32_t M, uint32_t K,
                                            const uint16_t **out_xhf, const float **out_sumx) {
    *out_xhf = NULL;
    *out_sumx = NULL;
    const uint32_t n_ktiles = K >> 5;
    const uint64_t xhf_bytes = ((uint64_t)M * K * sizeof(uint16_t) + 127ull) & ~127ull;
    const uint64_t sum_bytes = ((uint64_t)M * n_ktiles * sizeof(float) + 127ull) & ~127ull;
    if (!vtcm || !vtcm->base || xhf_bytes + sum_bytes > VTCM_SIZE_ACT) return;
    uint16_t *xhf = (uint16_t *)hexrex_vtcm_act_ptr(vtcm);
    float *sumx = (float *)(hexrex_vtcm_act_ptr(vtcm) + xhf_bytes);
    for (uint32_t m = 0u; m < M; ++m) {
        const float *af = a_f32 + (size_t)m * K;
        hexrex_hvx_f32_to_fp16_row(xhf + (size_t)m * K, af, K);
        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            sumx[(size_t)m * n_ktiles + kt] = hexrex_hvx_reduce_sum_sf_inline(hexrex_vloadu(af + (kt << 5)));
        }
    }
    *out_xhf = xhf;
    *out_sumx = sumx;
}

typedef struct {
    uint8_t *wslot;
    const hx2_v81_tile_t *trow;
} dsp_unpack_hx2_job_t;

static void dsp_unpack_hx2_worker(uint32_t k0, uint32_t k1, void *arg) {
    const dsp_unpack_hx2_job_t *j = (const dsp_unpack_hx2_job_t *)arg;
    for (uint32_t kti = k0; kti < k1; ++kti) {
        hexrex_hvx_unpack_hx2_tile_to_hmx_fp16(j->wslot + (size_t)kti * 2048u, &j->trow[kti]);
    }
}

static inline void dsp_unpack_hx2_strip_parallel(uint8_t *wslot, const hx2_v81_tile_t *trow, uint32_t kt_cnt) {
    if (kt_cnt >= 16u && g_active_hvx_pool && g_active_hvx_pool->active_workers > 0u) {
        dsp_unpack_hx2_job_t ujob = {wslot, trow};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, kt_cnt, 4u, dsp_unpack_hx2_worker, &ujob);
    } else {
        for (uint32_t kti = 0u; kti < kt_cnt; ++kti) {
            hexrex_hvx_unpack_hx2_tile_to_hmx_fp16(wslot + (size_t)kti * 2048u, &trow[kti]);
        }
    }
}

int hexrex_v81_matmul_hx2_f32_hmx(const hexrex_vtcm_t *vtcm, const float *a_f32, const hx2_v81_tile_t *w_hx2,
                                  float *c_fp32, uint32_t M, uint32_t N, uint32_t K) {
    if (!a_f32 || !w_hx2 || !c_fp32 || (K & 31u) != 0u || (N & 31u) != 0u || K == 0u || N == 0u || M == 0u) {
        return HEXREX_ERR_INVALID;
    }
    const uint32_t n_ktiles = K >> 5;
    const uint32_t n_ntiles = N >> 5;
    if (M <= 2u || !g_hmx_enabled || !vtcm || !vtcm->base) {
        const uint16_t *x_hf_pre = NULL;
        const float *sum_x_pre = NULL;
        dsp_hx2_precomp_act_vtcm(vtcm, a_f32, M, K, &x_hf_pre, &sum_x_pre);
        dsp_hx2_gemv_job_t job = {a_f32, x_hf_pre, sum_x_pre, w_hx2, c_fp32, M, N, K, n_ktiles, 1};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, n_ntiles, 2u, dsp_hx2_gemv_worker, &job);
        return HEXREX_OK;
    }

    uint8_t *vtcm_bias = hexrex_vtcm_bias_ptr(vtcm);
    uint8_t *vtcm_act = hexrex_vtcm_act_ptr(vtcm);
    uint8_t *vtcm_wgt[2] = {hexrex_vtcm_wgt_a(vtcm), hexrex_vtcm_wgt_b(vtcm)};
    uint8_t *vtcm_out = hexrex_vtcm_out_ptr(vtcm);
    hexrex_hmx_init_identity_bias(vtcm_bias);

    const uint32_t max_k_tiles = VTCM_SIZE_WGT_SLOT / 2048u;
    const uint32_t chunk_kt = (n_ktiles < max_k_tiles) ? n_ktiles : max_k_tiles;

    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        const uint32_t m_valid = (M - m0 < 32u) ? (M - m0) : 32u;
        if (m_valid <= 2u) {
            const uint16_t *x_hf_pre = NULL;
            const float *sum_x_pre = NULL;
            dsp_hx2_precomp_act_vtcm(vtcm, a_f32 + (size_t)m0 * K, m_valid, K, &x_hf_pre, &sum_x_pre);
            dsp_hx2_gemv_job_t job = {a_f32 + (size_t)m0 * K,
                                      x_hf_pre,
                                      sum_x_pre,
                                      w_hx2,
                                      c_fp32 + (size_t)m0 * N,
                                      m_valid,
                                      N,
                                      K,
                                      n_ktiles,
                                      1};
            hexrex_dsp_pool_parallel_for(g_active_hvx_pool, n_ntiles, 2u, dsp_hx2_gemv_worker, &job);
            continue;
        }
        for (uint32_t kt0 = 0u; kt0 < n_ktiles; kt0 += chunk_kt) {
            const uint32_t kt_cnt = (n_ktiles - kt0 < chunk_kt) ? (n_ktiles - kt0) : chunk_kt;
            const uint32_t k_sub = kt_cnt << 5;
            const int accum = (kt0 > 0u) ? 1 : 0;
            hexrex_pack_act_f32_to_vtcm(vtcm_act, a_f32 + (size_t)m0 * K + (kt0 << 5), m_valid, k_sub, K);

            uint32_t bank = 0u;
            for (uint32_t nt = 0u; nt < n_ntiles; ++nt) {
                const hx2_v81_tile_t *trow = w_hx2 + (size_t)nt * n_ktiles + kt0;
                if (nt + 1u < n_ntiles) {
                    hexrex_l2fetch_tile(trow + n_ktiles, kt_cnt * HX2_TILE_BYTES);
                }
                uint8_t *wslot = vtcm_wgt[bank];
                dsp_unpack_hx2_strip_parallel(wslot, trow, kt_cnt);
                hexrex_hmx_mpy_fp16_32x32(vtcm_act, wslot, vtcm_out, vtcm_bias, kt_cnt);
                hexrex_accum_out_vtcm_to_f32(c_fp32 + (size_t)m0 * N + (nt << 5), vtcm_out, m_valid, N, accum);
                bank ^= 1u;
            }
        }
    }
    return HEXREX_OK;
}

int hexrex_v81_moe_vtcm_fused_expert_hx2(const hexrex_vtcm_t *vtcm, const float *x_in_f32,
                                         const hx2_v81_tile_t *w_gate_hx2, const hx2_v81_tile_t *w_up_hx2,
                                         const hx2_v81_tile_t *w_down_hx2, float router_weight, float *y_accum_f32,
                                         uint32_t H, uint32_t I) {
    if (!vtcm || !vtcm->base || !x_in_f32 || !w_gate_hx2 || !w_up_hx2 || !w_down_hx2 || !y_accum_f32 ||
        (H & 31u) != 0u || (I & 31u) != 0u || I > 4096u || H > 8192u) {
        return HEXREX_ERR_INVALID;
    }
    float *h1_vtcm = (float *)hexrex_vtcm_moe_ptr(vtcm);
    float *h3_vtcm = h1_vtcm + 4096u;
    float *y_vtcm = h3_vtcm + 4096u;
    hexrex_v81_matmul_hx2_f32_hmx(vtcm, x_in_f32, w_gate_hx2, h1_vtcm, 1u, I, H);
    hexrex_v81_matmul_hx2_f32_hmx(vtcm, x_in_f32, w_up_hx2, h3_vtcm, 1u, I, H);
    hexrex_hvx_swiglu_array_f32(h1_vtcm, h1_vtcm, h3_vtcm, I);
    hexrex_v81_matmul_hx2_f32_hmx(vtcm, h1_vtcm, w_down_hx2, y_vtcm, 1u, H, I);
    hexrex_hvx_scaled_add_f32(y_accum_f32, y_vtcm, router_weight, H);
    return HEXREX_OK;
}

/* ============================================================================
 * Phase 3 Batched HMX Prefill MoE Kernel (HEXREX_OP_MOE_BATCH_HMX)
 *   Executes one routed expert across ALL `M = desc->count` (1..32) tokens that
 *   selected it in a single prefill chunk:
 *     - Reads W_gate, W_up, W_down ONCE from LPDDR (or Arena Slot 2 UFS cache!)
 *     - Keeps x_pack, h1, h3, and y_pack 100% resident in 2 MiB VTCM_OFF_MOE
 *     - Runs HMX 32x32 systolic matmuls when M >= 3 (or 6x HVX GEMV for M <= 2)
 * ============================================================================ */
int hexrex_v81_moe_batch_hmx(const hexrex_vtcm_t *vtcm, const hexrex_moe_batch_desc_t *desc, const uint8_t *w_base,
                             uint8_t *a_base, uint32_t flags) {
    if (!vtcm || !vtcm->base || !desc || !w_base || !a_base) return HEXREX_ERR_INVALID;
    const uint32_t M = desc->count;
    const uint32_t H = desc->h_dim;
    const uint32_t I = desc->i_dim;
    if (M == 0u || M > 32u || H == 0u || I == 0u) return HEXREX_ERR_INVALID;

    const float *x_all = (const float *)(a_base + desc->x_all_off);
    float *y_all = (float *)(a_base + desc->y_all_off);
    const void *wg = w_base + desc->w_gate_off;
    const void *wu = w_base + desc->w_up_off;
    const void *wd = w_base + desc->w_down_off;

    if (M == 1u) {
        float *y_dst = y_all + (size_t)desc->tok_idx[0] * H;
        if (desc->zero_mask & 1u) memset(y_dst, 0, (size_t)H * sizeof(float));
        const float *x_src = x_all + (size_t)desc->tok_idx[0] * H;
        if (flags & HEXREX_FLAG_WGT_F32) {
            return hexrex_v81_moe_vtcm_fused_expert_f32(vtcm, x_src, (const float *)wg, (const float *)wu,
                                                        (const float *)wd, desc->weights[0], y_dst, H, I);
        }
        if (flags & HEXREX_FLAG_WGT_HX2) {
            return hexrex_v81_moe_vtcm_fused_expert_hx2(vtcm, x_src, (const hx2_v81_tile_t *)wg,
                                                        (const hx2_v81_tile_t *)wu, (const hx2_v81_tile_t *)wd,
                                                        desc->weights[0], y_dst, H, I);
        }
        return hexrex_v81_moe_vtcm_fused_expert(vtcm, x_src, (const hx4_v81_tile_t *)wg, (const hx4_v81_tile_t *)wu,
                                                (const hx4_v81_tile_t *)wd, desc->weights[0], y_dst, H, I);
    }

    /* Check VTCM_OFF_MOE (2 MiB) budget: x_pack/y_pack [M, H] + h1 [M, I] + h3 [M, I] */
    const uint64_t x_bytes = ((uint64_t)M * H * sizeof(float) + 127ull) & ~127ull;
    const uint64_t h_bytes = ((uint64_t)M * I * sizeof(float) + 127ull) & ~127ull;
    if (x_bytes + 2ull * h_bytes > VTCM_SIZE_MOE) return HEXREX_ERR_VTCM;

    uint8_t *moe_vtcm = hexrex_vtcm_moe_ptr(vtcm);
    float *xy_vtcm = (float *)moe_vtcm;
    float *h1_vtcm = (float *)(moe_vtcm + x_bytes);
    float *h3_vtcm = (float *)(moe_vtcm + x_bytes + h_bytes);

    /* 1. Gather all M token rows into contiguous VTCM x_pack */
    for (uint32_t r = 0u; r < M; ++r) {
        memcpy(xy_vtcm + (size_t)r * H, x_all + (size_t)desc->tok_idx[r] * H, (size_t)H * sizeof(float));
    }

    /* 2. Batched M-row HMX/6xHVX Gate & Up projections (weights loaded ONCE for all M tokens!) */
    int rc;
    if (flags & HEXREX_FLAG_WGT_F32) {
        rc = hexrex_v81_linear_f32_f32_hvx(xy_vtcm, (const float *)wg, h1_vtcm, M, I, H);
        if (rc == HEXREX_OK) rc = hexrex_v81_linear_f32_f32_hvx(xy_vtcm, (const float *)wu, h3_vtcm, M, I, H);
    } else if (flags & HEXREX_FLAG_WGT_HX2) {
        rc = hexrex_v81_matmul_hx2_f32_hmx(vtcm, xy_vtcm, (const hx2_v81_tile_t *)wg, h1_vtcm, M, I, H);
        if (rc == HEXREX_OK) {
            rc = hexrex_v81_matmul_hx2_f32_hmx(vtcm, xy_vtcm, (const hx2_v81_tile_t *)wu, h3_vtcm, M, I, H);
        }
    } else {
        rc = hexrex_v81_matmul_hx4_f32_hmx(vtcm, xy_vtcm, (const hx4_v81_tile_t *)wg, h1_vtcm, M, I, H);
        if (rc == HEXREX_OK) {
            rc = hexrex_v81_matmul_hx4_f32_hmx(vtcm, xy_vtcm, (const hx4_v81_tile_t *)wu, h3_vtcm, M, I, H);
        }
    }
    if (rc != HEXREX_OK) return rc;

    /* 3. Pure HVX SwiGLU in VTCM */
    const uint32_t total_i = M * I;
    const uint32_t i_vec = total_i & ~31u;
    if (i_vec > 0u) hexrex_hvx_swiglu_array_f32(h1_vtcm, h1_vtcm, h3_vtcm, i_vec);
    for (uint32_t i = i_vec; i < total_i; ++i) {
        h1_vtcm[i] = (h1_vtcm[i] / (1.0f + hexrex_dsp_expf(-h1_vtcm[i]))) * h3_vtcm[i];
    }

    /* 4. Batched M-row HMX/6xHVX Down projection -> reuses xy_vtcm in VTCM! */
    if (flags & HEXREX_FLAG_WGT_F32) {
        rc = hexrex_v81_linear_f32_f32_hvx(h1_vtcm, (const float *)wd, xy_vtcm, M, H, I);
    } else if (flags & HEXREX_FLAG_WGT_HX2) {
        rc = hexrex_v81_matmul_hx2_f32_hmx(vtcm, h1_vtcm, (const hx2_v81_tile_t *)wd, xy_vtcm, M, H, I);
    } else {
        rc = hexrex_v81_matmul_hx4_f32_hmx(vtcm, h1_vtcm, (const hx4_v81_tile_t *)wd, xy_vtcm, M, H, I);
    }
    if (rc != HEXREX_OK) return rc;

    /* 5. Weighted HVX scatter-accumulate directly into y_all[tok_idx[r]] */
    for (uint32_t r = 0u; r < M; ++r) {
        float *y_dst = y_all + (size_t)desc->tok_idx[r] * H;
        if ((desc->zero_mask >> r) & 1u) memset(y_dst, 0, (size_t)H * sizeof(float));
        hexrex_hvx_scaled_add_f32(y_dst, xy_vtcm + (size_t)r * H, desc->weights[r], H);
    }
    return HEXREX_OK;
}

/* ============================================================================
 * NPU-Resident Fused LM Head + Top-K / Top-64 / Exact Streaming LSE (HEXREX_OP_LM_HEAD_TOPK_HVX)
 *   - Supports F16 (default), HX4_V81, HX2_V81, and F32 weights
 *   - TOPK_ONLY: 0 bytes of [M, V] logits ever written to LPDDR!
 *       * Fold8 128k x 2048: HMX + parallel VTCM slab reduction.
 *       * Other M < 8 or non-HMX: 6x HVX parallel disjoint vocab slices + 6-way merge
 *       * M >= 8 with HMX:  32-row HMX tiles + parallel HVX unpack + HVX vmax pre-filter!
 *   - HEXREX_FLAG_LM_TOPK64: outputs hexrex_topk64_row_t[M] (512B/row, K<=64)
 *   - HEXREX_FLAG_LM_OUT_LSE: streams exact log-sum-exp lse[m] into (float *)d_out!
 * ============================================================================ */
typedef struct {
    float max_v;
    float sum_e;
} dsp_lse_acc_t;

static inline void dsp_lse_init(dsp_lse_acc_t *a) {
    a->max_v = -1e30f;
    a->sum_e = 0.0f;
}

static inline void dsp_lse_update(dsp_lse_acc_t *a, float val) {
    if (a->sum_e == 0.0f) {
        a->max_v = val;
        a->sum_e = 1.0f;
    } else if (val > a->max_v) {
        float diff = a->max_v - val;
        a->sum_e = (diff > -20.0f) ? (a->sum_e * hexrex_dsp_expf(diff) + 1.0f) : 1.0f;
        a->max_v = val;
    } else if (val > a->max_v - 20.0f) {
        a->sum_e += hexrex_dsp_expf(val - a->max_v);
    }
}

static inline void dsp_lse_merge(dsp_lse_acc_t *dst, const dsp_lse_acc_t *src) {
    if (src->sum_e == 0.0f) return;
    if (dst->sum_e == 0.0f) {
        *dst = *src;
        return;
    }
    if (src->max_v > dst->max_v) {
        float diff = dst->max_v - src->max_v;
        dst->sum_e = src->sum_e + ((diff > -20.0f) ? dst->sum_e * hexrex_dsp_expf(diff) : 0.0f);
        dst->max_v = src->max_v;
    } else {
        float diff = src->max_v - dst->max_v;
        if (diff > -20.0f) dst->sum_e += src->sum_e * hexrex_dsp_expf(diff);
    }
}

static inline float dsp_lse_finalize(const dsp_lse_acc_t *a) {
    return (a->sum_e > 0.0f) ? (a->max_v + hexrex_dsp_logf(a->sum_e)) : a->max_v;
}

static inline void topk_buf_init(int32_t *ids, float *vals, uint32_t cap) {
    for (uint32_t i = 0u; i < cap; ++i) {
        ids[i] = -1;
        vals[i] = -1e30f;
    }
}

static inline void topk_buf_insert(int32_t *ids, float *vals, uint32_t k_cnt, int32_t id, float val) {
    if (k_cnt == 1u) {
        if (val > vals[0] || (val == vals[0] && (ids[0] < 0 || id < ids[0]))) {
            vals[0] = val;
            ids[0] = id;
        }
        return;
    }
    const uint32_t last = k_cnt - 1u;
    if (val < vals[last] || (val == vals[last] && ids[last] >= 0 && id > ids[last])) {
        return;
    }
    uint32_t pos = last;
    while (pos > 0u) {
        float pv = vals[pos - 1u];
        int32_t pid = ids[pos - 1u];
        if (val > pv || (val == pv && (pid < 0 || id < pid))) {
            vals[pos] = pv;
            ids[pos] = pid;
            pos--;
        } else {
            break;
        }
    }
    vals[pos] = val;
    ids[pos] = id;
}

static inline void topk_buf_merge(int32_t *d_ids, float *d_vals, const int32_t *s_ids, const float *s_vals,
                                  uint32_t k_cnt) {
    for (uint32_t i = 0u; i < k_cnt; ++i) {
        if (s_ids[i] >= 0) topk_buf_insert(d_ids, d_vals, k_cnt, s_ids[i], s_vals[i]);
    }
}

static inline void topk_row_ptrs(void *base, uint32_t idx, int is_topk64, int32_t **out_ids, float **out_vals) {
    if (is_topk64) {
        hexrex_topk64_row_t *r = (hexrex_topk64_row_t *)base + idx;
        *out_ids = r->ids;
        *out_vals = r->vals;
    } else {
        hexrex_topk_row_t *r = (hexrex_topk_row_t *)base + idx;
        *out_ids = r->ids;
        *out_vals = r->vals;
    }
}

typedef struct {
    const float *x_f32;
    const uint16_t *x_hf_pre;
    const float *sum_x_pre;
    const void *w_ptr;
    void *local_rows;          /* hexrex_topk_row_t or hexrex_topk64_row_t [num_chunks * M_blk] */
    dsp_lse_acc_t *local_lse;  /* optional [num_chunks * M_blk] */
    uint32_t M_blk;
    uint32_t V;
    uint32_t K;
    uint32_t k_top;
    uint32_t num_chunks;
    uint32_t flags;
} dsp_lm_topk_slice_job_t;

static void dsp_lm_topk_slice_worker(uint32_t c_start, uint32_t c_end, void *arg) {
    const dsp_lm_topk_slice_job_t *j = (const dsp_lm_topk_slice_job_t *)arg;
    const uint32_t V = j->V;
    const uint32_t K = j->K;
    const uint32_t k_top = j->k_top;
    const uint32_t M_blk = j->M_blk;
    const uint32_t w_f32 = (j->flags & HEXREX_FLAG_WGT_F32) != 0u;
    const uint32_t w_hx4 = (j->flags & HEXREX_FLAG_WGT_HX4) != 0u;
    const uint32_t w_hx2 = (j->flags & HEXREX_FLAG_WGT_HX2) != 0u;
    const int is_topk64 = (j->flags & HEXREX_FLAG_LM_TOPK64) != 0u;
    const uint32_t row_cap = is_topk64 ? HEXREX_LM_TOPK64_MAX : HEXREX_LM_TOPK_MAX;
    const int want_lse = (j->local_lse != NULL);

    for (uint32_t c = c_start; c < c_end; ++c) {
        uint32_t v0, v1;
        if (w_hx4 || w_hx2) {
            const uint32_t n_ntiles = V >> 5;
            uint32_t nt0 = (uint32_t)(((uint64_t)c * n_ntiles) / j->num_chunks);
            uint32_t nt1 = (uint32_t)(((uint64_t)(c + 1u) * n_ntiles) / j->num_chunks);
            v0 = nt0 << 5;
            v1 = nt1 << 5;
        } else {
            v0 = (uint32_t)(((uint64_t)c * V) / j->num_chunks);
            v1 = (uint32_t)(((uint64_t)(c + 1u) * V) / j->num_chunks);
        }

        const uint32_t base_idx = c * M_blk;
        dsp_lse_acc_t *lse_c = want_lse ? (j->local_lse + base_idx) : NULL;
        for (uint32_t m = 0u; m < M_blk; ++m) {
            int32_t *ids;
            float *vals;
            topk_row_ptrs(j->local_rows, base_idx + m, is_topk64, &ids, &vals);
            topk_buf_init(ids, vals, row_cap);
            if (lse_c) dsp_lse_init(&lse_c[m]);
        }

        if (w_hx4 || w_hx2) {
            const uint32_t n_ktiles = K >> 5;
            float tile_out[32] __attribute__((aligned(128)));
            uint16_t x_hf[32] __attribute__((aligned(64)));
            for (uint32_t nt = (v0 >> 5); nt < (v1 >> 5); ++nt) {
                if (w_hx4) {
                    const hx4_v81_tile_t *trow = (const hx4_v81_tile_t *)j->w_ptr + (size_t)nt * n_ktiles;
                    if (nt + 1u < (v1 >> 5)) hexrex_l2fetch_tile(trow + n_ktiles, n_ktiles * HX4_TILE_BYTES);
                    for (uint32_t m = 0u; m < M_blk; ++m) {
                        const float *xm = j->x_f32 + (size_t)m * K;
                        HVX_Vector v_acc = Q6_V_vzero();
                        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                            v_acc = hexrex_hvx_gemv_hx4_tile_sf(v_acc, xm + (kt << 5), &trow[kt]);
                        }
                        int32_t *ids;
                        float *vals;
                        topk_row_ptrs(j->local_rows, base_idx + m, is_topk64, &ids, &vals);
                        float tmax = hexrex_hvx_reduce_max_sf_inline(v_acc);
                        const int do_topk = (tmax >= vals[k_top - 1u]);
                        const int do_lse = (lse_c != NULL) && (lse_c[m].sum_e == 0.0f || tmax > lse_c[m].max_v - 20.0f);
                        if (do_topk || do_lse) {
                            *(HVX_Vector *)tile_out = v_acc;
                            for (uint32_t i = 0u; i < 32u; ++i) {
                                float v = tile_out[i];
                                if (do_topk) topk_buf_insert(ids, vals, k_top, (int32_t)((nt << 5) + i), v);
                                if (do_lse) dsp_lse_update(&lse_c[m], v);
                            }
                        }
                    }
                } else {
                    const hx2_v81_tile_t *trow = (const hx2_v81_tile_t *)j->w_ptr + (size_t)nt * n_ktiles;
                    if (nt + 1u < (v1 >> 5)) hexrex_l2fetch_tile(trow + n_ktiles, n_ktiles * HX2_TILE_BYTES);
                    for (uint32_t m = 0u; m < M_blk; ++m) {
                        HVX_Vector v_acc = Q6_V_vzero();
                        if (j->x_hf_pre && j->sum_x_pre) {
                            const uint16_t *xpm = j->x_hf_pre + (size_t)m * K;
                            const float *spm = j->sum_x_pre + (size_t)m * n_ktiles;
                            for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                                v_acc =
                                    hexrex_hvx_gemv_hx2_tile_hf_precomp_sf(v_acc, xpm + (kt << 5), spm[kt], &trow[kt]);
                            }
                        } else {
                            const float *xm = j->x_f32 + (size_t)m * K;
                            for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                                hexrex_hvx_f32_to_fp16_row(x_hf, xm + (kt << 5), 32u);
                                float sx = hexrex_hvx_reduce_sum_sf_inline(hexrex_vloadu(xm + (kt << 5)));
                                v_acc = hexrex_hvx_gemv_hx2_tile_hf_precomp_sf(v_acc, x_hf, sx, &trow[kt]);
                            }
                        }
                        int32_t *ids;
                        float *vals;
                        topk_row_ptrs(j->local_rows, base_idx + m, is_topk64, &ids, &vals);
                        float tmax = hexrex_hvx_reduce_max_sf_inline(v_acc);
                        const int do_topk = (tmax >= vals[k_top - 1u]);
                        const int do_lse = (lse_c != NULL) && (lse_c[m].sum_e == 0.0f || tmax > lse_c[m].max_v - 20.0f);
                        if (do_topk || do_lse) {
                            *(HVX_Vector *)tile_out = v_acc;
                            for (uint32_t i = 0u; i < 32u; ++i) {
                                float v = tile_out[i];
                                if (do_topk) topk_buf_insert(ids, vals, k_top, (int32_t)((nt << 5) + i), v);
                                if (do_lse) dsp_lse_update(&lse_c[m], v);
                            }
                        }
                    }
                }
            }
        } else if (w_f32) {
            const float *wf = (const float *)j->w_ptr;
            for (uint32_t v = v0; v < v1; ++v) {
                const float *wrow = wf + (size_t)v * K;
                if (v + 1u < v1) hexrex_l2fetch_tile(wrow + K, K * (uint32_t)sizeof(float));
                for (uint32_t m = 0u; m < M_blk; ++m) {
                    float s = hexrex_hvx_dot_f32_f32(j->x_f32 + (size_t)m * K, wrow, K);
                    int32_t *ids;
                    float *vals;
                    topk_row_ptrs(j->local_rows, base_idx + m, is_topk64, &ids, &vals);
                    topk_buf_insert(ids, vals, k_top, (int32_t)v, s);
                    if (lse_c) dsp_lse_update(&lse_c[m], s);
                }
            }
        } else {
            const uint16_t *w16 = (const uint16_t *)j->w_ptr;
            for (uint32_t v = v0; v < v1; ++v) {
                const uint16_t *wrow = w16 + (size_t)v * K;
                if (v + 1u < v1) hexrex_l2fetch_tile(wrow + K, K * (uint32_t)sizeof(uint16_t));
                for (uint32_t m = 0u; m < M_blk; ++m) {
                    float s = hexrex_hvx_dot_f32_f16(j->x_f32 + (size_t)m * K, wrow, K);
                    int32_t *ids;
                    float *vals;
                    topk_row_ptrs(j->local_rows, base_idx + m, is_topk64, &ids, &vals);
                    topk_buf_insert(ids, vals, k_top, (int32_t)v, s);
                    if (lse_c) dsp_lse_update(&lse_c[m], s);
                }
            }
        }
    }
}

static void lm_head_topk_hvx_rows(const hexrex_vtcm_t *vtcm, const float *x_f32, const void *w_ptr, void *topk_out,
                                  float *lse_out, uint32_t M, uint32_t V, uint32_t K, uint32_t k_top, uint32_t flags) {
    const int is_topk64 = (flags & HEXREX_FLAG_LM_TOPK64) != 0u;
    const uint32_t row_cap = is_topk64 ? HEXREX_LM_TOPK64_MAX : HEXREX_LM_TOPK_MAX;
    const uint32_t max_blk = is_topk64 ? 1u : 4u; /* Bounds stack scratch <= 3 KiB! */
    union {
        hexrex_topk_row_t r16[6u * 4u];
        hexrex_topk64_row_t r64[6u * 1u];
    } local __attribute__((aligned(128)));
    dsp_lse_acc_t local_lse[6u * 4u];
    const uint32_t num_chunks = (V >= 192u) ? 6u : 1u;

    for (uint32_t m0 = 0u; m0 < M; m0 += max_blk) {
        const uint32_t m_blk = (M - m0 < max_blk) ? (M - m0) : max_blk;
        const uint16_t *x_hf_pre = NULL;
        const float *sum_x_pre = NULL;
        if ((flags & HEXREX_FLAG_WGT_HX2) != 0u) {
            dsp_hx2_precomp_act_vtcm(vtcm, x_f32 + (size_t)m0 * K, m_blk, K, &x_hf_pre, &sum_x_pre);
        }
        dsp_lm_topk_slice_job_t job = {x_f32 + (size_t)m0 * K,
                                       x_hf_pre,
                                       sum_x_pre,
                                       w_ptr,
                                       (void *)&local,
                                       lse_out ? local_lse : NULL,
                                       m_blk,
                                       V,
                                       K,
                                       k_top,
                                       num_chunks,
                                       flags};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, num_chunks, 1u, dsp_lm_topk_slice_worker, &job);
        for (uint32_t m = 0u; m < m_blk; ++m) {
            int32_t *d_ids;
            float *d_vals;
            topk_row_ptrs(topk_out, m0 + m, is_topk64, &d_ids, &d_vals);
            topk_buf_init(d_ids, d_vals, row_cap);
            dsp_lse_acc_t acc;
            dsp_lse_init(&acc);
            for (uint32_t c = 0u; c < num_chunks; ++c) {
                int32_t *s_ids;
                float *s_vals;
                topk_row_ptrs((void *)&local, c * m_blk + m, is_topk64, &s_ids, &s_vals);
                topk_buf_merge(d_ids, d_vals, s_ids, s_vals, k_top);
                if (lse_out) dsp_lse_merge(&acc, &local_lse[c * m_blk + m]);
            }
            if (lse_out) lse_out[m0 + m] = dsp_lse_finalize(&acc);
        }
    }
}

/* Size a single slab to fit 2 MiB of VTCM. With 16 rows we can
 * reduce 32,768 logits per row before synchronizing the HVX workers.
 * The last slab may be as small as one 32-token block. */
#define LM_SLAB 8192u
_Static_assert(LM_SLAB * 64u * sizeof(float) <= VTCM_SIZE_MOE, "LM slab exceeds VTCM scratch");
typedef struct {
    uint32_t stride;
    const float *rows;
    void *out;
    dsp_lse_acc_t *lse;
    uint32_t first, width, k;
    int wide;
} lm_slab_job_t;

static void lm_slab_reduce(uint32_t begin, uint32_t end, void *arg) {
    const lm_slab_job_t *j = arg;
    for (uint32_t m = begin; m < end; ++m) {
        int32_t *ids;
        float *vals;
        topk_row_ptrs(j->out, m, j->wide, &ids, &vals);
        const float *row = j->rows + m * j->stride;
        /* Greedy verification. Reduce the slab once, preserving the lowest
         * token ID on ties both across lanes and across earlier slabs. */
        if (j->k == 1u && !j->lse) {
            HVX_Vector best = hexrex_hvx_splat_f32(vals[0]);
            HVX_Vector offset = Q6_V_vzero();
            for (uint32_t v = 0; v < j->width; v += 32u) {
                HVX_Vector x = *(const HVX_Vector *)(row + v);
                HVX_VectorPred take = Q6_Q_vcmp_gt_VsfVsf(x, best);
                best = Q6_V_vmux_QVV(take, x, best);
                offset = Q6_V_vmux_QVV(take, Q6_V_vsplat_R(v), offset);
            }
            float max = hexrex_hvx_reduce_max_sf_inline(best);
            if (max > vals[0]) {
                union {
                    HVX_Vector v;
                    uint32_t u[32];
                    float f[32];
                } values = {best}, indices = {offset};
                uint32_t id = j->width;
                for (uint32_t i = 0; i < 32u; ++i)
                    if (values.f[i] == max && indices.u[i] + i < id) id = indices.u[i] + i;
                vals[0] = max;
                ids[0] = j->first + id;
            }
            continue;
        }
        for (uint32_t v = 0; v < j->width; v += 32u) {
            HVX_Vector x = *(const HVX_Vector *)(row + v);
            if (hexrex_hvx_reduce_max_sf_inline(x) > vals[j->k - 1u]) {
                for (uint32_t i = v; i < v + 32u; ++i) topk_buf_insert(ids, vals, j->k, j->first + i, row[i]);
            }
        }
        if (j->lse) {
            dsp_lse_acc_t *a = j->lse + m;
            HVX_Vector sum = Q6_V_vzero();
            const HVX_Vector max = hexrex_hvx_splat_f32(vals[0]);
            for (uint32_t i = 0; i < j->width; i += 32u) {
                HVX_Vector x = Q6_Vsf_vsub_VsfVsf(*(const HVX_Vector *)(row + i), max);
                sum = Q6_Vsf_vadd_VsfVsf(sum, hvx_exp_neg(x, -20.0f));
            }
            dsp_lse_acc_t part = {vals[0], hexrex_hvx_reduce_sum_sf_inline(sum)};
            dsp_lse_merge(a, &part);
        }
    }
}

typedef struct {
    const fold8_top1_t *best;
    hexrex_topk_row_t *out;
    uint32_t rows;
} lm_top1_job_t;

/* Split the final row pairs and widen just the surviving lanes. Equal
 * scores in different lanes must still select the lowest token ID. */
static void lm_top1_reduce(uint32_t begin, uint32_t end, void *arg) {
    const lm_top1_job_t *j = arg;
    for (uint32_t p = begin; p < end; ++p) {
        HVX_VectorPair pair = Q6_Wqf32_vmpy_VhfVhf(j->best->score[p], Q6_V_vsplat_R(0x3c003c00));
        union {
            HVX_Vector v;
            uint16_t u[64];
        } tiles = {j->best->tile[p]};
        for (uint32_t i = 0; i < 2u; ++i) {
            uint32_t m = p * 2u + i;
            if (m >= j->rows) break;
            HVX_Vector x = Q6_Vsf_equals_Vqf32(i ? Q6_V_hi_W(pair) : Q6_V_lo_W(pair));
            float max = hexrex_hvx_reduce_max_sf_inline(x);
            if (max > j->out[m].vals[0]) {
                union {
                    HVX_Vector v;
                    float f[32];
                } data = {x};
                uint32_t id = UINT32_MAX;
                for (uint32_t k = 0; k < 32u; ++k) {
                    uint32_t pos = tiles.u[2u * k + i] * 32u + k;
                    if (data.f[k] == max && pos < id) id = pos;
                }
                j->out[m].vals[0] = max;
                j->out[m].ids[0] = id;
            }
        }
    }
}

static void lm_fold8(const hexrex_vtcm_t *vtcm, const float *x, const void *w, void *out, float *lse, uint32_t M,
                     uint32_t vocab, uint32_t k, int wide, int hx4) {
    float *slab = (float *)hexrex_vtcm_moe_ptr(vtcm);
    const uint32_t stride = M <= 16u ? 4u * LM_SLAB : M <= 32u ? 2u * LM_SLAB : LM_SLAB;
    dsp_lse_acc_t acc[64];
    for (uint32_t m = 0; m < M; ++m) {
        int32_t *ids;
        float *vals;
        topk_row_ptrs(out, m, wide, &ids, &vals);
        topk_buf_init(ids, vals, wide ? HEXREX_LM_TOPK64_MAX : HEXREX_LM_TOPK_MAX);
        dsp_lse_init(&acc[m]);
    }
    if (hx4 && !wide && !lse && k == 1u && M <= 32u) {
        fold8_top1_t *best = (fold8_top1_t *)slab;
        uint32_t pairs = (M + 1u) / 2u;
        for (uint32_t p = 0; p < pairs; ++p) {
            best->score[p] = Q6_Vh_vsplat_R(0xfc00); /* -infinity */
            best->tile[p] = Q6_V_vzero();
        }
        uint32_t threads = g_active_hvx_pool ? g_active_hvx_pool->active_workers + 1u : 1u;
        fold8_product_job_t job = {.vtcm = vtcm,
                                   .x = x,
                                   .w = w,
                                   .top1 = best,
                                   .rows = M,
                                   .width = vocab,
                                   .kt = 64u,
                                   .threads = threads,
                                   .hx4 = 1,
                                   .lm_head = 1};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, threads, 1u, fold8_run, &job);
        lm_top1_job_t reduce = {best, out, M};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, pairs, 1u, lm_top1_reduce, &reduce);
        return;
    }
    for (uint32_t n = 0; n < vocab; n += stride) {
        const uint32_t width = vocab - n < stride ? vocab - n : stride;
        const void *p = (const uint8_t *)w + n * (hx4 ? 2u * HX4_TILE_BYTES : 4096u);
        fold8_product(vtcm, n == 0u ? x : NULL, p, slab, M, width, stride, 64u, hx4, 1);
        lm_slab_job_t job = {stride, slab, out, lse ? acc : NULL, n, width, k, wide};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, M, 1u, lm_slab_reduce, &job);
    }
    if (lse) {
        for (uint32_t m = 0; m < M; ++m) lse[m] = dsp_lse_finalize(&acc[m]);
    }
}

int hexrex_v81_lm_head_topk_hvx(const hexrex_vtcm_t *vtcm, const float *x_f32, const void *w_ptr, void *c_out,
                                void *d_out, uint32_t M, uint32_t V, uint32_t K, uint32_t k_top, uint32_t flags) {
    if (!x_f32 || !w_ptr || !c_out || M == 0u || V == 0u || K == 0u) return HEXREX_ERR_INVALID;
    const int is_topk64 = (flags & HEXREX_FLAG_LM_TOPK64) != 0u;
    const uint32_t max_k = is_topk64 ? HEXREX_LM_TOPK64_MAX : HEXREX_LM_TOPK_MAX;
    if (k_top == 0u) k_top = 1u;
    if (k_top > max_k) k_top = max_k;

    const int topk_only = (flags & HEXREX_FLAG_LM_TOPK_ONLY) != 0u;
    const int dual_out = (flags & HEXREX_FLAG_LM_DUAL_OUT) != 0u;
    const int want_lse = (flags & HEXREX_FLAG_LM_OUT_LSE) != 0u;
    const int w_f32 = (flags & HEXREX_FLAG_WGT_F32) != 0u;
    const int w_hx4 = (flags & HEXREX_FLAG_WGT_HX4) != 0u;
    const int w_hx2 = (flags & HEXREX_FLAG_WGT_HX2) != 0u;
    if ((w_hx4 || w_hx2) && ((V & 31u) != 0u || (K & 31u) != 0u)) return HEXREX_ERR_INVALID;

    if (topk_only) {
        float *lse_out = want_lse ? (float *)d_out : NULL;
        if (vtcm && vtcm->base && g_hmx_enabled && K == 2048u && V <= 128000u && (V & 31u) == 0u && M <= 64u &&
            !w_hx2 && !w_f32) {
            lm_fold8(vtcm, x_f32, w_ptr, c_out, lse_out, M, V, k_top, is_topk64, w_hx4);
            return HEXREX_OK;
        }

        /* HMX threshold raised to M >= 8u so small-M (1..7) uses 6x HVX parallel GEMV with 0 unpack overhead! */
        const int can_hmx = (vtcm && vtcm->base && g_hmx_enabled && M >= 8u && !w_f32 && (K & 31u) == 0u);
        if (!can_hmx) {
            lm_head_topk_hvx_rows(vtcm, x_f32, w_ptr, c_out, lse_out, M, V, K, k_top, flags);
            return HEXREX_OK;
        }

        /* HMX 32x32 zero-logits-DRAM Top-K + optional exact streaming LSE through 4 KB VTCM strip! */
        uint8_t *vtcm_bias = hexrex_vtcm_bias_ptr(vtcm);
        uint8_t *vtcm_act = hexrex_vtcm_act_ptr(vtcm);
        uint8_t *vtcm_wgt[2] = {hexrex_vtcm_wgt_a(vtcm), hexrex_vtcm_wgt_b(vtcm)};
        uint8_t *vtcm_out = hexrex_vtcm_out_ptr(vtcm);
        float *strip = (float *)hexrex_vtcm_moe_ptr(vtcm); /* 32 x 32 floats = 4 KiB in VTCM */
        hexrex_hmx_init_identity_bias(vtcm_bias);

        const uint32_t n_ktiles = K >> 5;
        const uint32_t max_k_tiles = VTCM_SIZE_WGT_SLOT / 2048u;
        const uint32_t chunk_kt = (n_ktiles < max_k_tiles) ? n_ktiles : max_k_tiles;
        dsp_lse_acc_t lse_acc[32];

        for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
            const uint32_t m_valid = (M - m0 < 32u) ? (M - m0) : 32u;
            if (m_valid < 8u) {
                uint8_t *c_sub = (uint8_t *)c_out +
                                 (size_t)m0 * (is_topk64 ? sizeof(hexrex_topk64_row_t) : sizeof(hexrex_topk_row_t));
                lm_head_topk_hvx_rows(vtcm, x_f32 + (size_t)m0 * K, w_ptr, c_sub, lse_out ? (lse_out + m0) : NULL,
                                      m_valid, V, K, k_top, flags);
                continue;
            }
            for (uint32_t m = 0u; m < m_valid; ++m) {
                int32_t *ids;
                float *vals;
                topk_row_ptrs(c_out, m0 + m, is_topk64, &ids, &vals);
                topk_buf_init(ids, vals, max_k);
                if (lse_out) dsp_lse_init(&lse_acc[m]);
            }

            uint32_t bank = 0u;
            for (uint32_t n0 = 0u; n0 < V; n0 += 32u) {
                const uint32_t n_valid = (V - n0 < 32u) ? (V - n0) : 32u;
                for (uint32_t kt0 = 0u; kt0 < n_ktiles; kt0 += chunk_kt) {
                    const uint32_t kt_cnt = (n_ktiles - kt0 < chunk_kt) ? (n_ktiles - kt0) : chunk_kt;
                    const uint32_t k_sub = kt_cnt << 5;
                    const int accum = (kt0 > 0u) ? 1 : 0;
                    if (n0 == 0u || chunk_kt < n_ktiles) {
                        hexrex_pack_act_f32_to_vtcm(vtcm_act, x_f32 + (size_t)m0 * K + (kt0 << 5), m_valid, k_sub, K);
                    }
                    uint8_t *wslot = vtcm_wgt[bank];
                    if (w_hx4) {
                        const hx4_v81_tile_t *trow = (const hx4_v81_tile_t *)w_ptr + (size_t)(n0 >> 5) * n_ktiles + kt0;
                        if (n0 + 32u < V) hexrex_l2fetch_tile(trow + n_ktiles, kt_cnt * HX4_TILE_BYTES);
                        dsp_unpack_hx4_strip_parallel(wslot, trow, kt_cnt);
                    } else if (w_hx2) {
                        const hx2_v81_tile_t *trow = (const hx2_v81_tile_t *)w_ptr + (size_t)(n0 >> 5) * n_ktiles + kt0;
                        if (n0 + 32u < V) hexrex_l2fetch_tile(trow + n_ktiles, kt_cnt * HX2_TILE_BYTES);
                        dsp_unpack_hx2_strip_parallel(wslot, trow, kt_cnt);
                    } else {
                        const uint16_t *w16 = (const uint16_t *)w_ptr;
                        if (n0 + 32u < V) {
                            hexrex_l2fetch_tile(w16 + (size_t)(n0 + 32u) * K + (kt0 << 5), k_sub * sizeof(uint16_t));
                        }
                        dsp_pack_f16_wgt_strip_parallel(wslot, w16 + (size_t)n0 * K + (kt0 << 5), n_valid, kt_cnt, K);
                    }
                    hexrex_hmx_mpy_fp16_32x32(vtcm_act, wslot, vtcm_out, vtcm_bias, kt_cnt);
                    hexrex_accum_out_vtcm_to_f32_nvalid(strip, vtcm_out, m_valid, n_valid, 32u, accum);
                    bank ^= 1u;
                }
                for (uint32_t m = 0u; m < m_valid; ++m) {
                    const float *srow = strip + (size_t)m * 32u;
                    int32_t *ids;
                    float *vals;
                    topk_row_ptrs(c_out, m0 + m, is_topk64, &ids, &vals);
                    /* Fast 6-cycle HVX vmax pre-filter skips scalar insert & expf on >99% of vocab tiles! */
                    float tmax = (n_valid == 32u) ? hexrex_hvx_reduce_max_sf_inline(*(const HVX_Vector *)srow) : 1e30f;
                    const int do_topk = (tmax >= vals[k_top - 1u]);
                    const int do_lse =
                        (lse_out != NULL) && (lse_acc[m].sum_e == 0.0f || tmax > lse_acc[m].max_v - 20.0f);
                    if (do_topk || do_lse) {
                        for (uint32_t n = 0u; n < n_valid; ++n) {
                            float v = srow[n];
                            if (do_topk) topk_buf_insert(ids, vals, k_top, (int32_t)(n0 + n), v);
                            if (do_lse) dsp_lse_update(&lse_acc[m], v);
                        }
                    }
                }
            }
            if (lse_out) {
                for (uint32_t m = 0u; m < m_valid; ++m) lse_out[m0 + m] = dsp_lse_finalize(&lse_acc[m]);
            }
        }
        return HEXREX_OK;
    }

    /* Full-logits output mode */
    float *logits_out = (float *)c_out;
    int rc;
    if (w_hx4) {
        rc = hexrex_v81_matmul_hx4_f32_hmx(vtcm, x_f32, (const hx4_v81_tile_t *)w_ptr, logits_out, M, V, K);
    } else if (w_hx2) {
        rc = hexrex_v81_matmul_hx2_f32_hmx(vtcm, x_f32, (const hx2_v81_tile_t *)w_ptr, logits_out, M, V, K);
    } else if (w_f32) {
        rc = hexrex_v81_linear_f32_f32_hvx(x_f32, (const float *)w_ptr, logits_out, M, V, K);
    } else {
        rc = hexrex_v81_linear_f16_f32_hmx(vtcm, x_f32, (const uint16_t *)w_ptr, logits_out, M, V, K);
    }
    if (rc != HEXREX_OK) return rc;

    if (dual_out && d_out) {
        for (uint32_t m = 0u; m < M; ++m) {
            int32_t *ids;
            float *vals;
            topk_row_ptrs(d_out, m, is_topk64, &ids, &vals);
            topk_buf_init(ids, vals, max_k);
            const float *lrow = logits_out + (size_t)m * V;
            for (uint32_t v = 0u; v < V; ++v) topk_buf_insert(ids, vals, k_top, (int32_t)v, lrow[v]);
        }
    } else if (want_lse && d_out) {
        float *lse_out = (float *)d_out;
        for (uint32_t m = 0u; m < M; ++m) {
            dsp_lse_acc_t acc;
            dsp_lse_init(&acc);
            const float *lrow = logits_out + (size_t)m * V;
            for (uint32_t v = 0u; v < V; ++v) dsp_lse_update(&acc, lrow[v]);
            lse_out[m] = dsp_lse_finalize(&acc);
        }
    }
    return HEXREX_OK;
}

#endif /* __hexagon__ */
