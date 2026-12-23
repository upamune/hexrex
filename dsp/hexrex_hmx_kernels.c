/*
 * hexrex_hmx_kernels.c — Hyper-Tuned Bare-Metal Hexagon v81 Compute Kernels
 * executing inside 8 MiB VTCM using HMX (32x32 systolic) + Pure HVX-128B:
 *
 *   - Phase 0: Tiled FP16 HMX matmul with HVX vshuff/vdeal crouton packing
 *   - Phase 1/2: HX4_V81 M=1..2 pure-HVX FP16-GEMV (16 vmpy/tile, 0 scalar loops)
 *                & M>=3 double-buffered VTCM unpack + HMX + direct crouton->FP32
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

static int matmul_hx4_impl(const hexrex_vtcm_t *vtcm, const void *a_ptr, int is_f32, const hx4_v81_tile_t *w_hx4,
                           float *c_fp32, uint32_t M, uint32_t N, uint32_t K) {
    if ((K & 31u) != 0u || (N & 31u) != 0u || K == 0u || N == 0u || M == 0u) {
        return HEXREX_ERR_INVALID;
    }
    const uint32_t n_ktiles = K >> 5;
    const uint32_t n_ntiles = N >> 5;

    if (M <= 2u || !g_hmx_enabled || !vtcm || !vtcm->base) {
        dsp_hx4_gemv_job_t job = {a_ptr, w_hx4, c_fp32, M, N, K, n_ktiles, is_f32};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, n_ntiles, 2u, dsp_hx4_gemv_worker, &job);
        return HEXREX_OK;
    }

    /* HMX path for prefill & DFlash2 tree verification (M >= 3) with 6x HVX tail dispatch! */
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
            for (uint32_t nt = 0; nt < n_ntiles; ++nt) {
                const hx4_v81_tile_t *trow = w_hx4 + (size_t)nt * n_ktiles + kt0;
                if (nt + 1u < n_ntiles) {
                    hexrex_l2fetch_tile(trow + n_ktiles, kt_cnt * HX4_TILE_BYTES);
                }
                uint8_t *wslot = vtcm_wgt[bank];
                for (uint32_t kti = 0; kti < kt_cnt; ++kti) {
                    hexrex_hvx_unpack_hx4_tile_to_hmx_fp16(wslot + (size_t)kti * 2048u, &trow[kti]);
                }
                hexrex_hmx_mpy_fp16_32x32(vtcm_act, wslot, vtcm_out, vtcm_bias, kt_cnt);
                hexrex_accum_out_vtcm_to_f32(c_fp32 + (size_t)m0 * N + (nt << 5), vtcm_out, m_valid, N, accum);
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

/* HMX 32x32 FP16 Linear for Prefill / DFlash2 Tree Verify (M >= 4, K % 32 == 0):
 * Accelerates LFM3 conv.out_proj, k_proj, v_proj & lm_head using HMX systolic unit!
 * Routes M < 4 and M % 32 <= 2 tail rows (e.g. M=33 row 32) straight to 6x HVX-128B! */
int hexrex_v81_linear_f16_f32_hmx(const hexrex_vtcm_t *vtcm, const float *x_f32, const uint16_t *w_f16, float *y_f32,
                                  uint32_t M, uint32_t N, uint32_t K) {
    if (!x_f32 || !w_f16 || !y_f32 || M == 0u || N == 0u || K == 0u) return HEXREX_ERR_INVALID;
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
                hexrex_pack_wgt_nk_fp16_to_vtcm(wslot, w_sub, n_valid, k_sub, K);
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
 * Phase 3 Kernel: VTCM-Resident Fused Pure-HVX + HMX Chunk-32 Gated DeltaNet (D=128)
 *
 * Razor-sharp fusion:
 *   1. Stages all temporary rows & K^T in VTCM scratch (zero stack arrays!)
 *   2. Computes intra-chunk Q*K^T [32, 32] on HMX in 1 dispatch
 *   3. Fuses step t's (S += k_t*delta_t^T, out_t = S^T*q_t) WITH step (t+1)'s
 *      (S *= g_{t+1}, pred_{t+1} = S^T*k_{t+1}), AND fuses initial DRAM->VTCM
 *      load into step 0 and final VTCM->DRAM writeback into step 31:
 *      -> Cuts 66 full sweeps of 64 KB state S down to 33 sweeps (~2x faster!)
 * ============================================================================ */
static inline void hvx_convert_fp16_128_to_f32(const uint16_t *restrict src, float *restrict dst) {
    const HVX_Vector v_one_hf = Q6_V_vsplat_R(0x3C003C00);
    for (uint32_t c = 0; c < 2u; ++c) {
        HVX_Vector vh = hexrex_vloadu(src + c * 64u);
        HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(vh, v_one_hf);
        HVX_Vector v_ev = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
        HVX_Vector v_od = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
        HVX_VectorPair seq = Q6_W_vshuff_VVR(v_od, v_ev, -4);
        *(HVX_Vector *)(dst + c * 64u + 0u) = Q6_V_lo_W(seq);
        *(HVX_Vector *)(dst + c * 64u + 32u) = Q6_V_hi_W(seq);
    }
}

int hexrex_v81_gdn_hmx_chunk32(const hexrex_vtcm_t *vtcm, const uint16_t *q_fp16, const uint16_t *k_fp16,
                               const uint16_t *v_fp16, const float *decay_g, const float *beta, float *state_f32,
                               float *out_f32) {
    uint8_t *vtcm_bias = hexrex_vtcm_bias_ptr(vtcm);
    uint8_t *vtcm_act = hexrex_vtcm_act_ptr(vtcm);
    uint8_t *vtcm_wgt = hexrex_vtcm_wgt_a(vtcm);
    uint8_t *vtcm_out = hexrex_vtcm_out_ptr(vtcm);
    float *s_vtcm = (float *)hexrex_vtcm_state_ptr(vtcm); /* 64 KB state in VTCM */
    uint8_t *scratch = hexrex_vtcm_moe_ptr(vtcm);            /* 256 KB VTCM scratch */

    uint16_t *kt_buf = (uint16_t *)scratch;                     /* 8 KB: [128, 32] */
    float *k_all = (float *)(scratch + 8192u);              /* 16 KB: [32, 128] */
    float *q_all = (float *)(scratch + 24576u);             /* 16 KB: [32, 128] */
    float *v_all = (float *)(scratch + 40960u);             /* 16 KB: [32, 128] */

    hexrex_hmx_init_identity_bias(vtcm_bias);

    /* 1. HMX intra-chunk Q * K^T [32, 128] x [128, 32] -> [32, 32] */
    hexrex_pack_act_fp16_to_vtcm(vtcm_act, q_fp16, 32u, 128u, 128u);
    for (uint32_t t = 0; t < 32u; ++t) {
        const uint16_t *kr = k_fp16 + t * 128u;
        for (uint32_t d = 0; d < 128u; ++d) kt_buf[d * 32u + t] = kr[d];
    }
    hexrex_pack_wgt_kn_fp16_to_vtcm(vtcm_wgt, kt_buf, 128u, 32u, 32u);
    hexrex_hmx_mpy_fp16_32x32(vtcm_act, vtcm_wgt, vtcm_out, vtcm_bias, 4u);

    /* 2. Bulk-convert all 32 Q/K/V FP16 rows into VTCM FP32 ONCE */
    for (uint32_t t = 0; t < 32u; ++t) {
        hvx_convert_fp16_128_to_f32(k_fp16 + t * 128u, k_all + t * 128u);
        hvx_convert_fp16_128_to_f32(q_fp16 + t * 128u, q_all + t * 128u);
        hvx_convert_fp16_128_to_f32(v_fp16 + t * 128u, v_all + t * 128u);
    }

    /* 3A. Prologue (t=0): Fused DRAM->VTCM load + decay_g[0] + pred_0 = S^T * k_0 */
    HVX_Vector vp0 = Q6_V_vzero(), vp1 = Q6_V_vzero();
    HVX_Vector vp2 = Q6_V_vzero(), vp3 = Q6_V_vzero();
    {
        const HVX_Vector v_g0 = hexrex_hvx_splat_f32(decay_g[0]);
        const int32_t *k0i = (const int32_t *)k_all;
        for (uint32_t dk = 0; dk < 128u; ++dk) {
            const float *src = state_f32 + dk * 128u;
            HVX_Vector *dst = (HVX_Vector *)(s_vtcm + dk * 128u);
            HVX_Vector v_kd = Q6_V_vsplat_R(k0i[dk]);

            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hexrex_vloadu(src + 0u), v_g0));
            HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hexrex_vloadu(src + 32u), v_g0));
            HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hexrex_vloadu(src + 64u), v_g0));
            HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hexrex_vloadu(src + 96u), v_g0));
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
            dst[3] = s3;

            vp0 = Q6_Vqf32_vadd_Vqf32Vqf32(vp0, Q6_Vqf32_vmpy_VsfVsf(s0, v_kd));
            vp1 = Q6_Vqf32_vadd_Vqf32Vqf32(vp1, Q6_Vqf32_vmpy_VsfVsf(s1, v_kd));
            vp2 = Q6_Vqf32_vadd_Vqf32Vqf32(vp2, Q6_Vqf32_vmpy_VsfVsf(s2, v_kd));
            vp3 = Q6_Vqf32_vadd_Vqf32Vqf32(vp3, Q6_Vqf32_vmpy_VsfVsf(s3, v_kd));
        }
    }

    /* 3B. Main fused loop (t = 0..30): 1 VTCM sweep per step!
     *     Update S += k_t*delta_t^T, accumulate out_t = S^T*q_t,
     *     decay S *= g_{t+1}, store S to VTCM, and accumulate pred_{t+1} = S^T*k_{t+1}! */
    for (uint32_t t = 0; t < 31u; ++t) {
        const HVX_Vector v_bt = hexrex_hvx_splat_f32(beta[t]);
        const HVX_Vector v_gn = hexrex_hvx_splat_f32(decay_g[t + 1u]);
        const HVX_Vector *vv = (const HVX_Vector *)(v_all + t * 128u);
        HVX_Vector vd0 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(v_bt, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[0], Q6_Vsf_equals_Vqf32(vp0)))));
        HVX_Vector vd1 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(v_bt, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[1], Q6_Vsf_equals_Vqf32(vp1)))));
        HVX_Vector vd2 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(v_bt, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[2], Q6_Vsf_equals_Vqf32(vp2)))));
        HVX_Vector vd3 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(v_bt, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[3], Q6_Vsf_equals_Vqf32(vp3)))));

        const int32_t *ki = (const int32_t *)(k_all + t * 128u);
        const int32_t *qi = (const int32_t *)(q_all + t * 128u);
        const int32_t *kni = (const int32_t *)(k_all + (t + 1u) * 128u);

        HVX_Vector vo0 = Q6_V_vzero(), vo1 = Q6_V_vzero();
        HVX_Vector vo2 = Q6_V_vzero(), vo3 = Q6_V_vzero();
        vp0 = Q6_V_vzero();
        vp1 = Q6_V_vzero();
        vp2 = Q6_V_vzero();
        vp3 = Q6_V_vzero();

        for (uint32_t dk = 0; dk < 128u; ++dk) {
            HVX_Vector *srow = (HVX_Vector *)(s_vtcm + dk * 128u);
            HVX_Vector v_kd = Q6_V_vsplat_R(ki[dk]);
            HVX_Vector v_qd = Q6_V_vsplat_R(qi[dk]);
            HVX_Vector v_kn = Q6_V_vsplat_R(kni[dk]);

            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_kd, vd0), srow[0]));
            HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_kd, vd1), srow[1]));
            HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_kd, vd2), srow[2]));
            HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_kd, vd3), srow[3]));

            vo0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0, Q6_Vqf32_vmpy_VsfVsf(s0, v_qd));
            vo1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1, Q6_Vqf32_vmpy_VsfVsf(s1, v_qd));
            vo2 = Q6_Vqf32_vadd_Vqf32Vqf32(vo2, Q6_Vqf32_vmpy_VsfVsf(s2, v_qd));
            vo3 = Q6_Vqf32_vadd_Vqf32Vqf32(vo3, Q6_Vqf32_vmpy_VsfVsf(s3, v_qd));

            HVX_Vector n0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, v_gn));
            HVX_Vector n1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, v_gn));
            HVX_Vector n2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, v_gn));
            HVX_Vector n3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s3, v_gn));
            srow[0] = n0;
            srow[1] = n1;
            srow[2] = n2;
            srow[3] = n3;

            vp0 = Q6_Vqf32_vadd_Vqf32Vqf32(vp0, Q6_Vqf32_vmpy_VsfVsf(n0, v_kn));
            vp1 = Q6_Vqf32_vadd_Vqf32Vqf32(vp1, Q6_Vqf32_vmpy_VsfVsf(n1, v_kn));
            vp2 = Q6_Vqf32_vadd_Vqf32Vqf32(vp2, Q6_Vqf32_vmpy_VsfVsf(n2, v_kn));
            vp3 = Q6_Vqf32_vadd_Vqf32Vqf32(vp3, Q6_Vqf32_vmpy_VsfVsf(n3, v_kn));
        }

        float *orow = out_f32 + t * 128u;
        hexrex_vstoreu(orow + 0u, Q6_Vsf_equals_Vqf32(vo0));
        hexrex_vstoreu(orow + 32u, Q6_Vsf_equals_Vqf32(vo1));
        hexrex_vstoreu(orow + 64u, Q6_Vsf_equals_Vqf32(vo2));
        hexrex_vstoreu(orow + 96u, Q6_Vsf_equals_Vqf32(vo3));
    }

    /* 3C. Epilogue (t=31): Fused S += k_31*delta_31^T + out_31 + direct VTCM->DRAM writeback! */
    {
        const uint32_t t = 31u;
        const HVX_Vector v_bt = hexrex_hvx_splat_f32(beta[t]);
        const HVX_Vector *vv = (const HVX_Vector *)(v_all + t * 128u);
        HVX_Vector vd0 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(v_bt, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[0], Q6_Vsf_equals_Vqf32(vp0)))));
        HVX_Vector vd1 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(v_bt, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[1], Q6_Vsf_equals_Vqf32(vp1)))));
        HVX_Vector vd2 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(v_bt, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[2], Q6_Vsf_equals_Vqf32(vp2)))));
        HVX_Vector vd3 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(v_bt, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv[3], Q6_Vsf_equals_Vqf32(vp3)))));

        const int32_t *ki = (const int32_t *)(k_all + t * 128u);
        const int32_t *qi = (const int32_t *)(q_all + t * 128u);
        HVX_Vector vo0 = Q6_V_vzero(), vo1 = Q6_V_vzero();
        HVX_Vector vo2 = Q6_V_vzero(), vo3 = Q6_V_vzero();

        for (uint32_t dk = 0; dk < 128u; ++dk) {
            const HVX_Vector *srow = (const HVX_Vector *)(s_vtcm + dk * 128u);
            float *dst = state_f32 + dk * 128u;
            HVX_Vector v_kd = Q6_V_vsplat_R(ki[dk]);
            HVX_Vector v_qd = Q6_V_vsplat_R(qi[dk]);

            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_kd, vd0), srow[0]));
            HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_kd, vd1), srow[1]));
            HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_kd, vd2), srow[2]));
            HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_kd, vd3), srow[3]));

            hexrex_vstoreu(dst + 0u, s0);
            hexrex_vstoreu(dst + 32u, s1);
            hexrex_vstoreu(dst + 64u, s2);
            hexrex_vstoreu(dst + 96u, s3);

            vo0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0, Q6_Vqf32_vmpy_VsfVsf(s0, v_qd));
            vo1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1, Q6_Vqf32_vmpy_VsfVsf(s1, v_qd));
            vo2 = Q6_Vqf32_vadd_Vqf32Vqf32(vo2, Q6_Vqf32_vmpy_VsfVsf(s2, v_qd));
            vo3 = Q6_Vqf32_vadd_Vqf32Vqf32(vo3, Q6_Vqf32_vmpy_VsfVsf(s3, v_qd));
        }

        float *orow = out_f32 + t * 128u;
        hexrex_vstoreu(orow + 0u, Q6_Vsf_equals_Vqf32(vo0));
        hexrex_vstoreu(orow + 32u, Q6_Vsf_equals_Vqf32(vo1));
        hexrex_vstoreu(orow + 64u, Q6_Vsf_equals_Vqf32(vo2));
        hexrex_vstoreu(orow + 96u, Q6_Vsf_equals_Vqf32(vo3));
    }
    return HEXREX_OK;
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
    hexrex_dsp_pool_parallel_for(g_active_hvx_pool, N, 16u, dsp_linear_f32_worker, &job);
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
                                          uint32_t head_dim, int interleaved) {
    const uint32_t half = head_dim >> 1;
    if (interleaved) {
        for (uint32_t i = 0u; i < half; ++i) {
            float x0 = v[2u * i + 0u];
            float x1 = v[2u * i + 1u];
            v[2u * i + 0u] = x0 * rc[i] - x1 * rs[i];
            v[2u * i + 1u] = x1 * rc[i] + x0 * rs[i];
        }
    } else {
        for (uint32_t i = 0u; i < half; ++i) {
            float x0 = v[i];
            float x1 = v[i + half];
            v[i] = x0 * rc[i] - x1 * rs[i];
            v[i + half] = x1 * rc[i] + x0 * rs[i];
        }
    }
}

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
} dsp_gqa_job_t;

static void dsp_gqa_head_worker(uint32_t idx_start, uint32_t idx_end, void *arg) {
    const dsp_gqa_job_t *j = (const dsp_gqa_job_t *)arg;
    const hexrex_gqa_desc_t *desc = j->desc;
    const uint32_t H = desc->num_heads;
    const uint32_t KVH = desc->num_kv_heads;
    const uint32_t D = desc->head_dim;
    const uint32_t gqa = H / KVH;
    const uint32_t q_dim = H * D;
    const uint32_t kv_dim = KVH * D;
    const int tree_mode = (j->flags & HEXREX_FLAG_TREE_VERIFY) != 0u;
    const int kv_f32 = (j->flags & HEXREX_FLAG_KV_F32) != 0u;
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
        float *oh = j->out_all + (size_t)r * q_dim + (size_t)h * D;
        const float gate = has_gate ? (1.0f / (1.0f + hexrex_dsp_expf(-j->gate_all[(size_t)r * H + h]))) : 1.0f;

        float max_s = -1e30f;
        float sum_e = 0.0f;
        uint32_t n_seen = 0u;
        memset(oh, 0, (size_t)D * sizeof(float));

        if (!tree_mode) {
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
        } else {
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
            const uint32_t c_cnt = j->cur_pos - c_start;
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
    }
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
    float rc[128], rs[128];

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t pos = tree_mode ? j->tmeta->pos_ids[r] : (j->pos0 + r);
        for (uint32_t i = 0u; i < half; ++i) {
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
                dsp_apply_rope_precomp(qh, rc, rs, D, interleaved);
            }
        }
        float *kr = j->k_all + (size_t)r * kv_dim;
        const float *vr = j->v_all + (size_t)r * kv_dim;
        for (uint32_t kvh = 0u; kvh < KVH; ++kvh) {
            float *kh = kr + (size_t)kvh * D;
            const float *vh = vr + (size_t)kvh * D;
            hexrex_hvx_rmsnorm_f32(kh, kh, j->k_norm_w, D, desc->norm_eps);
            dsp_apply_rope_precomp(kh, rc, rs, D, interleaved);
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
            dsp_apply_rope_precomp(qh, j->rc_m1, j->rs_m1, D, interleaved);
        } else {
            const uint32_t kvh = idx - q_cnt;
            float *kh = j->k_all + (size_t)kvh * D;
            const float *vh = j->v_all + (size_t)kvh * D;
            hexrex_hvx_rmsnorm_f32(kh, kh, j->k_norm_w, D, desc->norm_eps);
            dsp_apply_rope_precomp(kh, j->rc_m1, j->rs_m1, D, interleaved);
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

int hexrex_v81_gqa_attn_hvx(const hexrex_gqa_desc_t *desc, const uint8_t *w_base, uint8_t *a_base, uint32_t M,
                            uint32_t cur_pos, uint32_t pos0, uint32_t flags) {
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

    /* Stage 2: 6x HVX parallel Online FlashAttention */
    dsp_gqa_job_t job = {desc, a_base, q_all, out_all, gate_all, tmeta, M, cur_pos, pos0, flags};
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

int hexrex_v81_gdn_step_hvx(const hexrex_gdn_desc_t *desc, const uint8_t *w_base, uint8_t *a_base, uint32_t M) {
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

    for (uint32_t m = 0u; m < M; ++m) {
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

/* ============================================================================
 * Phase 3 Ultra-Compact Kernel: HX2_V81 2-Bit (3.00 bpw) HMX/6xHVX MatMul & VTCM MoE
 * ============================================================================ */
typedef struct {
    const void *a_ptr;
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
        for (uint32_t nt = nt_start; nt < nt_end; ++nt) {
            HVX_Vector v_acc = Q6_V_vzero();
            const hx2_v81_tile_t *trow = j->w_hx2 + (size_t)nt * n_ktiles;
            if (nt + 1u < nt_end) {
                hexrex_l2fetch_tile(trow + n_ktiles, n_ktiles * HX2_TILE_BYTES);
            }
            for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                const uint16_t *xk;
                if (j->is_f32) {
                    const float *af = (const float *)j->a_ptr + (size_t)m * K + (kt << 5);
                    hexrex_hvx_f32_to_fp16_row(x_hf, af, 32u);
                    xk = x_hf;
                } else {
                    xk = (const uint16_t *)j->a_ptr + (size_t)m * K + (kt << 5);
                }
                v_acc = hexrex_hvx_gemv_hx2_tile_hf_sf(v_acc, xk, &trow[kt]);
            }
            hexrex_vstoreu(j->c_fp32 + (size_t)m * N + (nt << 5), v_acc);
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
        dsp_hx2_gemv_job_t job = {a_f32, w_hx2, c_fp32, M, N, K, n_ktiles, 1};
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
            dsp_hx2_gemv_job_t job = {
                a_f32 + (size_t)m0 * K, w_hx2, c_fp32 + (size_t)m0 * N, m_valid, N, K, n_ktiles, 1};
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
                for (uint32_t kti = 0u; kti < kt_cnt; ++kti) {
                    hexrex_hvx_unpack_hx2_tile_to_hmx_fp16(wslot + (size_t)kti * 2048u, &trow[kti]);
                }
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
 * NPU-Resident Fused LM Head + Top-K / Argmax (HEXREX_OP_LM_HEAD_TOPK_HVX)
 *   - Supports F16 (default), HX4_V81, HX2_V81, and F32 weights
 *   - TOPK_ONLY: 0 bytes of [M, V] logits ever written to LPDDR!
 *       * M <= 2 or non-HMX: 6x HVX parallel disjoint vocab slices + 6-way merge
 *       * M >= 4 with HMX:   32-row HMX tiles into 4 KB VTCM strip + instant Top-K!
 *   - Full-logits (and optional DUAL_OUT): HMX 32x32 (M>=4) + 6x HVX (M<4 & tails)
 * ============================================================================ */
static inline void topk_row_init(hexrex_topk_row_t *row, uint32_t k_cnt) {
    for (uint32_t i = 0u; i < HEXREX_LM_TOPK_MAX; ++i) {
        row->ids[i] = -1;
        row->vals[i] = -1e30f;
    }
    (void)k_cnt;
}

static inline void topk_row_insert(hexrex_topk_row_t *row, uint32_t k_cnt, int32_t id, float val) {
    if (k_cnt == 1u) {
        if (val > row->vals[0] || (val == row->vals[0] && (row->ids[0] < 0 || id < row->ids[0]))) {
            row->vals[0] = val;
            row->ids[0] = id;
        }
        return;
    }
    const uint32_t last = k_cnt - 1u;
    if (val < row->vals[last] || (val == row->vals[last] && row->ids[last] >= 0 && id > row->ids[last])) {
        return;
    }
    uint32_t pos = last;
    while (pos > 0u) {
        float pv = row->vals[pos - 1u];
        int32_t pid = row->ids[pos - 1u];
        if (val > pv || (val == pv && (pid < 0 || id < pid))) {
            row->vals[pos] = pv;
            row->ids[pos] = pid;
            pos--;
        } else {
            break;
        }
    }
    row->vals[pos] = val;
    row->ids[pos] = id;
}

static inline void topk_row_merge(hexrex_topk_row_t *dst, const hexrex_topk_row_t *src, uint32_t k_cnt) {
    for (uint32_t i = 0u; i < k_cnt; ++i) {
        if (src->ids[i] >= 0) topk_row_insert(dst, k_cnt, src->ids[i], src->vals[i]);
    }
}

typedef struct {
    const float *x_f32;
    const void *w_ptr;
    hexrex_topk_row_t *local_rows; /* [num_chunks * M_blk] */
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

        hexrex_topk_row_t *out_c = j->local_rows + (size_t)c * M_blk;
        for (uint32_t m = 0u; m < M_blk; ++m) topk_row_init(&out_c[m], k_top);

        if (w_hx4) {
            const hx4_v81_tile_t *wt = (const hx4_v81_tile_t *)j->w_ptr;
            const uint32_t n_ktiles = K >> 5;
            float tile_out[32] __attribute__((aligned(128)));
            for (uint32_t nt = (v0 >> 5); nt < (v1 >> 5); ++nt) {
                const hx4_v81_tile_t *trow = wt + (size_t)nt * n_ktiles;
                if (nt + 1u < (v1 >> 5)) hexrex_l2fetch_tile(trow + n_ktiles, n_ktiles * HX4_TILE_BYTES);
                for (uint32_t m = 0u; m < M_blk; ++m) {
                    const float *xm = j->x_f32 + (size_t)m * K;
                    HVX_Vector v_acc = Q6_V_vzero();
                    for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                        v_acc = hexrex_hvx_gemv_hx4_tile_sf(v_acc, xm + (kt << 5), &trow[kt]);
                    }
                    *(HVX_Vector *)tile_out = v_acc;
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        topk_row_insert(&out_c[m], k_top, (int32_t)((nt << 5) + i), tile_out[i]);
                    }
                }
            }
        } else if (w_hx2) {
            const hx2_v81_tile_t *wt = (const hx2_v81_tile_t *)j->w_ptr;
            const uint32_t n_ktiles = K >> 5;
            float tile_out[32] __attribute__((aligned(128)));
            uint16_t x_hf[32] __attribute__((aligned(64)));
            for (uint32_t nt = (v0 >> 5); nt < (v1 >> 5); ++nt) {
                const hx2_v81_tile_t *trow = wt + (size_t)nt * n_ktiles;
                if (nt + 1u < (v1 >> 5)) hexrex_l2fetch_tile(trow + n_ktiles, n_ktiles * HX2_TILE_BYTES);
                for (uint32_t m = 0u; m < M_blk; ++m) {
                    const float *xm = j->x_f32 + (size_t)m * K;
                    HVX_Vector v_acc = Q6_V_vzero();
                    for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                        hexrex_hvx_f32_to_fp16_row(x_hf, xm + (kt << 5), 32u);
                        v_acc = hexrex_hvx_gemv_hx2_tile_hf_sf(v_acc, x_hf, &trow[kt]);
                    }
                    *(HVX_Vector *)tile_out = v_acc;
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        topk_row_insert(&out_c[m], k_top, (int32_t)((nt << 5) + i), tile_out[i]);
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
                    topk_row_insert(&out_c[m], k_top, (int32_t)v, s);
                }
            }
        } else {
            const uint16_t *w16 = (const uint16_t *)j->w_ptr;
            for (uint32_t v = v0; v < v1; ++v) {
                const uint16_t *wrow = w16 + (size_t)v * K;
                if (v + 1u < v1) hexrex_l2fetch_tile(wrow + K, K * (uint32_t)sizeof(uint16_t));
                for (uint32_t m = 0u; m < M_blk; ++m) {
                    float s = hexrex_hvx_dot_f32_f16(j->x_f32 + (size_t)m * K, wrow, K);
                    topk_row_insert(&out_c[m], k_top, (int32_t)v, s);
                }
            }
        }
    }
}

static void lm_head_topk_hvx_rows(const float *x_f32, const void *w_ptr, hexrex_topk_row_t *topk_out, uint32_t M,
                                  uint32_t V, uint32_t K, uint32_t k_top, uint32_t flags) {
    hexrex_topk_row_t local[6u * 4u] __attribute__((aligned(128)));
    const uint32_t num_chunks = (V >= 192u) ? 6u : 1u;
    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t m_blk = (M - m0 < 4u) ? (M - m0) : 4u;
        dsp_lm_topk_slice_job_t job = {x_f32 + (size_t)m0 * K, w_ptr, local, m_blk, V, K, k_top, num_chunks, flags};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, num_chunks, 1u, dsp_lm_topk_slice_worker, &job);
        for (uint32_t m = 0u; m < m_blk; ++m) {
            topk_row_init(&topk_out[m0 + m], k_top);
            for (uint32_t c = 0u; c < num_chunks; ++c) {
                topk_row_merge(&topk_out[m0 + m], &local[(size_t)c * m_blk + m], k_top);
            }
        }
    }
}

int hexrex_v81_lm_head_topk_hvx(const hexrex_vtcm_t *vtcm, const float *x_f32, const void *w_ptr, void *c_out,
                                hexrex_topk_row_t *d_topk_out, uint32_t M, uint32_t V, uint32_t K, uint32_t k_top,
                                uint32_t flags) {
    if (!x_f32 || !w_ptr || !c_out || M == 0u || V == 0u || K == 0u) return HEXREX_ERR_INVALID;
    if (k_top == 0u) k_top = 1u;
    if (k_top > HEXREX_LM_TOPK_MAX) k_top = HEXREX_LM_TOPK_MAX;

    const int topk_only = (flags & HEXREX_FLAG_LM_TOPK_ONLY) != 0u;
    const int dual_out = (flags & HEXREX_FLAG_LM_DUAL_OUT) != 0u;
    const int w_f32 = (flags & HEXREX_FLAG_WGT_F32) != 0u;
    const int w_hx4 = (flags & HEXREX_FLAG_WGT_HX4) != 0u;
    const int w_hx2 = (flags & HEXREX_FLAG_WGT_HX2) != 0u;
    if ((w_hx4 || w_hx2) && ((V & 31u) != 0u || (K & 31u) != 0u)) return HEXREX_ERR_INVALID;

    if (topk_only) {
        hexrex_topk_row_t *topk_out = (hexrex_topk_row_t *)c_out;
        const int can_hmx = (vtcm && vtcm->base && g_hmx_enabled && M >= 4u && !w_f32 && (K & 31u) == 0u);
        if (!can_hmx) {
            lm_head_topk_hvx_rows(x_f32, w_ptr, topk_out, M, V, K, k_top, flags);
            return HEXREX_OK;
        }

        /* HMX 32x32 zero-logits-DRAM Top-K streaming through 4 KB VTCM strip! */
        uint8_t *vtcm_bias = hexrex_vtcm_bias_ptr(vtcm);
        uint8_t *vtcm_act = hexrex_vtcm_act_ptr(vtcm);
        uint8_t *vtcm_wgt[2] = {hexrex_vtcm_wgt_a(vtcm), hexrex_vtcm_wgt_b(vtcm)};
        uint8_t *vtcm_out = hexrex_vtcm_out_ptr(vtcm);
        float *strip = (float *)hexrex_vtcm_moe_ptr(vtcm); /* 32 x 32 floats = 4 KiB in VTCM */
        hexrex_hmx_init_identity_bias(vtcm_bias);

        const uint32_t n_ktiles = K >> 5;
        const uint32_t max_k_tiles = VTCM_SIZE_WGT_SLOT / 2048u;
        const uint32_t chunk_kt = (n_ktiles < max_k_tiles) ? n_ktiles : max_k_tiles;

        for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
            const uint32_t m_valid = (M - m0 < 32u) ? (M - m0) : 32u;
            if (m_valid <= 2u) {
                lm_head_topk_hvx_rows(x_f32 + (size_t)m0 * K, w_ptr, topk_out + m0, m_valid, V, K, k_top, flags);
                continue;
            }
            for (uint32_t m = 0u; m < m_valid; ++m) topk_row_init(&topk_out[m0 + m], k_top);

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
                        for (uint32_t kti = 0u; kti < kt_cnt; ++kti) {
                            hexrex_hvx_unpack_hx4_tile_to_hmx_fp16(wslot + (size_t)kti * 2048u, &trow[kti]);
                        }
                    } else if (w_hx2) {
                        const hx2_v81_tile_t *trow = (const hx2_v81_tile_t *)w_ptr + (size_t)(n0 >> 5) * n_ktiles + kt0;
                        if (n0 + 32u < V) hexrex_l2fetch_tile(trow + n_ktiles, kt_cnt * HX2_TILE_BYTES);
                        for (uint32_t kti = 0u; kti < kt_cnt; ++kti) {
                            hexrex_hvx_unpack_hx2_tile_to_hmx_fp16(wslot + (size_t)kti * 2048u, &trow[kti]);
                        }
                    } else {
                        const uint16_t *w16 = (const uint16_t *)w_ptr;
                        if (n0 + 32u < V) {
                            hexrex_l2fetch_tile(w16 + (size_t)(n0 + 32u) * K + (kt0 << 5), k_sub * sizeof(uint16_t));
                        }
                        hexrex_pack_wgt_nk_fp16_to_vtcm(wslot, w16 + (size_t)n0 * K + (kt0 << 5), n_valid, k_sub, K);
                    }
                    hexrex_hmx_mpy_fp16_32x32(vtcm_act, wslot, vtcm_out, vtcm_bias, kt_cnt);
                    hexrex_accum_out_vtcm_to_f32_nvalid(strip, vtcm_out, m_valid, n_valid, 32u, accum);
                    bank ^= 1u;
                }
                for (uint32_t m = 0u; m < m_valid; ++m) {
                    const float *srow = strip + (size_t)m * 32u;
                    for (uint32_t n = 0u; n < n_valid; ++n) {
                        topk_row_insert(&topk_out[m0 + m], k_top, (int32_t)(n0 + n), srow[n]);
                    }
                }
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

    if (dual_out && d_topk_out) {
        for (uint32_t m = 0u; m < M; ++m) {
            topk_row_init(&d_topk_out[m], k_top);
            const float *lrow = logits_out + (size_t)m * V;
            for (uint32_t v = 0u; v < V; ++v) topk_row_insert(&d_topk_out[m], k_top, (int32_t)v, lrow[v]);
        }
    }
    return HEXREX_OK;
}

#endif /* __hexagon__ */
