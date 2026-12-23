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

void hexrex_v81_set_active_pool(hexrex_dsp_pool_t *pool) {
    g_active_hvx_pool = pool;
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

    if (M <= 2u) {
        dsp_hx4_gemv_job_t job = {a_ptr, w_hx4, c_fp32, M, N, K, n_ktiles, is_f32};
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, n_ntiles, 2u, dsp_hx4_gemv_worker, &job);
        return HEXREX_OK;
    }

    /* HMX path for prefill & DFlash2 tree verification (M >= 3) */
    uint8_t *vtcm_bias = hexrex_vtcm_bias_ptr(vtcm);
    uint8_t *vtcm_act = hexrex_vtcm_act_ptr(vtcm);
    uint8_t *vtcm_wgt[2] = {hexrex_vtcm_wgt_a(vtcm), hexrex_vtcm_wgt_b(vtcm)};
    uint8_t *vtcm_out = hexrex_vtcm_out_ptr(vtcm);

    hexrex_hmx_init_identity_bias(vtcm_bias);

    const uint32_t max_k_tiles = VTCM_SIZE_WGT_SLOT / 2048u;
    const uint32_t chunk_kt = (n_ktiles < max_k_tiles) ? n_ktiles : max_k_tiles;

    for (uint32_t m0 = 0; m0 < M; m0 += 32u) {
        const uint32_t m_valid = (M - m0 < 32u) ? (M - m0) : 32u;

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
    const uint32_t q_dim = H * D;
    const uint32_t kv_dim = KVH * D;
    const int tree_mode = (flags & HEXREX_FLAG_TREE_VERIFY) != 0u;
    const int kv_f32 = (flags & HEXREX_FLAG_KV_F32) != 0u;
    const int interleaved = (flags & HEXREX_FLAG_ROPE_INTERLEAVED) != 0u;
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

    float rc[128], rs[128];
    const uint32_t half = D >> 1;

    for (uint32_t r = 0u; r < M; ++r) {
        const uint32_t pos = tree_mode ? tmeta->pos_ids[r] : (pos0 + r);
        for (uint32_t i = 0u; i < half; ++i) {
            const float f = inv_freq[i];
            if (f == 0.0f) {
                rc[i] = 1.0f;
                rs[i] = 0.0f;
            } else {
                hexrex_dsp_sincosf((float)pos * f, &rc[i], &rs[i]);
            }
        }
        if (!kv_only) {
            float *qr = q_all + (size_t)r * q_dim;
            for (uint32_t h = 0u; h < H; ++h) {
                float *qh = qr + (size_t)h * D;
                hexrex_hvx_rmsnorm_f32(qh, qh, q_norm_w, D, desc->norm_eps);
                dsp_apply_rope_precomp(qh, rc, rs, D, interleaved);
            }
        }
        float *kr = k_all + (size_t)r * kv_dim;
        const float *vr = v_all + (size_t)r * kv_dim;
        for (uint32_t kvh = 0u; kvh < KVH; ++kvh) {
            float *kh = kr + (size_t)kvh * D;
            const float *vh = vr + (size_t)kvh * D;
            hexrex_hvx_rmsnorm_f32(kh, kh, k_norm_w, D, desc->norm_eps);
            dsp_apply_rope_precomp(kh, rc, rs, D, interleaved);
            if (kv_f32) {
                float *kd = (float *)(a_base + desc->k_cache_off) + (size_t)pos * kv_dim + (size_t)kvh * D;
                float *vd = (float *)(a_base + desc->v_cache_off) + (size_t)pos * kv_dim + (size_t)kvh * D;
                memcpy(kd, kh, (size_t)D * sizeof(float));
                memcpy(vd, vh, (size_t)D * sizeof(float));
            } else {
                uint16_t *k_dst = tree_mode ? ((uint16_t *)(a_base + desc->tree_k_off) + (size_t)r * kv_dim)
                                            : ((uint16_t *)(a_base + desc->k_cache_off) + (size_t)pos * kv_dim);
                uint16_t *v_dst = tree_mode ? ((uint16_t *)(a_base + desc->tree_v_off) + (size_t)r * kv_dim)
                                            : ((uint16_t *)(a_base + desc->v_cache_off) + (size_t)pos * kv_dim);
                hexrex_hvx_f32_to_fp16_row(k_dst + (size_t)kvh * D, kh, D);
                hexrex_hvx_f32_to_fp16_row(v_dst + (size_t)kvh * D, vh, D);
            }
        }
    }

    if (kv_only) return HEXREX_OK;

    dsp_gqa_job_t job = {desc, a_base, q_all, out_all, gate_all, tmeta, M, cur_pos, pos0, flags};
    hexrex_dsp_pool_parallel_for(g_active_hvx_pool, M * H, 2u, dsp_gqa_head_worker, &job);
    return HEXREX_OK;
}

/* ============================================================================
 * Phase 3 Kernel: Multi-HVX-128B Qwen4 Gated DeltaNet Step (6x HVX Parallel)
 *   - Causal Conv-K + HVX SiLU -> L2-norm Q/K -> 6x HVX parallel decay & delta
 *     rule over all val_heads -> HVX RMSNorm * HVX SiLU(z)
 * ============================================================================ */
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

        /* Sweep 1: Sh *= decay; pred += Sh^T * k */
        for (uint32_t i = 0u; i < D; ++i) {
            float *row = Sh + (size_t)i * D;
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
        /* Sweep 2: Sh += k * delta^T; out += Sh^T * q */
        for (uint32_t i = 0u; i < D; ++i) {
            float *row = Sh + (size_t)i * D;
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

    const uint32_t ck = desc->conv_k;
    const uint32_t cs = ck - 1u;
    const HVX_Vector v_one = hexrex_hvx_splat_f32(1.0f);

    for (uint32_t m = 0u; m < M; ++m) {
        float *qkv = qkv_all + (size_t)m * qkv_dim;
        const float *z_row = z_all + (size_t)m * val_dim;
        const float *ba = ba_all + (size_t)m * (2u * desc->val_heads);
        float *out_row = out_all + (size_t)m * val_dim;

        /* 1. Causal Conv-K + HVX vectorized SiLU */
        for (uint32_t c = 0u; c < qkv_dim; ++c) {
            const float *wc = conv_w + (size_t)c * ck;
            float raw = qkv[c];
            float acc = raw * wc[cs];
            for (uint32_t t = 0u; t < cs; ++t) acc += cstate[(size_t)t * qkv_dim + c] * wc[t];
            for (uint32_t t = 0u; t + 1u < cs; ++t) {
                cstate[(size_t)t * qkv_dim + c] = cstate[(size_t)(t + 1u) * qkv_dim + c];
            }
            if (cs > 0u) cstate[(size_t)(cs - 1u) * qkv_dim + c] = raw;
            qkv[c] = acc;
        }
        uint32_t qv = qkv_dim & ~31u;
        for (uint32_t c = 0u; c < qv; c += 32u) {
            hexrex_vstoreu(qkv + c, hexrex_hvx_swiglu_f32(hexrex_vloadu(qkv + c), v_one));
        }
        for (uint32_t c = qv; c < qkv_dim; ++c) {
            qkv[c] = qkv[c] / (1.0f + hexrex_dsp_expf(-qkv[c]));
        }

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

#endif /* __hexagon__ */
