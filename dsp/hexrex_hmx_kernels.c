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

#if defined(__hexagon__)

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
 * Phase 1/2 Kernel: Fused HX4_V81 4-bit Unpack (HVX) + Matrix Multiply (HMX)
 *   Computes C[M, N] (FP32) = A[M, K] (FP16) * W[N, K]^T (HX4_V81).
 *
 *   - M <= 2: Pure HVX-128B FP16-activation GEMV (16 Q6_Wqf32_vmpy_VhfVhf/tile)
 *             with L2 prefetching of the next weight tile (ZERO scalar loops!)
 *   - M >= 3: Double-buffered VTCM_OFF_WGT_A/B zero-transpose HVX unpack + HMX
 *             + direct 1-instruction crouton->FP32 accumulate!
 * ============================================================================ */
int hexrex_v81_matmul_hx4_hmx(const hexrex_vtcm_t *vtcm, const uint16_t *a_fp16, const hx4_v81_tile_t *w_hx4,
                              float *c_fp32, uint32_t M, uint32_t N, uint32_t K) {
    if ((K & 31u) != 0u || (N & 31u) != 0u || K == 0u || N == 0u || M == 0u) {
        return HEXREX_ERR_INVALID;
    }
    const uint32_t n_ktiles = K >> 5;
    const uint32_t n_ntiles = N >> 5;

    if (M <= 2u) {
        /* Pure HVX-128B FP16->qf32 GEMV path: 0 FP16->FP32 input copy, 0 scalar loops! */
        for (uint32_t m = 0; m < M; ++m) {
            const uint16_t *arow = a_fp16 + (size_t)m * K;
            for (uint32_t nt = 0; nt < n_ntiles; ++nt) {
                HVX_Vector v_acc = Q6_V_vzero();
                const hx4_v81_tile_t *trow = w_hx4 + (size_t)nt * n_ktiles;
                if (nt + 1u < n_ntiles) {
                    hexrex_l2fetch_tile(trow + n_ktiles, n_ktiles * HX4_TILE_BYTES);
                }
                for (uint32_t kt = 0; kt < n_ktiles; ++kt) {
                    v_acc = hexrex_hvx_gemv_hx4_tile_hf_sf(v_acc, arow + (kt << 5), &trow[kt]);
                }
                hexrex_vstoreu(c_fp32 + (size_t)m * N + (nt << 5), v_acc);
            }
        }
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
            hexrex_pack_act_fp16_to_vtcm(vtcm_act, a_fp16 + (size_t)m0 * K + (kt0 << 5), m_valid, k_sub, K);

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

/* ============================================================================
 * Phase 3 Kernel: VTCM-Fused MoE Expert Forward (Qwen4-35B-A3B: H=2048, I=512)
 *   100% pure HVX-128B (ZERO scalar loops, ZERO LPDDR intermediates, ZERO spills!):
 *     - Stage 1: Gate GEMV + Up GEMV + Vector HVX SwiGLU -> VTCM mid_vtcm
 *     - Stage 2: Down GEMV directly from VTCM mid_vtcm -> VTCM y_accum_vtcm_f32
 * ============================================================================ */
int hexrex_v81_moe_vtcm_fused_expert(const hexrex_vtcm_t *vtcm, const float *x_in_f32, const hx4_v81_tile_t *w_gate_hx4,
                                     const hx4_v81_tile_t *w_up_hx4, const hx4_v81_tile_t *w_down_hx4,
                                     float router_weight, float *y_accum_vtcm_f32, uint32_t H, uint32_t I) {
    if ((H & 31u) != 0u || (I & 31u) != 0u || I > 2048u) return HEXREX_ERR_INVALID;
    float *mid_vtcm = (float *)hexrex_vtcm_moe_ptr(vtcm);
    const uint32_t h_tiles = H >> 5;
    const uint32_t i_tiles = I >> 5;

    /* Stage 1: Gate + Up + pure-HVX Vector SwiGLU inside VTCM (separate inner loops -> 0 HVX spills!) */
    for (uint32_t it = 0; it < i_tiles; ++it) {
        const hx4_v81_tile_t *tg = w_gate_hx4 + (size_t)it * h_tiles;
        const hx4_v81_tile_t *tu = w_up_hx4 + (size_t)it * h_tiles;
        if (it + 1u < i_tiles) {
            hexrex_l2fetch_tile(tg + h_tiles, h_tiles * HX4_TILE_BYTES);
            hexrex_l2fetch_tile(tu + h_tiles, h_tiles * HX4_TILE_BYTES);
        }
        HVX_Vector v_g = Q6_V_vzero();
        for (uint32_t ht = 0; ht < h_tiles; ++ht) {
            v_g = hexrex_hvx_gemv_hx4_tile_sf(v_g, x_in_f32 + (ht << 5), &tg[ht]);
        }
        HVX_Vector v_u = Q6_V_vzero();
        for (uint32_t ht = 0; ht < h_tiles; ++ht) {
            v_u = hexrex_hvx_gemv_hx4_tile_sf(v_u, x_in_f32 + (ht << 5), &tu[ht]);
        }
        *(HVX_Vector *)(mid_vtcm + (it << 5)) = hexrex_hvx_swiglu_f32(v_g, v_u);
    }

    /* Stage 2: Down projection directly from VTCM mid -> VTCM y_accum */
    const HVX_Vector v_rw = hexrex_hvx_splat_f32(router_weight);
    for (uint32_t ht = 0; ht < h_tiles; ++ht) {
        HVX_Vector vd_sf = Q6_V_vzero();
        const hx4_v81_tile_t *td = w_down_hx4 + (size_t)ht * i_tiles;
        if (ht + 1u < h_tiles) {
            hexrex_l2fetch_tile(td + i_tiles, i_tiles * HX4_TILE_BYTES);
        }
        for (uint32_t it = 0; it < i_tiles; ++it) {
            vd_sf = hexrex_hvx_gemv_hx4_tile_sf(vd_sf, mid_vtcm + (it << 5), &td[it]);
        }
        HVX_Vector v_prev = *(const HVX_Vector *)(y_accum_vtcm_f32 + (ht << 5));
        HVX_Vector v_delta = Q6_Vqf32_vmpy_VsfVsf(vd_sf, v_rw);
        HVX_Vector v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_delta, v_prev);
        *(HVX_Vector *)(y_accum_vtcm_f32 + (ht << 5)) = Q6_Vsf_equals_Vqf32(v_sum);
    }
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

#endif /* __hexagon__ */
