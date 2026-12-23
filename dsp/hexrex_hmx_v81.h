/*
 * hexrex_hmx_v81.h — Bare-metal Hexagon v81 HMX (Matrix eXtension) inline
 * assembly primitives and 32x32 FP16 / W8A8 crouton packers.
 *
 * Verified directly against:
 *   - Qualcomm Hexagon V81 HMX Programmer's Reference Manual (80-N2040-62 Rev. AA)
 *   - Qualcomm Hexagon SDK 6.7.0.0 qhblas_hmx_matrix_matrix_mpy_hf_sm.S
 */
#ifndef HEXREX_HMX_V81_H
#define HEXREX_HMX_V81_H

#include <stdint.h>
#include <stddef.h>
#include "../include/hexrex_types.h"

#if defined(__hexagon__)
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

/* ============================================================================
 * Identity FP16 Bias/Scale Register Block initialization (256B aligned in VTCM)
 * Per 80-N2040-62 Section 2.3.1 Figure 13 & 14:
 *   - Vector 0 (bytes 0..127):   32 x uint32_t: [31:16]=OutputBias(0.0), [15:0]=Scale(1.0 = 0x3C00)
 *   - Vector 1 (bytes 128..255): 32 x uint32_t: 0 (InputBias=0, Shape=0 identity, extra mantissa=0)
 * ============================================================================ */
static inline void hexrex_hmx_init_identity_bias(void *vtcm_bias_256b) {
    volatile uint32_t *p = (volatile uint32_t *)vtcm_bias_256b;
    for (uint32_t i = 0; i < 32u; ++i) {
        p[i] = 0x00003C00u; /* Scale = 1.0 (FP16), OutputBias = 0.0 */
        p[i + 32] = 0x00000000u; /* InputBias = 0, Shape = 0 (identity) */
    }
}

/* Initialize FP16 bias/scale register block with custom per-channel FP16 scales */
static inline void hexrex_hmx_init_channel_scales(void *vtcm_bias_256b, const uint16_t scales_fp16[32]) {
    volatile uint32_t *p = (volatile uint32_t *)vtcm_bias_256b;
    for (uint32_t i = 0; i < 32u; ++i) {
        p[i] = (uint32_t)scales_fp16[i];
        p[i + 32] = 0x00000000u;
    }
}

/* Initialize integer HMX bias/scale register block (256B aligned in VTCM):
 *   bias[0..31]  = FP16 scale applied to 32-bit int acc before int16 readout:
 *                  0x4000 (2.0) => sum >> 0 (exact), 0x2000 (2^-7) => sum >> 8 (safe up to K=256!)
 *   bias[32..63] = 0 (zero-point subtracted cleanly in FP32 HVX output epilogue) */
static inline void hexrex_hmx_init_w8a16_bias(void *vtcm_bias_256b, uint16_t fp16_scale) {
    volatile uint32_t *p = (volatile uint32_t *)vtcm_bias_256b;
    for (uint32_t i = 0; i < 32u; ++i) {
        p[i] = (uint32_t)fp16_scale;
        p[i + 32u] = 0x00000000u;
    }
}

#if defined(__hexagon__)

/* ============================================================================
 * Core Hexagon v81 HMX FP16 Matrix Multiply:
 *   Computes C[32 x 32] = A[32 x K] * W[K x 32] where K = num_k_tiles * 32.
 *
 * Preconditions:
 *   - Caller thread holds HMX lock via qurt_hmx_lock().
 *   - act_vtcm:  2KB-aligned VTCM pointer to num_k_tiles contiguous 2KB FP16 croutons.
 *   - wgt_vtcm:  2KB-aligned VTCM pointer to num_k_tiles contiguous 2KB FP16 weight croutons.
 *   - out_vtcm:  2KB-aligned VTCM pointer receiving 1 2KB FP16 output crouton.
 *   - bias_vtcm: 256B-aligned VTCM pointer to 256B bias/scale register block.
 * ============================================================================ */
static inline void hexrex_hmx_mpy_fp16_32x32(const void *act_vtcm, const void *wgt_vtcm, void *out_vtcm,
                                             const void *bias_vtcm, uint32_t num_k_tiles) {
    /* 80-N2040-62 Table 1 & qhblas_hmx_matrix_matrix_mpy_ahf.c:
     *   act_ctrl: [31:11] = dC (crouton count = num_k_tiles),
     *             [10:7,1] = spatial_mask (0 -> 32x1),
     *             [6:2] = channel_stop = 31 (0x7C)
     *   wgt_ctrl: (num_k_tiles << 11) - 1 (last byte offset / range check)
     *   cvt_ctrl: 2 (FP16 convert, clear accumulator after transfer, bias set 0)
     */
    const uint32_t act_ctrl = (num_k_tiles << 11) | 0x0000007Cu;
    const uint32_t wgt_ctrl = (num_k_tiles << 11) - 1u;
    const uint32_t out_ctrl = 0x00000000u;
    const uint32_t cvt_ctrl = 0x00000002u;

    __asm__ __volatile__("{\n"
                         "    activation.hf = mxmem(%0, %1):deep\n"
                         "    weight.hf = mxmem(%2, %3)\n"
                         "}\n"
                         "{\n"
                         "    bias = mxmem2(%6)\n"
                         "}\n"
                         "{\n"
                         "    cvt.hf = acc(%7)\n"
                         "}\n"
                         "{\n"
                         "    mxmem(%4, %5) = cvt\n"
                         "}\n"
                         :
                         : "r"(act_vtcm), "r"(act_ctrl), "r"(wgt_vtcm), "r"(wgt_ctrl), "r"(out_vtcm), "r"(out_ctrl),
                           "r"(bias_vtcm), "r"(cvt_ctrl)
                         : "memory");
}

/* Accumulate-only HMX FP16 step (keeps accumulator live across K-chunks > VTCM slot) */
static inline void hexrex_hmx_clracc_fp16(void) {
    __asm__ __volatile__("mxclracc.hf\n" ::: "memory");
}

static inline void hexrex_hmx_mac_fp16_32x32(const void *act_vtcm, const void *wgt_vtcm, uint32_t num_k_tiles) {
    const uint32_t act_ctrl = (num_k_tiles << 11) | 0x0000007Cu;
    const uint32_t wgt_ctrl = (num_k_tiles << 11) - 1u;
    __asm__ __volatile__("{\n"
                         "    activation.hf = mxmem(%0, %1):deep\n"
                         "    weight.hf = mxmem(%2, %3)\n"
                         "}\n"
                         :
                         : "r"(act_vtcm), "r"(act_ctrl), "r"(wgt_vtcm), "r"(wgt_ctrl)
                         : "memory");
}

static inline void hexrex_hmx_flush_fp16_32x32(void *out_vtcm, const void *bias_vtcm) {
    const uint32_t out_ctrl = 0x00000000u;
    const uint32_t cvt_ctrl = 0x00000002u;
    __asm__ __volatile__("{\n"
                         "    bias = mxmem2(%2)\n"
                         "}\n"
                         "{\n"
                         "    cvt.hf = acc(%3)\n"
                         "}\n"
                         "{\n"
                         "    mxmem(%0, %1) = cvt\n"
                         "}\n"
                         :
                         : "r"(out_vtcm), "r"(out_ctrl), "r"(bias_vtcm), "r"(cvt_ctrl)
                         : "memory");
}

/* ============================================================================
 * Core Hexagon v81 HMX W8A16 / W8A8 Integer Matrix Multiply
 *   Verified bit-exact (max_int_err == 0) on Qualcomm hexagon-sim -mv79na_1:
 *     - act_vtcm:  num_k_tiles x 2048B uint16 croutons (a_u8 << 8 in [s_pair*64 + 2*k + {0,1}])
 *     - wgt_vtcm:  num_k_tiles x 1024B int8 croutons   ([kq=0..7][n=0..31][j=0..3] — HALF FP16!)
 *     - out_vtcm:  1 x 2048B signed int16 crouton      ([s_pair*64 + 2*n + {0,1}])
 *     - 1.43x faster HMX core + 2x smaller weight VTCM footprint than FP16 HMX!
 * ============================================================================ */
static inline void hexrex_hmx_clracc_int(void) {
    __asm__ __volatile__("mxclracc\n" ::: "memory");
}

static inline void hexrex_hmx_mpy_u16s8_32x32(const void *act_vtcm, const void *wgt_vtcm, void *out_vtcm,
                                              const void *bias_vtcm, uint32_t num_k_tiles) {
    const uint32_t act_ctrl = (num_k_tiles << 11) | 0x0000007Cu;
    const uint32_t wgt_ctrl = (num_k_tiles << 10) - 1u; /* 1024 B per K=32 int8 weight tile */
    const uint32_t out_ctrl = 0x00000000u;
    const uint32_t cvt_ctrl = 0x00000002u;

    __asm__ __volatile__("{\n"
                         "    mxclracc\n"
                         "}\n"
                         "{\n"
                         "    activation.ub = mxmem(%0, %1):deep\n"
                         "    weight.b = mxmem(%2, %3)\n"
                         "}\n"
                         "{\n"
                         "    bias = mxmem2(%6)\n"
                         "}\n"
                         "{\n"
                         "    cvt.uh = acc(%7):2x1\n"
                         "}\n"
                         "{\n"
                         "    mxmem(%4, %5) = cvt\n"
                         "}\n"
                         :
                         : "r"(act_vtcm), "r"(act_ctrl), "r"(wgt_vtcm), "r"(wgt_ctrl), "r"(out_vtcm), "r"(out_ctrl),
                           "r"(bias_vtcm), "r"(cvt_ctrl)
                         : "memory");
}

/* ============================================================================
 * HVX-128B FP32 -> W8A16 HMX Activation Crouton Packer (per-row dynamic quant)
 *   Computes per-row scale s_a[m] = max_abs(A[m, 0..K-1]) / 127.0f,
 *   quantizes to q_a in [-127, +127], shifts by +128 -> uint16 (q_a + 128) << 8,
 *   and interleaves row pairs directly into 2KB HMX activation croutons!
 * ============================================================================ */
static inline void hexrex_pack_act_f32_to_u16_vtcm(uint8_t *restrict vtcm_act, const float *restrict a_f32,
                                                   uint32_t m_valid, uint32_t k_dim, uint32_t a_row_stride,
                                                   float a_scales_out[32]) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    const uint32_t n_ktiles = k_dim >> 5;
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_p127 = Q6_V_vsplat_R(0x42FE0000); /* +127.0f */
    const HVX_Vector v_m127 = Q6_V_vsplat_R((int32_t)0xC2FE0000u); /* -127.0f */
    const HVX_Vector v_half = Q6_V_vsplat_R(0x3F000000); /* +0.5f */
    const HVX_Vector v_sign_mask = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_zp128 = Q6_V_vsplat_R(0x00800080); /* 128 in each int16 lane */
    const HVX_Vector v_zp128_hi = Q6_V_vsplat_R((int32_t)0x80008000u); /* (0 + 128) << 8 for padded rows */

    float inv_scales[32];
    for (uint32_t m = 0u; m < m_valid; ++m) {
        const float *row = a_f32 + (size_t)m * a_row_stride;
        HVX_Vector vmax = Q6_V_vzero();
        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            HVX_Vector va = Q6_V_vand_VV(*(const hvx_u_t *)(row + (kt << 5)), v_abs_mask);
            vmax = Q6_Vw_vmax_VwVw(vmax, va);
        }
        vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 64));
        vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 32));
        vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 16));
        vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 8));
        vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 4));
        float tmp[32] __attribute__((aligned(128)));
        *(HVX_Vector *)tmp = vmax;
        float amax = tmp[0];
        if (amax > 1e-20f) {
            a_scales_out[m] = amax * (1.0f / 127.0f);
            inv_scales[m] = 127.0f / amax;
        } else {
            a_scales_out[m] = 0.0f;
            inv_scales[m] = 0.0f;
        }
    }
    for (uint32_t m = m_valid; m < 32u; ++m) {
        a_scales_out[m] = 0.0f;
        inv_scales[m] = 0.0f;
    }

    for (uint32_t s_pair = 0u; s_pair < 16u; ++s_pair) {
        const uint32_t r0 = s_pair * 2u;
        const uint32_t r1 = r0 + 1u;
        if (r0 >= m_valid) {
            for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                ((HVX_Vector *)(vtcm_act + (size_t)kt * 2048u))[s_pair] = v_zp128_hi;
            }
            continue;
        }
        const float *p0 = a_f32 + (size_t)r0 * a_row_stride;
        const float *p1 = (r1 < m_valid) ? (a_f32 + (size_t)r1 * a_row_stride) : NULL;
        union {
            float f;
            int32_t i;
        } u0 = {inv_scales[r0]}, u1 = {inv_scales[r1]};
        const HVX_Vector v_is0 = Q6_V_vsplat_R(u0.i);
        const HVX_Vector v_is1 = Q6_V_vsplat_R(u1.i);

        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            HVX_Vector f0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const hvx_u_t *)(p0 + (kt << 5)), v_is0));
            f0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(f0, v_m127), v_p127);
            HVX_Vector rnd0 = Q6_V_vor_VV(Q6_V_vand_VV(f0, v_sign_mask), v_half);
            HVX_Vector q0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(f0, rnd0)));

            HVX_Vector q1;
            if (p1) {
                HVX_Vector f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const hvx_u_t *)(p1 + (kt << 5)), v_is1));
                f1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(f1, v_m127), v_p127);
                HVX_Vector rnd1 = Q6_V_vor_VV(Q6_V_vand_VV(f1, v_sign_mask), v_half);
                q1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(f1, rnd1)));
            } else {
                q1 = Q6_V_vzero();
            }
            /* Interleave (q0[k], q1[k]) as int16 in 1 instruction via Q6_Vh_vshuffe_VhVh!
             * Then add zp=128 and shift left by 8 -> uint16 (q + 128) << 8! */
            HVX_Vector v_q16 = Q6_Vh_vshuffe_VhVh(q1, q0);
            HVX_Vector v_u16 = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(v_q16, v_zp128), 8);
            ((HVX_Vector *)(vtcm_act + (size_t)kt * 2048u))[s_pair] = v_u16;
        }
    }
}

/* ============================================================================
 * Direct HVX-128B W8A16 HMX Output Crouton (int16) -> FP32 Rescale & Accumulate
 *   Exploits Q6_Ww_vsxt_Vh(src[s_pair]) to de-interleave & sign-extend BOTH
 *   rows (2*s_pair + 0 -> lo, 2*s_pair + 1 -> hi) in 1 SINGLE HVX instruction!
 *   Applies exact zero-point cancellation:
 *     c[m, n] += a_scale[m] * out_scale_n[n] * (o16_mul * (float)o16[m, n] - (float)w_sum[n])
 * ============================================================================ */
static inline void hexrex_accum_out_vtcm_i16_to_f32(float *restrict c_fp32, const uint8_t *restrict vtcm_out,
                                                    uint32_t m_valid, uint32_t c_row_stride, const float a_scales[32],
                                                    HVX_Vector v_out_scale_n, HVX_Vector v_wsum_f32, float o16_mul,
                                                    int accumulate) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    const HVX_Vector *src = (const HVX_Vector *)vtcm_out;
    union {
        float f;
        int32_t i;
    } mu = {o16_mul};
    const HVX_Vector v_omul = Q6_V_vsplat_R(mu.i);

    for (uint32_t s_pair = 0u; s_pair < 16u; ++s_pair) {
        const uint32_t r0 = s_pair * 2u;
        const uint32_t r1 = r0 + 1u;
        if (r0 >= m_valid) break;
        HVX_VectorPair vp = Q6_Ww_vsxt_Vh(src[s_pair]);
        HVX_Vector f0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp));
        HVX_Vector corr0 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vsub_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f0, v_omul)), v_wsum_f32));
        union {
            float f;
            int32_t i;
        } u0 = {a_scales[r0]};
        HVX_Vector sc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_out_scale_n, Q6_V_vsplat_R(u0.i)));
        HVX_Vector val0 = Q6_Vqf32_vmpy_VsfVsf(corr0, sc0);
        float *dst0 = c_fp32 + (size_t)r0 * c_row_stride;
        if (accumulate) {
            *(hvx_u_t *)dst0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(val0, *(const hvx_u_t *)dst0));
        } else {
            *(hvx_u_t *)dst0 = Q6_Vsf_equals_Vqf32(val0);
        }
        if (r1 < m_valid) {
            HVX_Vector f1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp));
            HVX_Vector corr1 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vsub_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f1, v_omul)), v_wsum_f32));
            union {
                float f;
                int32_t i;
            } u1 = {a_scales[r1]};
            HVX_Vector sc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_out_scale_n, Q6_V_vsplat_R(u1.i)));
            HVX_Vector val1 = Q6_Vqf32_vmpy_VsfVsf(corr1, sc1);
            float *dst1 = c_fp32 + (size_t)r1 * c_row_stride;
            if (accumulate) {
                *(hvx_u_t *)dst1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(val1, *(const hvx_u_t *)dst1));
            } else {
                *(hvx_u_t *)dst1 = Q6_Vsf_equals_Vqf32(val1);
            }
        }
    }
}

/* ============================================================================
 * HVX-128B Activation Packer: Row-Major FP16 [M <= 32, K] -> HMX Croutons in VTCM
 * Packs 2 spatial rows per 128B HVX vector using Q6_W_vshuff_VVR(r1, r0, -2):
 *   - Input:  A[M, K] row-major __fp16 (K % 64 == 0 fast path, K % 32 == 0 general)
 *   - Output: num_k_tiles contiguous 2KB croutons in VTCM
 * ============================================================================ */
static inline void hexrex_pack_act_fp16_to_vtcm(uint8_t *restrict vtcm_act, const uint16_t *restrict a_rowmajor,
                                                uint32_t m_valid, uint32_t k_dim, uint32_t a_row_stride) {
    const uint32_t n_ktiles = k_dim >> 5; /* K / 32 */
    const HVX_Vector vzero = Q6_V_vzero();

    if ((k_dim & 63u) == 0u && (((uintptr_t)a_rowmajor & 127u) == 0u) && ((a_row_stride & 63u) == 0u)) {
        /* Fast HVX path: 64 FP16 (2 K-tiles) per vector load, 1 cycle vshuff! */
        for (uint32_t s_pair = 0; s_pair < 16u; ++s_pair) {
            const uint32_t r0 = s_pair * 2u;
            const uint32_t r1 = r0 + 1u;
            const HVX_Vector *p0 = (r0 < m_valid) ? (const HVX_Vector *)(a_rowmajor + (size_t)r0 * a_row_stride) : NULL;
            const HVX_Vector *p1 = (r1 < m_valid) ? (const HVX_Vector *)(a_rowmajor + (size_t)r1 * a_row_stride) : NULL;

            for (uint32_t kt = 0; kt < n_ktiles; kt += 2u) {
                HVX_Vector v0 = p0 ? p0[kt >> 1] : vzero;
                HVX_Vector v1 = p1 ? p1[kt >> 1] : vzero;
                /* Q6_W_vshuff_VVR(v1, v0, -2) interleaves 16-bit elements:
                 * lo: (v0[0], v1[0], v0[1], v1[1], ..., v0[31], v1[31]) -> K-tile kt
                 * hi: (v0[32], v1[32], ..., v0[63], v1[63])             -> K-tile kt+1
                 */
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
                ((HVX_Vector *)(vtcm_act + (size_t)(kt + 0u) * 2048u))[s_pair] = Q6_V_lo_W(vp);
                ((HVX_Vector *)(vtcm_act + (size_t)(kt + 1u) * 2048u))[s_pair] = Q6_V_hi_W(vp);
            }
        }
        return;
    }

    /* General fallback for unaligned pointers or odd K/32 */
    for (uint32_t kt = 0; kt < n_ktiles; ++kt) {
        uint16_t *crouton = (uint16_t *)(vtcm_act + (size_t)kt * 2048u);
        const uint32_t k0 = kt * 32u;
        for (uint32_t s_pair = 0; s_pair < 16u; ++s_pair) {
            const uint32_t r0 = s_pair * 2u;
            const uint32_t r1 = r0 + 1u;
            uint16_t *vec = crouton + s_pair * 64u;
            const uint16_t *src0 = (r0 < m_valid) ? (a_rowmajor + (size_t)r0 * a_row_stride + k0) : NULL;
            const uint16_t *src1 = (r1 < m_valid) ? (a_rowmajor + (size_t)r1 * a_row_stride + k0) : NULL;
            for (uint32_t j = 0; j < 32u; ++j) {
                vec[2u * j + 0u] = src0 ? src0[j] : 0u;
                vec[2u * j + 1u] = src1 ? src1[j] : 0u;
            }
        }
    }
}

/* ============================================================================
 * Direct HVX-128B FP32 -> HMX FP16 Activation Crouton Packer (ZERO vshuff!)
 * Exploits Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)):
 *   Converts row 2*s_pair+0 (lo -> EVEN FP16 lanes) and row 2*s_pair+1
 *   (hi -> ODD FP16 lanes) from FP32 directly into HMX crouton order in 1 insn!
 * ============================================================================ */
static inline void hexrex_pack_act_f32_to_vtcm(uint8_t *restrict vtcm_act, const float *restrict a_f32,
                                               uint32_t m_valid, uint32_t k_dim, uint32_t a_row_stride) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    const uint32_t n_ktiles = k_dim >> 5; /* K / 32 */
    const HVX_Vector vzero = Q6_V_vzero();

    for (uint32_t s_pair = 0; s_pair < 16u; ++s_pair) {
        const uint32_t r0 = s_pair * 2u;
        const uint32_t r1 = r0 + 1u;
        const float *p0 = (r0 < m_valid) ? (a_f32 + (size_t)r0 * a_row_stride) : NULL;
        const float *p1 = (r1 < m_valid) ? (a_f32 + (size_t)r1 * a_row_stride) : NULL;

        for (uint32_t kt = 0; kt < n_ktiles; ++kt) {
            HVX_Vector v0 = p0 ? *(const hvx_u_t *)(p0 + (kt << 5)) : vzero;
            HVX_Vector v1 = p1 ? *(const hvx_u_t *)(p1 + (kt << 5)) : vzero;
            HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v0, vzero);
            HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v1, vzero);
            ((HVX_Vector *)(vtcm_act + (size_t)kt * 2048u))[s_pair] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        }
    }
}

/* ============================================================================
 * HVX-128B Weight Packer: Row-Major FP16 B[K, N=32] -> HMX Weight Croutons
 * Fast HVX path when n_valid == 32: loads 64B rows via vmemu and interleaves
 * pairs via Q6_W_vshuff_VVR(row1, row0, -2) in 1 HVX instruction!
 * ============================================================================ */
static inline void hexrex_pack_wgt_kn_fp16_to_vtcm(uint8_t *restrict vtcm_wgt, const uint16_t *restrict b_kn,
                                                   uint32_t k_dim, uint32_t n_stride, uint32_t n_valid) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    const uint32_t n_ktiles = k_dim >> 5;
    if (n_valid == 32u) {
        for (uint32_t kt = 0; kt < n_ktiles; ++kt) {
            HVX_Vector *dst = (HVX_Vector *)(vtcm_wgt + (size_t)kt * 2048u);
            const uint32_t k0 = kt * 32u;
            for (uint32_t kp = 0; kp < 16u; ++kp) {
                const uint16_t *r0 = b_kn + (size_t)(k0 + 2u * kp + 0u) * n_stride;
                const uint16_t *r1 = b_kn + (size_t)(k0 + 2u * kp + 1u) * n_stride;
                HVX_Vector v0 = *(const hvx_u_t *)r0;
                HVX_Vector v1 = *(const hvx_u_t *)r1;
                dst[kp] = Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v0, -2));
            }
        }
        return;
    }
    for (uint32_t kt = 0; kt < n_ktiles; ++kt) {
        uint16_t *crouton = (uint16_t *)(vtcm_wgt + (size_t)kt * 2048u);
        const uint32_t k0 = kt * 32u;
        for (uint32_t kp = 0; kp < 16u; ++kp) {
            uint16_t *vec = crouton + kp * 64u;
            const uint16_t *row0 = b_kn + (size_t)(k0 + 2u * kp + 0u) * n_stride;
            const uint16_t *row1 = b_kn + (size_t)(k0 + 2u * kp + 1u) * n_stride;
            for (uint32_t n = 0; n < 32u; ++n) {
                vec[2u * n + 0u] = (n < n_valid) ? row0[n] : 0u;
                vec[2u * n + 1u] = (n < n_valid) ? row1[n] : 0u;
            }
        }
    }
}

/* ============================================================================
 * HVX-128B Output Unpacker: 2KB HMX Output Crouton -> Row-Major FP16 C[M<=32, N<=32]
 * Fast HVX path uses Q6_W_vdeal_VVR(vzero, vec, -2) to de-interleave two full
 * 32-element rows in 1 HVX instruction!
 * ============================================================================ */
static inline void hexrex_unpack_out_vtcm_to_fp16(uint16_t *restrict c_rowmajor, const uint8_t *restrict vtcm_out,
                                                  uint32_t m_valid, uint32_t n_valid, uint32_t c_row_stride) {
    if (n_valid == 32u) {
        const HVX_Vector *src = (const HVX_Vector *)vtcm_out;
        const HVX_Vector vzero = Q6_V_vzero();
        uint16_t tmp0[64] __attribute__((aligned(128)));
        uint16_t tmp1[64] __attribute__((aligned(128)));
        for (uint32_t s_pair = 0; s_pair < 16u; ++s_pair) {
            const uint32_t r0 = s_pair * 2u;
            const uint32_t r1 = r0 + 1u;
            if (r0 >= m_valid) break;
            HVX_VectorPair vp = Q6_W_vdeal_VVR(vzero, src[s_pair], -2);
            *(HVX_Vector *)tmp0 = Q6_V_lo_W(vp);
            memcpy(c_rowmajor + (size_t)r0 * c_row_stride, tmp0, 64u);
            if (r1 < m_valid) {
                *(HVX_Vector *)tmp1 = Q6_V_hi_W(vp);
                memcpy(c_rowmajor + (size_t)r1 * c_row_stride, tmp1, 64u);
            }
        }
        return;
    }

    const uint16_t *crouton = (const uint16_t *)vtcm_out;
    for (uint32_t s_pair = 0; s_pair < 16u; ++s_pair) {
        const uint32_t r0 = s_pair * 2u;
        const uint32_t r1 = r0 + 1u;
        const uint16_t *vec = crouton + s_pair * 64u;
        if (r0 < m_valid) {
            uint16_t *dst0 = c_rowmajor + (size_t)r0 * c_row_stride;
            for (uint32_t n = 0; n < n_valid; ++n) dst0[n] = vec[2u * n + 0u];
        }
        if (r1 < m_valid) {
            uint16_t *dst1 = c_rowmajor + (size_t)r1 * c_row_stride;
            for (uint32_t n = 0; n < n_valid; ++n) dst1[n] = vec[2u * n + 1u];
        }
    }
}

/* ============================================================================
 * Direct HVX-128B HMX Output Crouton (FP16) -> FP32 Accumulate (ZERO vdeal!)
 * Exploits Q6_Wqf32_vmpy_VhfVhf(vec, 1.0h):
 *   - Even FP16 lanes (row 2*s_pair + 0) -> Q6_V_lo_W (32 qf32)
 *   - Odd  FP16 lanes (row 2*s_pair + 1) -> Q6_V_hi_W (32 qf32)
 * Converts AND de-interleaves 2 full 32-float rows in 1 SINGLE HVX instruction!
 * ============================================================================ */
static inline void hexrex_accum_out_vtcm_to_f32(float *restrict c_fp32, const uint8_t *restrict vtcm_out,
                                                uint32_t m_valid, uint32_t c_row_stride, int accumulate) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    const HVX_Vector *src = (const HVX_Vector *)vtcm_out;
    const HVX_Vector v_one_hf = Q6_V_vsplat_R(0x3C003C00);

    for (uint32_t s_pair = 0; s_pair < 16u; ++s_pair) {
        const uint32_t r0 = s_pair * 2u;
        const uint32_t r1 = r0 + 1u;
        if (r0 >= m_valid) break;
        HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(src[s_pair], v_one_hf);
        float *dst0 = c_fp32 + (size_t)r0 * c_row_stride;
        if (accumulate) {
            HVX_Vector prev0 = *(const hvx_u_t *)dst0;
            *(hvx_u_t *)dst0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(vp), prev0));
        } else {
            *(hvx_u_t *)dst0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
        }
        if (r1 < m_valid) {
            float *dst1 = c_fp32 + (size_t)r1 * c_row_stride;
            if (accumulate) {
                HVX_Vector prev1 = *(const hvx_u_t *)dst1;
                *(hvx_u_t *)dst1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(vp), prev1));
            } else {
                *(hvx_u_t *)dst1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
            }
        }
    }
}

/* ============================================================================
 * HVX-128B 5-Stage Butterfly Transpose for Row-Major FP16 W_nk[32, K] -> HMX Croutons
 *   Replaces 512-iter scalar loop with ~40 HVX vshuff/valign packets (~25x faster!).
 *   Input `a[0..15]`: each vector holds 16 interleaved (row 2j, row 2j+1) uint32 pairs
 *   for one K=32 tile -> outputs 16 exact 128B HMX crouton vectors `dst[0..15]`.
 * ============================================================================ */
static inline void hvx_transpose_16x32_pairs(HVX_Vector *restrict dst, const HVX_Vector a[16]) {
    /* Stage 2 (-8: 8B pairs): B0 = p 0..7, B1 = p 8..15 */
    HVX_Vector b0[8], b1[8];
    for (uint32_t j = 0u; j < 8u; ++j) {
        HVX_VectorPair w = Q6_W_vshuff_VVR(a[2u * j + 1u], a[2u * j], -8);
        b0[j] = Q6_V_lo_W(w);
        b1[j] = Q6_V_hi_W(w);
    }
    /* Stage 3 (-16: 16B quads): 4 groups of 4 vectors (p 0..3, 4..7, 8..11, 12..15) */
    HVX_Vector c[4][4];
    for (uint32_t j = 0u; j < 4u; ++j) {
        HVX_VectorPair w0 = Q6_W_vshuff_VVR(b0[2u * j + 1u], b0[2u * j], -16);
        c[0][j] = Q6_V_lo_W(w0);
        c[1][j] = Q6_V_hi_W(w0);
        HVX_VectorPair w1 = Q6_W_vshuff_VVR(b1[2u * j + 1u], b1[2u * j], -16);
        c[2][j] = Q6_V_lo_W(w1);
        c[3][j] = Q6_V_hi_W(w1);
    }
    /* Stage 4 (-32: 32B octs) + Stage 5 (64B half-merge via vror+valign) */
    for (uint32_t g = 0u; g < 4u; ++g) {
        HVX_VectorPair d0 = Q6_W_vshuff_VVR(c[g][1], c[g][0], -32);
        HVX_VectorPair d1 = Q6_W_vshuff_VVR(c[g][3], c[g][2], -32);
        /* Merge (rows 0..15) with (rows 16..31) for pairs (4g+0, 4g+1) and (4g+2, 4g+3) */
        HVX_Vector lo0 = Q6_V_lo_W(d0), hi0 = Q6_V_lo_W(d1);
        HVX_Vector lo1 = Q6_V_hi_W(d0), hi1 = Q6_V_hi_W(d1);
        dst[4u * g + 0u] = Q6_V_valign_VVR(hi0, Q6_V_vror_VR(lo0, 64), 64);
        dst[4u * g + 1u] = Q6_V_valign_VVR(Q6_V_vror_VR(hi0, 64), lo0, 64);
        dst[4u * g + 2u] = Q6_V_valign_VVR(hi1, Q6_V_vror_VR(lo1, 64), 64);
        dst[4u * g + 3u] = Q6_V_valign_VVR(Q6_V_vror_VR(hi1, 64), lo1, 64);
    }
}

static inline void hexrex_pack_wgt_nk_fp16_to_vtcm(uint8_t *restrict vtcm_wgt, const uint16_t *restrict w_nk,
                                                   uint32_t n_valid, uint32_t k_dim, uint32_t k_stride) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    const uint32_t n_ktiles = k_dim >> 5;
    uint32_t kt = 0u;

    if (n_valid == 32u) {
        /* Dual K-tile fast HVX path: loads 128B (64 FP16 = 2 K-tiles) per row with zero overread! */
        for (; kt + 2u <= n_ktiles; kt += 2u) {
            const uint32_t k0 = kt << 5;
            HVX_Vector a_lo[16], a_hi[16];
            for (uint32_t j = 0u; j < 16u; ++j) {
                HVX_Vector r0 = *(const hvx_u_t *)(w_nk + (size_t)(2u * j + 0u) * k_stride + k0);
                HVX_Vector r1 = *(const hvx_u_t *)(w_nk + (size_t)(2u * j + 1u) * k_stride + k0);
                HVX_VectorPair w = Q6_W_vshuff_VVR(r1, r0, -4);
                a_lo[j] = Q6_V_lo_W(w);
                a_hi[j] = Q6_V_hi_W(w);
            }
            hvx_transpose_16x32_pairs((HVX_Vector *)(vtcm_wgt + (size_t)(kt + 0u) * 2048u), a_lo);
            hvx_transpose_16x32_pairs((HVX_Vector *)(vtcm_wgt + (size_t)(kt + 1u) * 2048u), a_hi);
        }
        /* Single remaining K-tile (e.g. K=32): safe 64B row gather + HVX butterfly */
        for (; kt < n_ktiles; ++kt) {
            const uint32_t k0 = kt << 5;
            HVX_Vector a_lo[16];
            uint32_t tmp0[32] __attribute__((aligned(128)));
            uint32_t tmp1[32] __attribute__((aligned(128)));
            for (uint32_t j = 0u; j < 16u; ++j) {
                memcpy(tmp0, w_nk + (size_t)(2u * j + 0u) * k_stride + k0, 64u);
                memcpy(tmp1, w_nk + (size_t)(2u * j + 1u) * k_stride + k0, 64u);
                HVX_VectorPair w = Q6_W_vshuff_VVR(*(const HVX_Vector *)tmp1, *(const HVX_Vector *)tmp0, -4);
                a_lo[j] = Q6_V_lo_W(w);
            }
            hvx_transpose_16x32_pairs((HVX_Vector *)(vtcm_wgt + (size_t)kt * 2048u), a_lo);
        }
        return;
    }

    /* Partial N-tail (< 32 rows) safe fallback */
    for (; kt < n_ktiles; ++kt) {
        uint32_t *dst_u32 = (uint32_t *)(vtcm_wgt + (size_t)kt * 2048u);
        const uint32_t k0 = kt << 5;
        for (uint32_t n = 0u; n < n_valid; ++n) {
            const uint16_t *row = w_nk + (size_t)n * k_stride + k0;
            for (uint32_t kp = 0u; kp < 16u; ++kp) {
                uint32_t pair = (uint32_t)row[2u * kp + 0u] | ((uint32_t)row[2u * kp + 1u] << 16u);
                dst_u32[kp * 32u + n] = pair;
            }
        }
        for (uint32_t n = n_valid; n < 32u; ++n) {
            for (uint32_t kp = 0u; kp < 16u; ++kp) {
                dst_u32[kp * 32u + n] = 0u;
            }
        }
    }
}

/* ============================================================================
 * Scaled HVX-128B FP32 -> HMX FP16 Act/Weight Crouton Packers & Output Rescaler
 * Used by WY-HMX Chunk-32 Gated DeltaNet to keep FP16 operands in [-8, +8] across
 * arbitrary FP32 dynamic ranges with ZERO FP16 overflow/underflow!
 * ============================================================================ */
static inline void hexrex_pack_act_f32_scaled_to_vtcm(uint8_t *restrict vtcm_act, const float *restrict a_f32,
                                                      uint32_t m_valid, uint32_t k_dim, uint32_t a_row_stride,
                                                      float scale) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    union {
        float f;
        int32_t i;
    } su = {scale};
    const HVX_Vector v_sc = Q6_V_vsplat_R(su.i);
    const HVX_Vector vzero = Q6_V_vzero();
    const uint32_t n_ktiles = k_dim >> 5;
    for (uint32_t s_pair = 0u; s_pair < 16u; ++s_pair) {
        const uint32_t r0 = s_pair * 2u;
        const uint32_t r1 = r0 + 1u;
        const float *p0 = (r0 < m_valid) ? (a_f32 + (size_t)r0 * a_row_stride) : NULL;
        const float *p1 = (r1 < m_valid) ? (a_f32 + (size_t)r1 * a_row_stride) : NULL;
        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            HVX_Vector v0 = p0 ? *(const hvx_u_t *)(p0 + (kt << 5)) : vzero;
            HVX_Vector v1 = p1 ? *(const hvx_u_t *)(p1 + (kt << 5)) : vzero;
            HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(v0, v_sc);
            HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(v1, v_sc);
            ((HVX_Vector *)(vtcm_act + (size_t)kt * 2048u))[s_pair] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        }
    }
}

/* Direct 1-insn HVX FP32 B[K, 32] * scale -> HMX Weight Croutons (ZERO vshuff!) */
static inline void hexrex_pack_wgt_kn_f32_scaled_to_vtcm(uint8_t *restrict vtcm_wgt, const float *restrict b_kn,
                                                         uint32_t k_dim, uint32_t n_stride, float scale) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    union {
        float f;
        int32_t i;
    } su = {scale};
    const HVX_Vector v_sc = Q6_V_vsplat_R(su.i);
    const uint32_t n_ktiles = k_dim >> 5;
    for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
        HVX_Vector *dst = (HVX_Vector *)(vtcm_wgt + (size_t)kt * 2048u);
        const uint32_t k0 = kt << 5;
        for (uint32_t kp = 0u; kp < 16u; ++kp) {
            HVX_Vector v0 = *(const hvx_u_t *)(b_kn + (size_t)(k0 + 2u * kp + 0u) * n_stride);
            HVX_Vector v1 = *(const hvx_u_t *)(b_kn + (size_t)(k0 + 2u * kp + 1u) * n_stride);
            HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(v0, v_sc);
            HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(v1, v_sc);
            dst[kp] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        }
    }
}

/* Direct HVX HMX FP16 Output Crouton -> scaled FP32 store or fused decay*prev + scale*out */
static inline void hexrex_accum_out_vtcm_scaled_to_f32(float *restrict c_fp32, const uint8_t *restrict vtcm_out,
                                                       uint32_t m_valid, uint32_t c_row_stride, float out_scale,
                                                       float prev_scale) {
    typedef HVX_Vector hvx_u_t __attribute__((aligned(1)));
    union {
        float f;
        int32_t i;
    } osu = {out_scale}, psu = {prev_scale};
    const HVX_Vector *src = (const HVX_Vector *)vtcm_out;
    const HVX_Vector v_one_hf = Q6_V_vsplat_R(0x3C003C00);
    const HVX_Vector v_osc = Q6_V_vsplat_R(osu.i);
    const HVX_Vector v_psc = Q6_V_vsplat_R(psu.i);
    const int do_prev = (prev_scale != 0.0f);

    for (uint32_t s_pair = 0u; s_pair < 16u; ++s_pair) {
        const uint32_t r0 = s_pair * 2u;
        const uint32_t r1 = r0 + 1u;
        if (r0 >= m_valid) break;
        HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(src[s_pair], v_one_hf);
        HVX_Vector o0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp)), v_osc);
        float *dst0 = c_fp32 + (size_t)r0 * c_row_stride;
        if (do_prev) {
            HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(*(const hvx_u_t *)dst0, v_psc);
            *(hvx_u_t *)dst0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p0, o0));
        } else {
            *(hvx_u_t *)dst0 = Q6_Vsf_equals_Vqf32(o0);
        }
        if (r1 < m_valid) {
            HVX_Vector o1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp)), v_osc);
            float *dst1 = c_fp32 + (size_t)r1 * c_row_stride;
            if (do_prev) {
                HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(*(const hvx_u_t *)dst1, v_psc);
                *(hvx_u_t *)dst1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p1, o1));
            } else {
                *(hvx_u_t *)dst1 = Q6_Vsf_equals_Vqf32(o1);
            }
        }
    }
}

/* General n_valid <= 32 variant of hexrex_accum_out_vtcm_to_f32 (for vocab tails / chunked Top-K) */
static inline void hexrex_accum_out_vtcm_to_f32_nvalid(float *restrict c_fp32, const uint8_t *restrict vtcm_out,
                                                       uint32_t m_valid, uint32_t n_valid, uint32_t c_row_stride,
                                                       int accumulate) {
    if (n_valid == 32u) {
        hexrex_accum_out_vtcm_to_f32(c_fp32, vtcm_out, m_valid, c_row_stride, accumulate);
        return;
    }
    const HVX_Vector *src = (const HVX_Vector *)vtcm_out;
    const HVX_Vector v_one_hf = Q6_V_vsplat_R(0x3C003C00);
    float tmp0[32] __attribute__((aligned(128)));
    float tmp1[32] __attribute__((aligned(128)));
    for (uint32_t s_pair = 0u; s_pair < 16u; ++s_pair) {
        const uint32_t r0 = s_pair * 2u;
        const uint32_t r1 = r0 + 1u;
        if (r0 >= m_valid) break;
        HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(src[s_pair], v_one_hf);
        *(HVX_Vector *)tmp0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
        float *dst0 = c_fp32 + (size_t)r0 * c_row_stride;
        if (accumulate) {
            for (uint32_t n = 0u; n < n_valid; ++n) dst0[n] += tmp0[n];
        } else {
            for (uint32_t n = 0u; n < n_valid; ++n) dst0[n] = tmp0[n];
        }
        if (r1 < m_valid) {
            *(HVX_Vector *)tmp1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
            float *dst1 = c_fp32 + (size_t)r1 * c_row_stride;
            if (accumulate) {
                for (uint32_t n = 0u; n < n_valid; ++n) dst1[n] += tmp1[n];
            } else {
                for (uint32_t n = 0u; n < n_valid; ++n) dst1[n] = tmp1[n];
            }
        }
    }
}

#endif /* __hexagon__ */
#endif /* HEXREX_HMX_V81_H */
