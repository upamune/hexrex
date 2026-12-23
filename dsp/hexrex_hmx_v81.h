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
 * Core Hexagon v81 HMX W8A8 INT8 Matrix Multiply (2x K-density: 32x64 tiles)
 *   activation.ub (uint8, zp=128) x weight.b (int8) -> 32-bit int accumulator
 * ============================================================================ */
static inline void hexrex_hmx_clracc_int(void) {
    __asm__ __volatile__("mxclracc\n" ::: "memory");
}

static inline void hexrex_hmx_mac_u8s8_32x64(const void *act_vtcm, const void *wgt_vtcm, uint32_t num_k64_tiles) {
    const uint32_t act_ctrl = (num_k64_tiles * 2048u) - 1u;
    const uint32_t wgt_ctrl = ((num_k64_tiles * 2048u - 128u) & ~127u) | 0x7Fu;
    __asm__ __volatile__("{\n"
                         "    activation.ub = mxmem(%0, %1):deep\n"
                         "    weight.b = mxmem(%2, %3)\n"
                         "}\n"
                         :
                         : "r"(act_vtcm), "r"(act_ctrl), "r"(wgt_vtcm), "r"(wgt_ctrl)
                         : "memory");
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
 * Row-Major FP16 Weight Packer: W_nk[n_valid <= 32, K] -> HMX Weight Croutons
 * Used by HMX FP16 linear (conv.out_proj, k_proj, v_proj) & NPU lm_head!
 * Since (k=2*kp, k=2*kp+1) are adjacent in W_nk[n, k], each pair is a single
 * uint32_t transposed directly into single-cycle VTCM SRAM!
 * ============================================================================ */
static inline void hexrex_pack_wgt_nk_fp16_to_vtcm(uint8_t *restrict vtcm_wgt, const uint16_t *restrict w_nk,
                                                   uint32_t n_valid, uint32_t k_dim, uint32_t k_stride) {
    const uint32_t n_ktiles = k_dim >> 5;
    for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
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
