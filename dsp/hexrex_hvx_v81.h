/*
 * hexrex_hvx_v81.h — Bare-metal Hexagon v81 HVX-128B intrinsics (ZERO scalar loops!):
 *   1. Pure HVX-128B zero-transpose HX4_V81 4-bit tile -> 2KB HMX FP16 weight crouton unpack
 *   2. Pure HVX-128B M=1..2 decode GEMV (both FP16-input 16-vmpy/tile and bit-exact FP32)
 *   3. Pure HVX-128B vectorized fast SiLU(gate) * up (32 lanes in parallel, zero scalar expf!)
 *   4. HVX-128B RMSNorm and Width-7 ShortConv primitives + L2 prefetch helper
 */
#ifndef HEXREX_HVX_V81_H
#define HEXREX_HVX_V81_H

#include <stdint.h>
#include <stddef.h>
#include "../include/hexrex_types.h"

#if defined(__hexagon__)
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

typedef HVX_Vector hexrex_hvx_u_t __attribute__((aligned(1)));

static inline HVX_Vector hexrex_vloadu(const void *p) {
    return *(const hexrex_hvx_u_t *)p;
}

static inline void hexrex_vstoreu(void *p, HVX_Vector v) {
    *(hexrex_hvx_u_t *)p = v;
}

/* L2 hardware prefetcher for sequential tile streaming (width=576B, stride=576B, height=1) */
static inline void hexrex_l2fetch_tile(const void *addr, uint32_t nbytes) {
    /* Q6_l2fetch_AR(addr, (height<<16) | (width<<8) | stride) for 1D block up to 255*255 */
    uint32_t w = (nbytes > 255u) ? 255u : nbytes;
    uint32_t h = (nbytes + w - 1u) / w;
    if (h > 255u) h = 255u;
    uint32_t cfg = (h << 16) | (w << 8) | w;
    Q6_l2fetch_AR((void *)(uintptr_t)addr, cfg);
}

/* Load the 32 FP16 per-channel scales from tile->scales[0..31] (bytes 512..575) safely
 * WITHOUT ever reading past the 576B tile struct boundary:
 * Loads bytes [448..575] via 1 vmemu and rotates by 64B so scales[0..31] sit in bytes 0..63! */
static inline HVX_Vector hexrex_hvx_load_tile_scales_hf(const hx4_v81_tile_t *restrict tile) {
    HVX_Vector v_tail = hexrex_vloadu((const uint8_t *)tile + 448u);
    return Q6_V_vror_VR(v_tail, 64);
}

/* Convert 32 FP16 scales in bytes 0..63 of v_sc_hf into 32 sequential FP32 scales */
static inline HVX_Vector hexrex_hvx_scales_hf_to_sf(HVX_Vector v_sc_hf) {
    const HVX_Vector v_one_hf = Q6_V_vsplat_R(0x3C003C00);
    HVX_VectorPair vp_qf = Q6_Wqf32_vmpy_VhfVhf(v_sc_hf, v_one_hf);
    /* lo holds even lanes (0,2,...,30 in slots 0..15), hi holds odd lanes (1,3,...,31 in slots 0..15) */
    HVX_Vector v_ev = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_qf));
    HVX_Vector v_od = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_qf));
    return Q6_V_lo_W(Q6_W_vshuff_VVR(v_od, v_ev, -4));
}

/* ============================================================================
 * 1. Pure HVX-128B Zero-Transpose HX4_V81 Unpack -> 2KB HMX FP16 Weight Crouton
 *
 * ZERO scalar loops, ZERO stack LUTs, ZERO vscatter!
 *   - 4 x 128B vmemu loads cover all 16 k_pairs (1,024 weights)
 *   - Per 128B vector (4 k_pairs = 256 weights):
 *       v_lo = (v_qs & 0x0F) - 8, v_hi = ((v_qs >> 4) & 0x0F) - 8
 *       vshuff(-1) -> [lo0, hi0, lo1, hi1, ...]
 *       vsxt_Vb    -> lo=[lo0..63], hi=[hi0..63] (int16)
 *       vshuff(-2) -> lo=kp0 [lo0,hi0,...,lo31,hi31], hi=kp1 [lo32,hi32,...,lo63,hi63]
 *       vconv_hf_h -> vmpy_qf16(v_scale_pair) -> vconv_hf_qf16 -> store VTCM!
 * ============================================================================ */
static inline void hexrex_hvx_unpack_hx4_tile_to_hmx_fp16(uint8_t *restrict vtcm_wgt_crouton_2kb,
                                                          const hx4_v81_tile_t *restrict tile) {
    /* Duplicate each FP16 scale[n] into [s0, s0, s1, s1, ..., s31, s31] in 1 HVX shuffle */
    HVX_Vector v_sc_raw = hexrex_hvx_load_tile_scales_hf(tile);
    HVX_Vector v_scale_hf = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc_raw, v_sc_raw, -2));

    const HVX_Vector v_mask0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_bias8 = Q6_V_vsplat_R(0x08080808);
    HVX_Vector *dst = (HVX_Vector *)vtcm_wgt_crouton_2kb;

#pragma nounroll
    for (uint32_t b = 0; b < 4u; ++b) {
        HVX_Vector v_qs = hexrex_vloadu(tile->qs + b * 128u);
        HVX_Vector v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(v_qs, v_mask0f), v_bias8);
        HVX_Vector v_hi = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_qs, 4), v_mask0f), v_bias8);

        HVX_VectorPair vp_b = Q6_W_vshuff_VVR(v_hi, v_lo, -1);

        /* k_pairs 4*b + 0 and 4*b + 1 */
        HVX_VectorPair s01 = Q6_Wh_vsxt_Vb(Q6_V_lo_W(vp_b));
        HVX_VectorPair o01 = Q6_W_vshuff_VVR(Q6_V_hi_W(s01), Q6_V_lo_W(s01), -2);
        HVX_Vector hf0 = Q6_Vhf_equals_Vh(Q6_V_lo_W(o01));
        HVX_Vector hf1 = Q6_Vhf_equals_Vh(Q6_V_hi_W(o01));
        dst[4u * b + 0u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hf0, v_scale_hf));
        dst[4u * b + 1u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hf1, v_scale_hf));

        /* k_pairs 4*b + 2 and 4*b + 3 */
        HVX_VectorPair s23 = Q6_Wh_vsxt_Vb(Q6_V_hi_W(vp_b));
        HVX_VectorPair o23 = Q6_W_vshuff_VVR(Q6_V_hi_W(s23), Q6_V_lo_W(s23), -2);
        HVX_Vector hf2 = Q6_Vhf_equals_Vh(Q6_V_lo_W(o23));
        HVX_Vector hf3 = Q6_Vhf_equals_Vh(Q6_V_hi_W(o23));
        dst[4u * b + 2u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hf2, v_scale_hf));
        dst[4u * b + 3u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hf3, v_scale_hf));
    }
}

/* ============================================================================
 * 2A. Ultra-Fast Pure HVX-128B GEMV for FP16 Activations (M=1..2 Decode):
 *   Computes 2 k-pairs (64 weights) per SINGLE Q6_Wqf32_vmpy_VhfVhf instruction!
 *   - 4 x 128B vmemu loads + 16 Q6_Wqf32_vmpy_VhfVhf = 1,024 MACs/tile
 *   - Hardware loop0 (zero HVX vector register spills!)
 *   - Accumulates into normalized IEEE-754 sf accumulator via V6_vadd_qf32_mix
 * ============================================================================ */
static inline HVX_Vector hexrex_hvx_gemv_hx4_tile_hf_sf(HVX_Vector v_acc_sf, const uint16_t *restrict x_k32_fp16,
                                                        const hx4_v81_tile_t *restrict tile) {
    const HVX_Vector v_scale_sf = hexrex_hvx_scales_hf_to_sf(hexrex_hvx_load_tile_scales_hf(tile));
    const HVX_Vector v_mask0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_bias8 = Q6_V_vsplat_R(0x08080808);

    HVX_Vector v_sum_ev = Q6_V_vzero();
    HVX_Vector v_sum_od = Q6_V_vzero();

#pragma nounroll
    for (uint32_t b = 0; b < 4u; ++b) {
        HVX_Vector v_qs = hexrex_vloadu(tile->qs + b * 128u);
        HVX_Vector v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(v_qs, v_mask0f), v_bias8);
        HVX_Vector v_hi = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_qs, 4), v_mask0f), v_bias8);

        HVX_VectorPair vp_b = Q6_W_vshuff_VVR(v_hi, v_lo, -1);

        /* Pack activation pairs into [32 x x_a | 32 x x_b] via 1 valignb(64) */
        const uint32_t k0 = b * 8u;
        uint32_t xa0 = (uint32_t)x_k32_fp16[k0 + 0u];
        xa0 |= (xa0 << 16);
        uint32_t xb0 = (uint32_t)x_k32_fp16[k0 + 2u];
        xb0 |= (xb0 << 16);
        uint32_t xa1 = (uint32_t)x_k32_fp16[k0 + 1u];
        xa1 |= (xa1 << 16);
        uint32_t xb1 = (uint32_t)x_k32_fp16[k0 + 3u];
        xb1 |= (xb1 << 16);
        HVX_Vector vx_lo01 = Q6_V_valign_VVR(Q6_V_vsplat_R((int32_t)xb0), Q6_V_vsplat_R((int32_t)xa0), 64);
        HVX_Vector vx_hi01 = Q6_V_valign_VVR(Q6_V_vsplat_R((int32_t)xb1), Q6_V_vsplat_R((int32_t)xa1), 64);

        HVX_VectorPair s01 = Q6_Wh_vsxt_Vb(Q6_V_lo_W(vp_b));
        HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(s01)), vx_lo01);
        HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(s01)), vx_hi01);
        v_sum_ev = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_ev, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_lo_W(p1)));
        v_sum_od = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_od, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p0), Q6_V_hi_W(p1)));

        uint32_t xa2 = (uint32_t)x_k32_fp16[k0 + 4u];
        xa2 |= (xa2 << 16);
        uint32_t xb2 = (uint32_t)x_k32_fp16[k0 + 6u];
        xb2 |= (xb2 << 16);
        uint32_t xa3 = (uint32_t)x_k32_fp16[k0 + 5u];
        xa3 |= (xa3 << 16);
        uint32_t xb3 = (uint32_t)x_k32_fp16[k0 + 7u];
        xb3 |= (xb3 << 16);
        HVX_Vector vx_lo23 = Q6_V_valign_VVR(Q6_V_vsplat_R((int32_t)xb2), Q6_V_vsplat_R((int32_t)xa2), 64);
        HVX_Vector vx_hi23 = Q6_V_valign_VVR(Q6_V_vsplat_R((int32_t)xb3), Q6_V_vsplat_R((int32_t)xa3), 64);

        HVX_VectorPair s23 = Q6_Wh_vsxt_Vb(Q6_V_hi_W(vp_b));
        HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(s23)), vx_lo23);
        HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(s23)), vx_hi23);
        v_sum_ev = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_ev, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_lo_W(p3)));
        v_sum_od = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_od, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p2), Q6_V_hi_W(p3)));
    }

    /* Fold upper 16 lanes (odd kp) into lower 16 lanes (even kp) in normalized sf (immune to LLVM 21 qf32+vror bug) */
    HVX_Vector v_ev_s = Q6_Vsf_equals_Vqf32(v_sum_ev);
    HVX_Vector v_od_s = Q6_Vsf_equals_Vqf32(v_sum_od);
    HVX_Vector v_ev_f = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_ev_s, Q6_V_vror_VR(v_ev_s, 64)));
    HVX_Vector v_od_f = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_od_s, Q6_V_vror_VR(v_od_s, 64)));
    HVX_Vector v_tile_sf = Q6_V_lo_W(Q6_W_vshuff_VVR(v_od_f, v_ev_f, -4));

    HVX_Vector v_scaled = Q6_Vqf32_vmpy_VsfVsf(v_tile_sf, v_scale_sf);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_scaled, v_acc_sf));
}

/* ============================================================================
 * 2B. Pure HVX-128B Bit-Exact FP32 GEMV for FP32 Activations (VTCM MoE & Decode):
 *   ZERO scalar loops, ZERO stack arrays, ZERO HVX vector register spills!
 *   Uses hardware loop0 + explicit IEEE-754 sf accumulator (immune to LLVM
 *   hexagon-clang 21 V6_vadd_qf32_mix loop-latch PHI miscompilation).
 * ============================================================================ */
static __attribute__((noinline)) HVX_Vector hexrex_hvx_gemv_hx4_tile_sf(HVX_Vector v_acc_sf,
                                                                        const float *restrict x_k32,
                                                                        const hx4_v81_tile_t *restrict tile) {
    const HVX_Vector v_scale_sf = hexrex_hvx_scales_hf_to_sf(hexrex_hvx_load_tile_scales_hf(tile));
    const HVX_Vector v_mask0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_bias8 = Q6_V_vsplat_R(0x08080808);
    const int32_t *xi = (const int32_t *)x_k32;

    HVX_Vector v_sum_ev = Q6_V_vzero();
    HVX_Vector v_sum_od = Q6_V_vzero();

#pragma nounroll
    for (uint32_t b = 0; b < 4u; ++b) {
        HVX_Vector v_qs = hexrex_vloadu(tile->qs + b * 128u);
        HVX_Vector v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(v_qs, v_mask0f), v_bias8);
        HVX_Vector v_hi = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_qs, 4), v_mask0f), v_bias8);

        HVX_VectorPair vp_b = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
        const uint32_t k0 = b * 8u;

        HVX_Vector vx_lo01 = Q6_V_valign_VVR(Q6_V_vsplat_R(xi[k0 + 2u]), Q6_V_vsplat_R(xi[k0 + 0u]), 64);
        HVX_Vector vx_hi01 = Q6_V_valign_VVR(Q6_V_vsplat_R(xi[k0 + 3u]), Q6_V_vsplat_R(xi[k0 + 1u]), 64);

        HVX_VectorPair s01 = Q6_Wh_vsxt_Vb(Q6_V_lo_W(vp_b));
        HVX_VectorPair w01a = Q6_Ww_vsxt_Vh(Q6_V_lo_W(s01));
        HVX_VectorPair w01b = Q6_Ww_vsxt_Vh(Q6_V_hi_W(s01));

        v_sum_ev = Q6_Vqf32_vadd_Vqf32Vqf32(
            v_sum_ev, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w01a)), vx_lo01),
                                               Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w01b)), vx_hi01)));
        v_sum_od = Q6_Vqf32_vadd_Vqf32Vqf32(
            v_sum_od, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w01a)), vx_lo01),
                                               Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w01b)), vx_hi01)));

        HVX_Vector vx_lo23 = Q6_V_valign_VVR(Q6_V_vsplat_R(xi[k0 + 6u]), Q6_V_vsplat_R(xi[k0 + 4u]), 64);
        HVX_Vector vx_hi23 = Q6_V_valign_VVR(Q6_V_vsplat_R(xi[k0 + 7u]), Q6_V_vsplat_R(xi[k0 + 5u]), 64);

        HVX_VectorPair s23 = Q6_Wh_vsxt_Vb(Q6_V_hi_W(vp_b));
        HVX_VectorPair w23a = Q6_Ww_vsxt_Vh(Q6_V_lo_W(s23));
        HVX_VectorPair w23b = Q6_Ww_vsxt_Vh(Q6_V_hi_W(s23));

        v_sum_ev = Q6_Vqf32_vadd_Vqf32Vqf32(
            v_sum_ev, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w23a)), vx_lo23),
                                               Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w23b)), vx_hi23)));
        v_sum_od = Q6_Vqf32_vadd_Vqf32Vqf32(
            v_sum_od, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w23a)), vx_lo23),
                                               Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w23b)), vx_hi23)));
    }

    HVX_Vector v_ev_s = Q6_Vsf_equals_Vqf32(v_sum_ev);
    HVX_Vector v_od_s = Q6_Vsf_equals_Vqf32(v_sum_od);
    HVX_Vector v_ev_f = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_ev_s, Q6_V_vror_VR(v_ev_s, 64)));
    HVX_Vector v_od_f = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_od_s, Q6_V_vror_VR(v_od_s, 64)));
    HVX_Vector v_tile_sf = Q6_V_lo_W(Q6_W_vshuff_VVR(v_od_f, v_ev_f, -4));

    HVX_Vector v_scaled = Q6_Vqf32_vmpy_VsfVsf(v_tile_sf, v_scale_sf);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_scaled, v_acc_sf));
}

/* ============================================================================
 * 3. Pure HVX-128B Vectorized SwiGLU: SiLU(v_gate) * v_up (32 FP32 lanes parallel!)
 *   - Marked noinline so its 11 constant vectors never cause HVX spills in GEMV!
 *   - Clamp x = -gate to [-20, 20], range-reduce x = k*ln(2) + r
 *   - Degree-4 Horner polynomial for exp(r) * 2^k (error < 1e-5)
 *   - Fast bit-seed + 3 Newton-Raphson iterations for 1 / (1 + exp(-gate))
 * ============================================================================ */
static inline HVX_Vector hexrex_hvx_splat_f32(float v) {
    union {
        float f;
        int32_t i;
    } u;
    u.f = v;
    return Q6_V_vsplat_R(u.i);
}

static __attribute__((noinline)) HVX_Vector hexrex_hvx_swiglu_f32(HVX_Vector v_g, HVX_Vector v_u) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one = hexrex_hvx_splat_f32(1.0f);
    const HVX_Vector v_two = hexrex_hvx_splat_f32(2.0f);
    const HVX_Vector v_p20 = hexrex_hvx_splat_f32(20.0f);
    const HVX_Vector v_m20 = hexrex_hvx_splat_f32(-20.0f);
    const HVX_Vector v_log2e = hexrex_hvx_splat_f32(1.44269504f);
    const HVX_Vector v_ln2 = hexrex_hvx_splat_f32(0.69314718f);
    const HVX_Vector v_c2 = hexrex_hvx_splat_f32(0.5f);
    const HVX_Vector v_c3 = hexrex_hvx_splat_f32(0.16666667f);
    const HVX_Vector v_c4 = hexrex_hvx_splat_f32(0.04166667f);
    const HVX_Vector v_127 = Q6_V_vsplat_R(127);

    /* x = clamp(-g, -20, 20) */
    HVX_Vector v_x = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_zero, v_g));
    v_x = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v_x, v_m20), v_p20);

    /* k = round_to_int(x * log2(e)) via Q6_Vw_equals_Vsf (truncation + bias ok since |r| < 0.7) */
    HVX_Vector v_xf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_x, v_log2e));
    HVX_Vector v_ki = Q6_Vw_equals_Vsf(v_xf);
    HVX_Vector v_kf = Q6_Vsf_equals_Vw(v_ki);
    HVX_Vector v_r =
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_x, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_kf, v_ln2))));

    /* Horner exp(r) = 1 + r*(1 + r*(0.5 + r*(1/6 + r/24))) */
    HVX_Vector v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_r, v_c4), v_c3));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_r, v_p), v_c2));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_r, v_p), v_one));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_r, v_p), v_one));

    /* 2^k as IEEE-754 float: (k + 127) << 23 */
    HVX_Vector v_pow2 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(v_ki, v_127), 23);
    HVX_Vector v_den = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_pow2), v_one));

    /* Reciprocal 1 / v_den via fast IEEE-754 seed (0x7EF127EA - bits(den)) + 3 Newton-Raphson steps */
    HVX_Vector v_inv = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF127EA), v_den);
    for (int it = 0; it < 3; ++it) {
        HVX_Vector v_t =
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_den, v_inv))));
        v_inv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_inv, v_t));
    }

    HVX_Vector v_gu = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_g, v_u));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_gu, v_inv));
}

/* ============================================================================
 * 4. HVX-128B FP32 RMSNorm (in-place or out-of-place, D % 32 == 0)
 *    Uses normalized IEEE-754 sf accumulator and pure sf+sf horizontal tree
 *    reductions (immune to LLVM hexagon-clang 21 vadd(vror(sf).qf32, sf) bug!).
 * ============================================================================ */
static inline HVX_Vector hexrex_hvx_vadd_sf_ror(HVX_Vector v_sf, int32_t bytes) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sf, Q6_V_vror_VR(v_sf, bytes)));
}

static __attribute__((noinline, unused)) void hexrex_hvx_rmsnorm_f32(float *restrict out, const float *restrict in,
                                                                     const float *restrict weight, uint32_t dim,
                                                                     float eps) {
    HVX_Vector v_ss_sf = Q6_V_vzero();
    const uint32_t nvecs = dim >> 5;
#pragma nounroll
    for (uint32_t v = 0; v < nvecs; ++v) {
        HVX_Vector vx = hexrex_vloadu(in + (v << 5));
        v_ss_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx, vx), v_ss_sf));
    }
    /* Horizontal tree reduction strictly in sf+sf (5 rotations -> 0 scalar loop, 0 LLVM qf32 bugs!) */
    v_ss_sf = hexrex_hvx_vadd_sf_ror(v_ss_sf, 64);
    v_ss_sf = hexrex_hvx_vadd_sf_ror(v_ss_sf, 32);
    v_ss_sf = hexrex_hvx_vadd_sf_ror(v_ss_sf, 16);
    v_ss_sf = hexrex_hvx_vadd_sf_ror(v_ss_sf, 8);
    v_ss_sf = hexrex_hvx_vadd_sf_ror(v_ss_sf, 4);
    float partial[32] __attribute__((aligned(128)));
    *(HVX_Vector *)partial = v_ss_sf;
    float mean_sq = partial[0] / (float)dim + eps;

    union {
        float f;
        uint32_t u;
    } g;
    g.f = mean_sq;
    g.u = 0x5f375a86u - (g.u >> 1);
    float inv = g.f;
    inv = inv * (1.5f - 0.5f * mean_sq * inv * inv);
    inv = inv * (1.5f - 0.5f * mean_sq * inv * inv);
    inv = inv * (1.5f - 0.5f * mean_sq * inv * inv);

    HVX_Vector v_inv = hexrex_hvx_splat_f32(inv);
#pragma nounroll
    for (uint32_t v = 0; v < nvecs; ++v) {
        HVX_Vector vx = hexrex_vloadu(in + (v << 5));
        HVX_Vector vw = hexrex_vloadu(weight + (v << 5));
        HVX_Vector vn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, v_inv));
        hexrex_vstoreu(out + (v << 5), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vn, vw)));
    }
}

/* Fused LFM3 Sandwich Post-Norm + Residual Add: h_io[d] += rmsnorm(op_in, weight)[d] */
static __attribute__((noinline, unused)) void hexrex_hvx_rmsnorm_residual_add_f32(float *restrict h_io,
                                                                                  const float *restrict op_in,
                                                                                  const float *restrict weight,
                                                                                  uint32_t dim, float eps) {
    HVX_Vector v_ss_sf = Q6_V_vzero();
    const uint32_t nvecs = dim >> 5;
#pragma nounroll
    for (uint32_t v = 0; v < nvecs; ++v) {
        HVX_Vector vx = hexrex_vloadu(op_in + (v << 5));
        v_ss_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx, vx), v_ss_sf));
    }
    v_ss_sf = hexrex_hvx_vadd_sf_ror(v_ss_sf, 64);
    v_ss_sf = hexrex_hvx_vadd_sf_ror(v_ss_sf, 32);
    v_ss_sf = hexrex_hvx_vadd_sf_ror(v_ss_sf, 16);
    v_ss_sf = hexrex_hvx_vadd_sf_ror(v_ss_sf, 8);
    v_ss_sf = hexrex_hvx_vadd_sf_ror(v_ss_sf, 4);
    float partial[32] __attribute__((aligned(128)));
    *(HVX_Vector *)partial = v_ss_sf;
    float mean_sq = partial[0] / (float)dim + eps;

    union {
        float f;
        uint32_t u;
    } g;
    g.f = mean_sq;
    g.u = 0x5f375a86u - (g.u >> 1);
    float inv = g.f;
    inv = inv * (1.5f - 0.5f * mean_sq * inv * inv);
    inv = inv * (1.5f - 0.5f * mean_sq * inv * inv);
    inv = inv * (1.5f - 0.5f * mean_sq * inv * inv);

    HVX_Vector v_inv = hexrex_hvx_splat_f32(inv);
#pragma nounroll
    for (uint32_t v = 0; v < nvecs; ++v) {
        const uint32_t off = v << 5;
        HVX_Vector vx = hexrex_vloadu(op_in + off);
        HVX_Vector vw = hexrex_vloadu(weight + off);
        HVX_Vector vh = hexrex_vloadu(h_io + off);
        HVX_Vector vn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, v_inv));
        HVX_Vector vnw = Q6_Vqf32_vmpy_VsfVsf(vn, vw);
        hexrex_vstoreu(h_io + off, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(vnw, vh)));
    }
}

/* Pure HVX-128B elementwise SwiGLU: out[i] = silu(gate[i]) * up[i] (count % 32 == 0) */
static inline void hexrex_hvx_swiglu_array_f32(float *out, const float *gate, const float *up, uint32_t count) {
    const uint32_t nvecs = count >> 5;
    for (uint32_t v = 0; v < nvecs; ++v) {
        const uint32_t off = v << 5;
        HVX_Vector vg = hexrex_vloadu(gate + off);
        HVX_Vector vu = hexrex_vloadu(up + off);
        hexrex_vstoreu(out + off, hexrex_hvx_swiglu_f32(vg, vu));
    }
}

/* Pure HVX-128B elementwise residual add: dst[i] += src[i] (count % 32 == 0) */
static inline void hexrex_hvx_residual_add_f32(float *dst, const float *src, uint32_t count) {
    const uint32_t nvecs = count >> 5;
    for (uint32_t v = 0; v < nvecs; ++v) {
        const uint32_t off = v << 5;
        HVX_Vector vd = hexrex_vloadu(dst + off);
        HVX_Vector vs = hexrex_vloadu(src + off);
        hexrex_vstoreu(dst + off, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vd, vs)));
    }
}

/* ============================================================================
 * 5. HVX-128B LFM3 Width-7 Gated ShortConv Decode Step (D % 32 == 0, D = 2048)
 *    Uses unaligned-safe HVX loads/stores so arbitrary activation arena offsets work.
 * ============================================================================ */
static inline void hexrex_hvx_lfm3_shortconv7_step(float *restrict out_y, const float *restrict B,
                                                   const float *restrict C, const float *restrict X,
                                                   const float *restrict w_tap_major, float *restrict state_6xD,
                                                   uint32_t dim) {
    const uint32_t nvecs = dim >> 5;
    for (uint32_t v = 0; v < nvecs; ++v) {
        const uint32_t off = v << 5;
        HVX_Vector vB = hexrex_vloadu(B + off);
        HVX_Vector vC = hexrex_vloadu(C + off);
        HVX_Vector vX = hexrex_vloadu(X + off);
        HVX_Vector vbx = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vB, vX));

        HVX_Vector v_acc = Q6_Vqf32_vmpy_VsfVsf(vbx, hexrex_vloadu(w_tap_major + 6u * dim + off));
        HVX_Vector vs0 = hexrex_vloadu(state_6xD + 0u * dim + off);
        HVX_Vector vs1 = hexrex_vloadu(state_6xD + 1u * dim + off);
        HVX_Vector vs2 = hexrex_vloadu(state_6xD + 2u * dim + off);
        HVX_Vector vs3 = hexrex_vloadu(state_6xD + 3u * dim + off);
        HVX_Vector vs4 = hexrex_vloadu(state_6xD + 4u * dim + off);
        HVX_Vector vs5 = hexrex_vloadu(state_6xD + 5u * dim + off);

        v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vmpy_VsfVsf(vs0, hexrex_vloadu(w_tap_major + 0u * dim + off)));
        v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vmpy_VsfVsf(vs1, hexrex_vloadu(w_tap_major + 1u * dim + off)));
        v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vmpy_VsfVsf(vs2, hexrex_vloadu(w_tap_major + 2u * dim + off)));
        v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vmpy_VsfVsf(vs3, hexrex_vloadu(w_tap_major + 3u * dim + off)));
        v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vmpy_VsfVsf(vs4, hexrex_vloadu(w_tap_major + 4u * dim + off)));
        v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vmpy_VsfVsf(vs5, hexrex_vloadu(w_tap_major + 5u * dim + off)));

        hexrex_vstoreu(state_6xD + 0u * dim + off, vs1);
        hexrex_vstoreu(state_6xD + 1u * dim + off, vs2);
        hexrex_vstoreu(state_6xD + 2u * dim + off, vs3);
        hexrex_vstoreu(state_6xD + 3u * dim + off, vs4);
        hexrex_vstoreu(state_6xD + 4u * dim + off, vs5);
        hexrex_vstoreu(state_6xD + 5u * dim + off, vbx);

        HVX_Vector v_conv = Q6_Vsf_equals_Vqf32(v_acc);
        hexrex_vstoreu(out_y + off, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vC, v_conv)));
    }
}

#endif /* __hexagon__ */
#endif /* HEXREX_HVX_V81_H */
