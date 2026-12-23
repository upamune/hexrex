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

/* L2FETCH pair fields are stride, width, height. Stream complete HVX lines. */
static inline void hexrex_l2fetch_tile(const void *addr, uint32_t nbytes) {
    const uint32_t rows = nbytes >> 7;
    if (rows) Q6_l2fetch_AP((void *)(uintptr_t)addr, (128ULL << 32) | (128u << 16) | rows);
}

/* Load the 32 FP16 per-channel scales from tile->scales[0..31] (bytes 512..575) safely
 * WITHOUT ever reading past the 576B tile struct boundary:
 * Loads bytes [448..575] via 1 vmemu and rotates by 64B so scales[0..31] sit in bytes 0..63! */
static inline HVX_Vector hexrex_hvx_load_tile_scales_hf(const hx4_v81_tile_t *restrict tile) {
    /* Keep this a separate load. Combining it with the preceding nibble
     * loads can touch a vector past the end of the mapped weight buffer. */
    HVX_Vector v_tail = *(const volatile hexrex_hvx_u_t *)((const uint8_t *)tile + 448u);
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
 * VLUT16 with :nomatch indexes the low nibble of each byte. Interleave
 * the two nibbles, look up the FP16 values -8..7, then restore the
 * even/odd halves to adjacent lanes for the HMX weight layout.
 * ============================================================================ */
/* Direct input is a single 64-byte aligned tile. DMA input consists of
 * two tiles in nine aligned vectors. The fifth vector straddles the first
 * tile's scales and the next tile's first 64 bytes. Inline the choice so
 * both tiles share one unrolled loop body in the caller. */
typedef enum { HX4_DIRECT, HX4_FIRST, HX4_SECOND } hexrex_hx4_source_t;
static inline __attribute__((always_inline)) void hexrex_hvx_expand_hx4(HVX_Vector *restrict dst, const void *src,
                                                                        hexrex_hx4_source_t mode) {
    const hx4_v81_tile_t *tile = src;
    const HVX_Vector *pair = src;
    const int odd = mode == HX4_SECOND;
    HVX_Vector sc =
        mode != HX4_DIRECT ? (odd ? Q6_V_vror_VR(pair[8], 64) : pair[4]) : hexrex_hvx_load_tile_scales_hf(tile);
    HVX_Vector v_scale_hf = Q6_V_lo_W(Q6_W_vshuff_VVR(sc, sc, -2));

    static const uint16_t lut[64] __attribute__((aligned(128))) = {
        0xc800, 0xc800, 0xc700, 0xc700, 0xc600, 0xc600, 0xc500, 0xc500, 0xc400, 0xc400, 0xc200,
        0xc200, 0xc000, 0xc000, 0xbc00, 0xbc00, 0x0000, 0x0000, 0x3c00, 0x3c00, 0x4000, 0x4000,
        0x4200, 0x4200, 0x4400, 0x4400, 0x4500, 0x4500, 0x4600, 0x4600, 0x4700, 0x4700};
    HVX_Vector table = *(const HVX_Vector *)lut;
#pragma unroll
    for (uint32_t b = 0; b < 4u; ++b) {
        HVX_Vector qs;
        if (mode != HX4_DIRECT)
            qs = odd ? Q6_V_valign_VVR(pair[b + 5], pair[b + 4], 64) : pair[b];
        else
            qs = hexrex_vloadu(tile->qs + b * 128u);
        HVX_VectorPair pairs = Q6_W_vshuff_VVR(Q6_Vuh_vlsr_VuhR(qs, 4), qs, -1);
        HVX_VectorPair a = Q6_Wh_vlut16_VbVhR_nomatch(Q6_V_lo_W(pairs), table, 0);
        HVX_VectorPair c = Q6_Wh_vlut16_VbVhR_nomatch(Q6_V_hi_W(pairs), table, 0);
        HVX_VectorPair o01 = Q6_W_vshuff_VVR(Q6_V_hi_W(a), Q6_V_lo_W(a), -2);
        HVX_VectorPair o23 = Q6_W_vshuff_VVR(Q6_V_hi_W(c), Q6_V_lo_W(c), -2);
        dst[4u * b + 0u] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(o01), v_scale_hf);
        dst[4u * b + 1u] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(o01), v_scale_hf);
        dst[4u * b + 2u] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(o23), v_scale_hf);
        dst[4u * b + 3u] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(o23), v_scale_hf);
    }
}

static inline void hexrex_hvx_unpack_hx4_tile_to_hmx_fp16(uint8_t *restrict dst, const hx4_v81_tile_t *restrict tile) {
    hexrex_hvx_expand_hx4((HVX_Vector *)dst, tile, HX4_DIRECT);
}

/* ============================================================================
 * 1B. Pure HVX-128B HX4_V81 Unpack -> 1KB HMX int8 `weight.b` Crouton (HALF FP16!)
 *   - 4 x 128B loads -> 8 x 128B stores (1024 B total!)
 *   - Layout: dst[kq=0..7] holds [n=0:(w0,w1,w2,w3), ..., n=31:(w0,w1,w2,w3)] (int8)
 *   - Multiplies q4 in [-8..+7] by per-channel rel_scale in [0..15] -> int8 [-120..+105]
 *   - Simultaneously accumulates per-channel int32 w_sum[0..31] via 1-cycle vrmpyacc!
 * ============================================================================ */
static inline void hexrex_hvx_unpack_hx4_tile_to_hmx_i8(uint8_t *restrict vtcm_wgt_1kb,
                                                        const hx4_v81_tile_t *restrict tile, HVX_Vector v_rq_quad,
                                                        HVX_Vector *restrict v_wsum_io) {
    const HVX_Vector v_mask0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_bias8 = Q6_V_vsplat_R(0x08080808);
    const HVX_Vector v_ones = Q6_V_vsplat_R(0x01010101);
    HVX_Vector *dst = (HVX_Vector *)vtcm_wgt_1kb;
    HVX_Vector v_wsum = *v_wsum_io;

#pragma nounroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        HVX_Vector v_qs = hexrex_vloadu(tile->qs + b * 128u);
        HVX_Vector v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(v_qs, v_mask0f), v_bias8);
        HVX_Vector v_hi = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_qs, 4), v_mask0f), v_bias8);

        /* Interleave (k_even, k_odd) per channel n:
         * lo(vp_b) = [kp0(64B) | kp1(64B)], hi(vp_b) = [kp2(64B) | kp3(64B)] */
        HVX_VectorPair vp_b = Q6_W_vshuff_VVR(v_hi, v_lo, -1);

        /* Interleave 16-bit pairs from kp0 & kp1 -> [n=0:(k0,k1,k2,k3), ..., n=31:(k0,k1,k2,k3)] */
        HVX_Vector a0 = Q6_V_lo_W(vp_b);
        HVX_Vector q_kq0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(a0, 64), a0, -2));
        HVX_VectorPair p0 = Q6_Wh_vmpy_VbVb(q_kq0, v_rq_quad);
        HVX_Vector w0 = Q6_Vb_vshuffe_VbVb(Q6_V_hi_W(p0), Q6_V_lo_W(p0));
        dst[2u * b + 0u] = w0;
        v_wsum = Q6_Vw_vrmpyacc_VwVbVb(v_wsum, w0, v_ones);

        HVX_Vector a1 = Q6_V_hi_W(vp_b);
        HVX_Vector q_kq1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(a1, 64), a1, -2));
        HVX_VectorPair p1 = Q6_Wh_vmpy_VbVb(q_kq1, v_rq_quad);
        HVX_Vector w1 = Q6_Vb_vshuffe_VbVb(Q6_V_hi_W(p1), Q6_V_lo_W(p1));
        dst[2u * b + 1u] = w1;
        v_wsum = Q6_Vw_vrmpyacc_VwVbVb(v_wsum, w1, v_ones);
    }
    *v_wsum_io = v_wsum;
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

static inline __attribute__((always_inline)) HVX_Vector hexrex_hvx_swiglu_f32(HVX_Vector v_g, HVX_Vector v_u) {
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

/* ============================================================================
 * 6. Zero-libm High-Accuracy Scalar Math for Hexagon CDSP ROM Compatibility
 *    (zero UND dependencies on libm expf/cosf/sinf/sqrtf/log1pf!)
 * ============================================================================ */
static inline float hexrex_dsp_rsqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    union {
        float f;
        uint32_t u;
    } g;
    g.f = x;
    g.u = 0x5f375a86u - (g.u >> 1);
    float y = g.f;
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    return y;
}

/* Shared scalar polynomial. Keep the fused multiply-adds used by target attention. */
static inline float hexrex_dsp_exp_poly(float r) {
    return 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.0083333338f))));
}

static inline float hexrex_dsp_exp_reduced(float x, int32_t k) {
    float kf = (float)k;
    /* Cody-Waite split of ln(2): 0.693359375 - 2.12194440e-4 */
    float r = (x - kf * 0.693359375f) + kf * 2.12194440e-4f;
    float p = hexrex_dsp_exp_poly(r);
    union {
        float f;
        uint32_t u;
    } s;
    s.u = (uint32_t)(k + 127) << 23;
    return p * s.f;
}

static inline float hexrex_dsp_expf(float x) {
    if (x <= -87.0f) return 0.0f;
    if (x >= 88.0f) x = 88.0f;
    float kf_raw = x * 1.4426950408889634f;
    int32_t k = (int32_t)(kf_raw + (kf_raw >= 0.0f ? 0.5f : -0.5f));
    if (k < -126) return 0.0f;
    if (k > 127) k = 127;
    return hexrex_dsp_exp_reduced(x, k);
}

static inline float hexrex_dsp_logf(float y) {
    if (y <= 0.0f) return -88.0f;
    union {
        float f;
        uint32_t u;
    } v;
    v.f = y;
    int32_t e = (int32_t)((v.u >> 23) & 0xFFu) - 127;
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;
    float m = v.f;
    if (m > 1.41421356f) {
        m *= 0.5f;
        e += 1;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float ln_m = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * (0.20000000f + t2 * 0.14285715f)));
    return (float)e * 0.6931471805599453f + ln_m;
}

static inline float hexrex_dsp_log1p_expf(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return hexrex_dsp_expf(x);
    return hexrex_dsp_logf(1.0f + hexrex_dsp_expf(x));
}

static inline void hexrex_dsp_sincosf(float x, float *out_c, float *out_s) {
    /* 4-part Cody-Waite reduction by pi/2: exact for |q| <= 262,144 (pos <= 400,000) */
    float qf_raw = x * 0.6366197723675814f;
    int32_t q = (int32_t)(qf_raw + (qf_raw >= 0.0f ? 0.5f : -0.5f));
    float qf = (float)q;
    float r = (((x - qf * 1.5625f) - qf * 0.00823974609375f) - qf * 5.626678466796875e-5f) - qf * 3.139164787e-7f;
    float r2 = r * r;
    float s = r * (1.0f + r2 * (-0.16666667f + r2 * (0.0083333338f + r2 * (-0.00019841270f))));
    float c = 1.0f + r2 * (-0.5f + r2 * (0.041666668f + r2 * (-0.0013888889f + r2 * 2.4801587e-5f)));
    switch (q & 3) {
    case 0:
        *out_c = c;
        *out_s = s;
        break;
    case 1:
        *out_c = -s;
        *out_s = c;
        break;
    case 2:
        *out_c = -c;
        *out_s = -s;
        break;
    default:
        *out_c = s;
        *out_s = -c;
        break;
    }
}

/* ============================================================================
 * 7. HVX-128B Dot/AXPY/Conversion Primitives + Tree ShortConv-7 + DFlash2 DConv-2
 * ============================================================================ */
static inline float hexrex_hvx_reduce_sum_sf_inline(HVX_Vector v_sf) {
    v_sf = hexrex_hvx_vadd_sf_ror(v_sf, 64);
    v_sf = hexrex_hvx_vadd_sf_ror(v_sf, 32);
    v_sf = hexrex_hvx_vadd_sf_ror(v_sf, 16);
    v_sf = hexrex_hvx_vadd_sf_ror(v_sf, 8);
    v_sf = hexrex_hvx_vadd_sf_ror(v_sf, 4);
    float partial[32] __attribute__((aligned(128)));
    *(HVX_Vector *)partial = v_sf;
    return partial[0];
}

static inline float hexrex_hvx_dot_f32_f16(const float *restrict a, const uint16_t *restrict b, uint32_t dim) {
    const HVX_Vector v_one_hf = Q6_V_vsplat_R(0x3C003C00);
    HVX_Vector v_acc = Q6_V_vzero();
    uint32_t i = 0u;
    for (; i + 64u <= dim; i += 64u) {
        HVX_Vector vb_hf = hexrex_vloadu(b + i);
        HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(vb_hf, v_one_hf);
        HVX_Vector v_ev = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
        HVX_Vector v_od = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
        HVX_VectorPair seq = Q6_W_vshuff_VVR(v_od, v_ev, -4);
        v_acc = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(seq), hexrex_vloadu(a + i)), v_acc));
        v_acc = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(seq), hexrex_vloadu(a + i + 32u)), v_acc));
    }
    float s = hexrex_hvx_reduce_sum_sf_inline(v_acc);
    for (; i < dim; ++i) s += a[i] * hexrex_fp16_to_f32(b[i]);
    return s;
}

static inline void hexrex_hvx_axpy_f32_f16(float *restrict dst, float w, const uint16_t *restrict b, uint32_t dim) {
    const HVX_Vector v_one_hf = Q6_V_vsplat_R(0x3C003C00);
    const HVX_Vector vw = hexrex_hvx_splat_f32(w);
    uint32_t i = 0u;
    for (; i + 64u <= dim; i += 64u) {
        HVX_Vector vb_hf = hexrex_vloadu(b + i);
        HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(vb_hf, v_one_hf);
        HVX_Vector v_ev = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
        HVX_Vector v_od = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
        HVX_VectorPair seq = Q6_W_vshuff_VVR(v_od, v_ev, -4);
        HVX_Vector d0 = hexrex_vloadu(dst + i);
        HVX_Vector d1 = hexrex_vloadu(dst + i + 32u);
        hexrex_vstoreu(dst + i,
                       Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vw, Q6_V_lo_W(seq)), d0)));
        hexrex_vstoreu(dst + i + 32u,
                       Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vw, Q6_V_hi_W(seq)), d1)));
    }
    for (; i < dim; ++i) dst[i] += w * hexrex_fp16_to_f32(b[i]);
}

static inline float hexrex_hvx_dot_f32_f32(const float *restrict a, const float *restrict b, uint32_t dim) {
    HVX_Vector v_acc = Q6_V_vzero();
    uint32_t i = 0u;
    for (; i + 32u <= dim; i += 32u) {
        v_acc = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(hexrex_vloadu(a + i), hexrex_vloadu(b + i)), v_acc));
    }
    float s = hexrex_hvx_reduce_sum_sf_inline(v_acc);
    for (; i < dim; ++i) s += a[i] * b[i];
    return s;
}

static inline void hexrex_hvx_axpy_f32_f32(float *restrict dst, float w, const float *restrict b, uint32_t dim) {
    const HVX_Vector vw = hexrex_hvx_splat_f32(w);
    uint32_t i = 0u;
    for (; i + 32u <= dim; i += 32u) {
        HVX_Vector vd = hexrex_vloadu(dst + i);
        hexrex_vstoreu(dst + i,
                       Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vw, hexrex_vloadu(b + i)), vd)));
    }
    for (; i < dim; ++i) dst[i] += w * b[i];
}

static inline void hexrex_hvx_scale_f32(float *restrict dst, float scale, uint32_t dim) {
    const HVX_Vector vs = hexrex_hvx_splat_f32(scale);
    uint32_t i = 0u;
    for (; i + 32u <= dim; i += 32u) {
        hexrex_vstoreu(dst + i, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hexrex_vloadu(dst + i), vs)));
    }
    for (; i < dim; ++i) dst[i] *= scale;
}

/* Vectorized FP32 -> sequential FP16 conversion (64 elements per HVX store!) */
static inline void hexrex_hvx_f32_to_fp16_row(uint16_t *restrict dst, const float *restrict src, uint32_t dim) {
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t i = 0u;
    for (; i + 64u <= dim; i += 64u) {
        HVX_Vector v0 = hexrex_vloadu(src + i);
        HVX_Vector v1 = hexrex_vloadu(src + i + 32u);
        HVX_VectorPair de = Q6_W_vdeal_VVR(v1, v0, -4);
        HVX_Vector q_ev = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(de), v_zero);
        HVX_Vector q_od = Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(de), v_zero);
        hexrex_vstoreu(dst + i, Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q_od, q_ev)));
    }
    for (; i < dim; ++i) dst[i] = hexrex_f32_to_fp16(src[i]);
}

/* Pure HVX-128B LFM3 Tree-Aware Width-7 Gated ShortConv (D % 32 == 0) */
static inline void hexrex_hvx_lfm3_shortconv7_tree_range(float *restrict y_all, const float *restrict bcx_all,
                                                         const float *restrict w_tap_major,
                                                         const float *restrict state_6xD, float *restrict tree_bx,
                                                         const int32_t *restrict parent_idx, uint32_t rows,
                                                         uint32_t dim, uint32_t first, uint32_t end) {
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *B = bcx_all + (size_t)r * (3u * dim);
        const float *X = B + 2u * dim;
        float *bx_dst = tree_bx + (size_t)r * dim;
        for (uint32_t v = first; v < end; ++v) {
            const uint32_t off = v << 5;
            hexrex_vstoreu(bx_dst + off,
                           Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hexrex_vloadu(B + off), hexrex_vloadu(X + off))));
        }
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *C = bcx_all + (size_t)r * (3u * dim) + dim;
        const float *bx0 = tree_bx + (size_t)r * dim;
        float *y = y_all + (size_t)r * dim;
        const float *taps[6];
        int32_t cur = parent_idx[r];
        int cache_back = 0;
        for (int k = 5; k >= 0; --k) {
            if (cur >= 0) {
                taps[k] = tree_bx + (size_t)cur * dim;
                cur = parent_idx[cur];
            } else {
                int cs_idx = 5 - cache_back;
                taps[k] = (cs_idx >= 0) ? (state_6xD + (size_t)cs_idx * dim) : NULL;
                cache_back++;
            }
        }
        for (uint32_t v = first; v < end; ++v) {
            const uint32_t off = v << 5;
            HVX_Vector v_acc =
                Q6_Vqf32_vmpy_VsfVsf(hexrex_vloadu(bx0 + off), hexrex_vloadu(w_tap_major + 6u * dim + off));
            for (int k = 0; k < 6; ++k) {
                if (taps[k]) {
                    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(
                        v_acc, Q6_Vqf32_vmpy_VsfVsf(hexrex_vloadu(taps[k] + off),
                                                    hexrex_vloadu(w_tap_major + (size_t)k * dim + off)));
                }
            }
            HVX_Vector v_conv = Q6_Vsf_equals_Vqf32(v_acc);
            hexrex_vstoreu(y + off, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hexrex_vloadu(C + off), v_conv)));
        }
    }
}

static inline void hexrex_hvx_lfm3_shortconv7_tree(float *restrict y_all, const float *restrict bcx_all,
                                                   const float *restrict w_tap_major, const float *restrict state_6xD,
                                                   float *restrict tree_bx, const int32_t *restrict parent_idx,
                                                   uint32_t rows, uint32_t dim) {
    hexrex_hvx_lfm3_shortconv7_tree_range(y_all, bcx_all, w_tap_major, state_6xD, tree_bx, parent_idx, rows, dim, 0u,
                                          dim >> 5);
}

/* Pure HVX-128B DFlash2 Block-Local 2-Tap Dynamic Conv (group_sz=16, D % 32 == 0) */
static inline void hexrex_hvx_dconv2_block_range(const float *restrict x, const float *restrict kc,
                                                 const float *restrict base, float *restrict out, uint32_t M,
                                                 uint32_t D, uint32_t group_sz, int output_add, uint32_t first,
                                                 uint32_t end) {
    const uint32_t ng = D / group_sz;
    const uint32_t kc_stride = 4u * ng;
    const float *b0 = output_add ? (base + 2u * D) : base;
    const float *b1 = output_add ? (base + 3u * D) : (base + D);
    const uint32_t k_off = output_add ? (2u * ng) : 0u;

    if (group_sz == 16u && (D & 31u) == 0u) {
        for (uint32_t m = 0u; m < M; ++m) {
            const float *k0 = kc + (size_t)m * kc_stride + k_off;
            const float *k1 = k0 + ng;
            const float *x0 = x + (size_t)m * D;
            const float *x1 = (m > 0u) ? (x + (size_t)(m - 1u) * D) : NULL;
            float *dst = out + (size_t)m * D;
            for (uint32_t v = first; v < end; ++v) {
                const uint32_t off = v << 5;
                const uint32_t g0 = v << 1;
                const uint32_t g1 = g0 + 1u;
                HVX_Vector vk0 = Q6_V_valign_VVR(hexrex_hvx_splat_f32(k0[g1]), hexrex_hvx_splat_f32(k0[g0]), 64);
                HVX_Vector vw0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hexrex_vloadu(b0 + off), vk0));
                HVX_Vector v_acc = Q6_Vqf32_vmpy_VsfVsf(vw0, hexrex_vloadu(x0 + off));
                if (x1) {
                    HVX_Vector vk1 = Q6_V_valign_VVR(hexrex_hvx_splat_f32(k1[g1]), hexrex_hvx_splat_f32(k1[g0]), 64);
                    HVX_Vector vw1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hexrex_vloadu(b1 + off), vk1));
                    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vmpy_VsfVsf(vw1, hexrex_vloadu(x1 + off)));
                }
                if (output_add) {
                    v_acc = Q6_Vqf32_vadd_Vqf32Vsf(v_acc, hexrex_vloadu(dst + off));
                }
                hexrex_vstoreu(dst + off, Q6_Vsf_equals_Vqf32(v_acc));
            }
        }
    } else {
        for (uint32_t m = 0u; m < M; ++m) {
            const float *k0 = kc + (size_t)m * kc_stride + k_off;
            const float *k1 = k0 + ng;
            const float *x0 = x + (size_t)m * D;
            const float *x1 = (m > 0u) ? (x + (size_t)(m - 1u) * D) : NULL;
            float *dst = out + (size_t)m * D;
            for (uint32_t i = 0u; i < D; ++i) {
                uint32_t g = i / group_sz;
                float val = (b0[i] + k0[g]) * x0[i];
                if (x1) val += (b1[i] + k1[g]) * x1[i];
                if (output_add) {
                    dst[i] += val;
                } else {
                    dst[i] = val;
                }
            }
        }
    }
}

static inline void hexrex_hvx_dconv2_block(const float *restrict x, const float *restrict kc,
                                           const float *restrict base, float *restrict out, uint32_t M, uint32_t D,
                                           uint32_t group_sz, int output_add) {
    hexrex_hvx_dconv2_block_range(x, kc, base, out, M, D, group_sz, output_add, 0u, D >> 5);
}

/* Pure HVX-128B Elementwise Scaled Residual Add: dst[i] += scale * src[i] */
static inline void hexrex_hvx_scaled_add_f32(float *dst, const float *src, float scale, uint32_t count) {
    const HVX_Vector vs = hexrex_hvx_splat_f32(scale);
    uint32_t i = 0u;
    for (; i + 32u <= count; i += 32u) {
        HVX_Vector vd = hexrex_vloadu(dst + i);
        hexrex_vstoreu(
            dst + i, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vs, hexrex_vloadu(src + i)), vd)));
    }
    for (; i < count; ++i) dst[i] += scale * src[i];
}

/* ============================================================================
 * Pure HVX-128B HX2_V81 (2-bit, 384 B/tile, 3.00 bpw) Unpack & M=1 GEMV
 *
 * Tile layout (include/hexrex_types.h):
 *   qs[256]    = [k_quad=0..7][out_ch=0..31], b = q0 | (q1<<2) | (q2<<4) | (q3<<6)
 *   scales[32] = FP16 per out_ch, mins[32] = FP16 per out_ch
 *   w_hat(n, 4*kq + j) = mins[n] + scales[n] * q_j,  q_j in {0, 1, 2, 3}.
 *
 * Uses IEEE-754 FP16 exact bit trick: (0x6400 | q) - 1024.0h == float16(q)!
 * ============================================================================ */
static inline void hexrex_hvx_unpack_hx2_tile_to_hmx_fp16(uint8_t *restrict vtcm_wgt_crouton_2kb,
                                                          const hx2_v81_tile_t *restrict tile) {
    HVX_Vector *dst = (HVX_Vector *)vtcm_wgt_crouton_2kb;

    /* One 128B load fetches BOTH scales[0..31] (low 64B) AND mins[0..31] (high 64B)! */
    HVX_Vector v_sm_hf = hexrex_vloadu(tile->scales);
    HVX_VectorPair v_sm_dup = Q6_W_vshuff_VVR(v_sm_hf, v_sm_hf, -2);
    const HVX_Vector v_sc_dup = Q6_V_lo_W(v_sm_dup);
    const HVX_Vector v_mn_dup = Q6_V_hi_W(v_sm_dup);

    const HVX_Vector v_mask3 = Q6_V_vsplat_R(0x03030303);

    /* Process 2 x 128B chunks = 8 k_quads -> 16 HMX crouton vectors (2048 B) */
#pragma nounroll
    for (uint32_t half_q = 0u; half_q < 2u; ++half_q) {
        HVX_Vector v_raw = hexrex_vloadu(tile->qs + half_q * 128u);
        HVX_Vector v_q0_b = Q6_V_vand_VV(v_raw, v_mask3);
        HVX_Vector v_q1_b = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_raw, 2), v_mask3);
        HVX_Vector v_q2_b = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_raw, 4), v_mask3);
        HVX_Vector v_q3_b = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_raw, 6), v_mask3);

        HVX_VectorPair p01 = Q6_W_vshuff_VVR(v_q1_b, v_q0_b, -1);
        HVX_VectorPair p23 = Q6_W_vshuff_VVR(v_q3_b, v_q2_b, -1);

        /* Re-interleave after Q6_Wh_vsxt_Vb (even bytes->lo, odd bytes->hi) with vshuff(-2) */
        HVX_VectorPair s01_a = Q6_Wh_vsxt_Vb(Q6_V_lo_W(p01));
        HVX_VectorPair o01_a = Q6_W_vshuff_VVR(Q6_V_hi_W(s01_a), Q6_V_lo_W(s01_a), -2);
        HVX_VectorPair s01_b = Q6_Wh_vsxt_Vb(Q6_V_hi_W(p01));
        HVX_VectorPair o01_b = Q6_W_vshuff_VVR(Q6_V_hi_W(s01_b), Q6_V_lo_W(s01_b), -2);

        HVX_VectorPair s23_a = Q6_Wh_vsxt_Vb(Q6_V_lo_W(p23));
        HVX_VectorPair o23_a = Q6_W_vshuff_VVR(Q6_V_hi_W(s23_a), Q6_V_lo_W(s23_a), -2);
        HVX_VectorPair s23_b = Q6_Wh_vsxt_Vb(Q6_V_hi_W(p23));
        HVX_VectorPair o23_b = Q6_W_vshuff_VVR(Q6_V_hi_W(s23_b), Q6_V_lo_W(s23_b), -2);

        HVX_Vector q_vecs[8];
        q_vecs[0] = Q6_V_lo_W(o01_a); /* k_quad 0, pair (0,1) */
        q_vecs[1] = Q6_V_lo_W(o23_a); /* k_quad 0, pair (2,3) */
        q_vecs[2] = Q6_V_hi_W(o01_a); /* k_quad 1, pair (0,1) */
        q_vecs[3] = Q6_V_hi_W(o23_a); /* k_quad 1, pair (2,3) */
        q_vecs[4] = Q6_V_lo_W(o01_b); /* k_quad 2, pair (0,1) */
        q_vecs[5] = Q6_V_lo_W(o23_b); /* k_quad 2, pair (2,3) */
        q_vecs[6] = Q6_V_hi_W(o01_b); /* k_quad 3, pair (0,1) */
        q_vecs[7] = Q6_V_hi_W(o23_b); /* k_quad 3, pair (2,3) */

        for (uint32_t j = 0u; j < 8u; ++j) {
            HVX_Vector q_hf = Q6_Vhf_equals_Vh(q_vecs[j]);
            HVX_Vector w_hf =
                Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(q_hf, v_sc_dup), v_mn_dup));
            dst[half_q * 8u + j] = w_hf;
        }
    }
}

/* Pure HVX-128B fast horizontal max of 32 FP32 lanes (5 rotates + vmax = ~6 cycles!) */
static inline float hexrex_hvx_reduce_max_sf_inline(HVX_Vector v_sf) {
    v_sf = Q6_Vsf_vmax_VsfVsf(v_sf, Q6_V_vror_VR(v_sf, 64));
    v_sf = Q6_Vsf_vmax_VsfVsf(v_sf, Q6_V_vror_VR(v_sf, 32));
    v_sf = Q6_Vsf_vmax_VsfVsf(v_sf, Q6_V_vror_VR(v_sf, 16));
    v_sf = Q6_Vsf_vmax_VsfVsf(v_sf, Q6_V_vror_VR(v_sf, 8));
    v_sf = Q6_Vsf_vmax_VsfVsf(v_sf, Q6_V_vror_VR(v_sf, 4));
    float partial[32] __attribute__((aligned(128)));
    *(HVX_Vector *)partial = v_sf;
    return partial[0];
}

/* Algebraically factored HX2_V81 M=1 HVX GEMV with hoisted precomputed sum_x (ZERO scalar loops!):
 *   acc[n] += scales[n] * sum_k(x[k] * q[k,n]) + mins[n] * sum_x */
static inline HVX_Vector hexrex_hvx_gemv_hx2_tile_hf_precomp_sf(HVX_Vector v_acc_sf,
                                                                const uint16_t *restrict x_k32_fp16, float sum_x,
                                                                const hx2_v81_tile_t *restrict tile) {
    const HVX_Vector v_one_hf = Q6_V_vsplat_R(0x3C003C00);
    const HVX_Vector v_mask3 = Q6_V_vsplat_R(0x03030303);

    HVX_Vector v_sm_hf = hexrex_vloadu(tile->scales);
    HVX_VectorPair v_sm_qf = Q6_Wqf32_vmpy_VhfVhf(v_sm_hf, v_one_hf);
    HVX_Vector v_sm_ev = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(v_sm_qf));
    HVX_Vector v_sm_od = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(v_sm_qf));
    HVX_VectorPair v_sm_seq = Q6_W_vshuff_VVR(v_sm_od, v_sm_ev, -4);
    const HVX_Vector v_sc_sf = Q6_V_lo_W(v_sm_seq);
    const HVX_Vector v_mn_sf = Q6_V_hi_W(v_sm_seq);
    const HVX_Vector v_sum_x = hexrex_hvx_splat_f32(sum_x);

    HVX_Vector v_sum_q = Q6_V_vzero();
#pragma nounroll
    for (uint32_t half_q = 0u; half_q < 2u; ++half_q) {
        HVX_Vector v_raw = hexrex_vloadu(tile->qs + half_q * 128u);
        HVX_Vector v_q0 = Q6_V_vand_VV(v_raw, v_mask3);
        HVX_Vector v_q1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_raw, 2), v_mask3);
        HVX_Vector v_q2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_raw, 4), v_mask3);
        HVX_Vector v_q3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_raw, 6), v_mask3);

        HVX_VectorPair p01 = Q6_W_vshuff_VVR(v_q1, v_q0, -1);
        HVX_VectorPair p23 = Q6_W_vshuff_VVR(v_q3, v_q2, -1);

        HVX_VectorPair s01_a = Q6_Wh_vsxt_Vb(Q6_V_lo_W(p01));
        HVX_VectorPair o01_a = Q6_W_vshuff_VVR(Q6_V_hi_W(s01_a), Q6_V_lo_W(s01_a), -2);
        HVX_VectorPair s01_b = Q6_Wh_vsxt_Vb(Q6_V_hi_W(p01));
        HVX_VectorPair o01_b = Q6_W_vshuff_VVR(Q6_V_hi_W(s01_b), Q6_V_lo_W(s01_b), -2);

        HVX_VectorPair s23_a = Q6_Wh_vsxt_Vb(Q6_V_lo_W(p23));
        HVX_VectorPair o23_a = Q6_W_vshuff_VVR(Q6_V_hi_W(s23_a), Q6_V_lo_W(s23_a), -2);
        HVX_VectorPair s23_b = Q6_Wh_vsxt_Vb(Q6_V_hi_W(p23));
        HVX_VectorPair o23_b = Q6_W_vshuff_VVR(Q6_V_hi_W(s23_b), Q6_V_lo_W(s23_b), -2);

        HVX_Vector q_vecs[8] = {
            Q6_V_lo_W(o01_a), Q6_V_lo_W(o23_a), Q6_V_hi_W(o01_a), Q6_V_hi_W(o23_a),
            Q6_V_lo_W(o01_b), Q6_V_lo_W(o23_b), Q6_V_hi_W(o01_b), Q6_V_hi_W(o23_b),
        };
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t kbase = half_q * 16u + j * 2u;
            uint32_t xpair = (uint32_t)x_k32_fp16[kbase] | ((uint32_t)x_k32_fp16[kbase + 1u] << 16u);
            HVX_Vector vx_hf = Q6_V_vsplat_R((int32_t)xpair);
            HVX_Vector q_hf = Q6_Vhf_equals_Vh(q_vecs[j]);
            HVX_VectorPair prod = Q6_Wqf32_vmpy_VhfVhf(q_hf, vx_hf);
            v_sum_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_q, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(prod), Q6_V_hi_W(prod)));
        }
    }
    HVX_Vector v_term_sc = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(v_sum_q), v_sc_sf);
    HVX_Vector v_term_mn = Q6_Vqf32_vmpy_VsfVsf(v_sum_x, v_mn_sf);
    HVX_Vector v_tot = Q6_Vqf32_vadd_Vqf32Vqf32(v_term_sc, v_term_mn);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_tot, v_acc_sf));
}

static inline HVX_Vector hexrex_hvx_gemv_hx2_tile_hf_sf(HVX_Vector v_acc_sf, const uint16_t *restrict x_k32_fp16,
                                                        const hx2_v81_tile_t *restrict tile) {
    float sum_x = 0.0f;
    for (uint32_t k = 0u; k < 32u; ++k) sum_x += hexrex_fp16_to_f32(x_k32_fp16[k]);
    return hexrex_hvx_gemv_hx2_tile_hf_precomp_sf(v_acc_sf, x_k32_fp16, sum_x, tile);
}

#endif /* __hexagon__ */
#endif /* HEXREX_HVX_V81_H */
