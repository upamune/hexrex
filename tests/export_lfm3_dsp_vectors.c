/*
 * export_lfm3_dsp_vectors.c — Extracts REAL quantized HX4_V81 + FP16 + F32
 * Layer-0 weights and real token activations from LiquidAI/LFM3-1.7B
 * (models/lfm3-1.7b-hx4.hxr) and computes Host AVX-512 reference outputs for
 * bit-accurate verification inside Qualcomm's official `hexagon-sim` running
 * our production `dsp/hexrex_skel.c` (including full 11-op fused Layer-0
 * Conv+SwiGLU M=1 decode and M=32 HMX prefill over the live C11 SPSC ring!).
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include "../include/hexrex_types.h"
#include "../include/hexrex_hxr.h"

#define VEC_MAGIC 0x4C464D34u /* "LFM4" */
#define VEC_M     32u
#define VEC_N     128u
#define VEC_K     256u

#define L0_M      32u
#define L0_H      128u
#define L0_I      256u
#define L0_CONV_W 7u
#define L0_CONV_S 6u

typedef struct {
    uint32_t magic;
    uint32_t M, N, K;
    uint32_t n_tiles;
    uint32_t l0_m, l0_h, l0_i;
    float norm_eps;
} vec_hdr_t;

static void extract_hx4_subblock(hx4_v81_tile_t *dst, const hxr_tensor_t *src, uint32_t row_tile_off,
                                 uint32_t sub_N_tiles, uint32_t sub_K_tiles) {
    const uint32_t full_K_tiles = src->desc->shape[1] >> 5;
    const hx4_v81_tile_t *w_all = (const hx4_v81_tile_t *)src->data;
    for (uint32_t nt = 0; nt < sub_N_tiles; ++nt) {
        for (uint32_t kt = 0; kt < sub_K_tiles; ++kt) {
            dst[(size_t)nt * sub_K_tiles + kt] = w_all[(size_t)(row_tile_off + nt) * full_K_tiles + kt];
        }
    }
}

static void run_host_layer0_ref(uint32_t M, float eps, const float *h_in, const float *cstate_init,
                                const float *op_norm, const hx4_v81_tile_t *conv_in, const float *conv_w_tap,
                                const uint16_t *conv_out_f16, const float *post_op_norm, const float *ffn_norm,
                                const hx4_v81_tile_t *w1, const hx4_v81_tile_t *w3, const hx4_v81_tile_t *w2,
                                const float *post_ffn_norm, float *h_out, float *cstate_out) {
    const uint32_t H = L0_H;
    const uint32_t I = L0_I;
    float *buf_norm = (float *)calloc((size_t)M * H, sizeof(float));
    float *buf_bcx = (float *)calloc((size_t)M * 3u * H, sizeof(float));
    float *buf_op = (float *)calloc((size_t)M * H, sizeof(float));
    float *buf_ffn1 = (float *)calloc((size_t)M * I, sizeof(float));
    float *buf_ffn3 = (float *)calloc((size_t)M * I, sizeof(float));

    memcpy(h_out, h_in, (size_t)M * H * sizeof(float));
    memcpy(cstate_out, cstate_init, (size_t)L0_CONV_S * H * sizeof(float));

    /* Op 0: operator_norm */
    for (uint32_t r = 0; r < M; ++r) {
        hexrex_rmsnorm_f32(buf_norm + (size_t)r * H, h_out + (size_t)r * H, op_norm, H, eps);
    }

    /* Op 1: conv_in_proj (HX4) */
    hxr_tensor_desc_t d_in = {.dtype = HXR_DTYPE_HX4_V81, .ndim = 2, .shape = {3u * H, H, 0, 0}};
    hxr_tensor_t t_in = {&d_in, conv_in};
    hexrex_linear_f32(NULL, buf_norm, &t_in, buf_bcx, M);

    /* Op 2: ShortConv-7 */
    for (uint32_t r = 0; r < M; ++r) {
        const float *B = buf_bcx + (size_t)r * (3u * H);
        const float *C = B + H;
        const float *X = C + H;
        float *y = buf_norm + (size_t)r * H;
        for (uint32_t d = 0; d < H; ++d) {
            float bx = B[d] * X[d];
            float acc =
                cstate_out[0u * H + d] * conv_w_tap[0u * H + d] + cstate_out[1u * H + d] * conv_w_tap[1u * H + d] +
                cstate_out[2u * H + d] * conv_w_tap[2u * H + d] + cstate_out[3u * H + d] * conv_w_tap[3u * H + d] +
                cstate_out[4u * H + d] * conv_w_tap[4u * H + d] + cstate_out[5u * H + d] * conv_w_tap[5u * H + d] +
                bx * conv_w_tap[6u * H + d];
            cstate_out[0u * H + d] = cstate_out[1u * H + d];
            cstate_out[1u * H + d] = cstate_out[2u * H + d];
            cstate_out[2u * H + d] = cstate_out[3u * H + d];
            cstate_out[3u * H + d] = cstate_out[4u * H + d];
            cstate_out[4u * H + d] = cstate_out[5u * H + d];
            cstate_out[5u * H + d] = bx;
            y[d] = C[d] * acc;
        }
    }

    /* Op 3: conv_out_proj (F16) */
    hxr_tensor_desc_t d_out = {.dtype = HXR_DTYPE_F16, .ndim = 2, .shape = {H, H, 0, 0}};
    hxr_tensor_t t_out = {&d_out, conv_out_f16};
    hexrex_linear_f32(NULL, buf_norm, &t_out, buf_op, M);

    /* Op 4: post_operator_norm + residual */
    for (uint32_t r = 0; r < M; ++r) {
        float *op = buf_op + (size_t)r * H;
        float *h = h_out + (size_t)r * H;
        hexrex_rmsnorm_f32(op, op, post_op_norm, H, eps);
        for (uint32_t d = 0; d < H; ++d) h[d] += op[d];
    }

    /* Op 5: ffn_norm */
    for (uint32_t r = 0; r < M; ++r) {
        hexrex_rmsnorm_f32(buf_norm + (size_t)r * H, h_out + (size_t)r * H, ffn_norm, H, eps);
    }

    /* Op 6 & 7: w1, w3 (HX4) */
    hxr_tensor_desc_t d_w13 = {.dtype = HXR_DTYPE_HX4_V81, .ndim = 2, .shape = {I, H, 0, 0}};
    hxr_tensor_t t_w1 = {&d_w13, w1};
    hxr_tensor_t t_w3 = {&d_w13, w3};
    hexrex_linear_f32(NULL, buf_norm, &t_w1, buf_ffn1, M);
    hexrex_linear_f32(NULL, buf_norm, &t_w3, buf_ffn3, M);

    /* Op 8: SwiGLU */
    for (size_t i = 0; i < (size_t)M * I; ++i) {
        buf_ffn1[i] = hexrex_silu_f32(buf_ffn1[i]) * buf_ffn3[i];
    }

    /* Op 9: w2 (HX4) */
    hxr_tensor_desc_t d_w2 = {.dtype = HXR_DTYPE_HX4_V81, .ndim = 2, .shape = {H, I, 0, 0}};
    hxr_tensor_t t_w2 = {&d_w2, w2};
    hexrex_linear_f32(NULL, buf_ffn1, &t_w2, buf_op, M);

    /* Op 10: post_ffn_norm + residual */
    for (uint32_t r = 0; r < M; ++r) {
        float *op = buf_op + (size_t)r * H;
        float *h = h_out + (size_t)r * H;
        hexrex_rmsnorm_f32(op, op, post_ffn_norm, H, eps);
        for (uint32_t d = 0; d < H; ++d) h[d] += op[d];
    }

    free(buf_norm);
    free(buf_bcx);
    free(buf_op);
    free(buf_ffn1);
    free(buf_ffn3);
}

int main(int argc, char **argv) {
    const char *hxr_path = (argc > 1) ? argv[1] : "models/lfm3-1.7b-hx4.hxr";
    const char *out_path = (argc > 2) ? argv[2] : "build/sim/skel/lfm3_dsp_vectors.bin";

    hxr_file_t hf;
    if (hxr_open(&hf, hxr_path, true) != HEXREX_OK) {
        fprintf(stderr, "[EXPORT] Failed to open %s\n", hxr_path);
        return 1;
    }

    hxr_tensor_t emb, op_norm, post_op_norm, ffn_norm, post_ffn_norm;
    hxr_tensor_t conv_in, conv_w, conv_out, w1, w2, w3;
    if (hxr_find_tensor(&hf, "model.embed_tokens.weight", &emb) != HEXREX_OK ||
        hxr_find_tensor(&hf, "model.layers.0.operator_norm.weight", &op_norm) != HEXREX_OK ||
        hxr_find_tensor(&hf, "model.layers.0.post_operator_norm.weight", &post_op_norm) != HEXREX_OK ||
        hxr_find_tensor(&hf, "model.layers.0.ffn_norm.weight", &ffn_norm) != HEXREX_OK ||
        hxr_find_tensor(&hf, "model.layers.0.post_ffn_norm.weight", &post_ffn_norm) != HEXREX_OK ||
        hxr_find_tensor(&hf, "model.layers.0.conv.in_proj.weight", &conv_in) != HEXREX_OK ||
        hxr_find_tensor(&hf, "model.layers.0.conv.conv.weight", &conv_w) != HEXREX_OK ||
        hxr_find_tensor(&hf, "model.layers.0.conv.out_proj.weight", &conv_out) != HEXREX_OK ||
        hxr_find_tensor(&hf, "model.layers.0.feed_forward.w1.weight", &w1) != HEXREX_OK ||
        hxr_find_tensor(&hf, "model.layers.0.feed_forward.w2.weight", &w2) != HEXREX_OK ||
        hxr_find_tensor(&hf, "model.layers.0.feed_forward.w3.weight", &w3) != HEXREX_OK) {
        fprintf(stderr, "[EXPORT] Missing required LFM3 Layer-0 tensors in %s\n", hxr_path);
        hxr_close(&hf);
        return 1;
    }
    if (w1.desc->dtype != HXR_DTYPE_HX4_V81 || conv_in.desc->dtype != HXR_DTYPE_HX4_V81 ||
        conv_out.desc->dtype != HXR_DTYPE_F16 || w2.desc->dtype != HXR_DTYPE_HX4_V81 ||
        w3.desc->dtype != HXR_DTYPE_HX4_V81) {
        fprintf(stderr, "[EXPORT] Unexpected LFM3 Layer-0 tensor dtypes\n");
        hxr_close(&hf);
        return 1;
    }

    const float eps = (hf.hdr.norm_eps > 0.0f) ? hf.hdr.norm_eps : 1e-5f;

    /* ---- Section A: Legacy exec_batch regression vectors (w1 128x256 + ffn_norm 256) ---- */
    const uint32_t sub_N_tiles = VEC_N >> 5;
    const uint32_t sub_K_tiles = VEC_K >> 5;
    const uint32_t n_tiles = sub_N_tiles * sub_K_tiles;
    hx4_v81_tile_t *w_sub = (hx4_v81_tile_t *)calloc(n_tiles, sizeof(hx4_v81_tile_t));
    extract_hx4_subblock(w_sub, &w1, 0u, sub_N_tiles, sub_K_tiles);

    float *emb_full = (float *)malloc((size_t)emb.desc->shape[1] * sizeof(float));
    float *x_f32 = (float *)malloc((size_t)VEC_M * VEC_K * sizeof(float));
    uint16_t *x_fp16 = (uint16_t *)malloc((size_t)VEC_M * VEC_K * sizeof(uint16_t));
    float *x_fp16_dq = (float *)malloc((size_t)VEC_M * VEC_K * sizeof(float));
    float *norm_w = (float *)malloc((size_t)VEC_K * sizeof(float));
    float *norm_ref = (float *)malloc((size_t)VEC_K * sizeof(float));
    float *y_m32_ref = (float *)malloc((size_t)VEC_M * VEC_N * sizeof(float));
    float *y_m1_ref = (float *)malloc((size_t)VEC_N * sizeof(float));

    memcpy(norm_w, (const float *)ffn_norm.data, VEC_K * sizeof(float));
    for (uint32_t m = 0; m < VEC_M; ++m) {
        uint32_t tok_id = (m * 397u + 100u) % emb.desc->shape[0];
        hexrex_embed_lookup(&emb, tok_id, emb_full);
        for (uint32_t k = 0; k < VEC_K; ++k) {
            float v = emb_full[k];
            x_f32[m * VEC_K + k] = v;
            uint16_t h = hexrex_f32_to_fp16(v);
            x_fp16[m * VEC_K + k] = h;
            x_fp16_dq[m * VEC_K + k] = hexrex_fp16_to_f32(h);
        }
    }
    hexrex_rmsnorm_f32(norm_ref, x_f32, norm_w, VEC_K, eps);
    hxr_tensor_desc_t sub_desc = {.dtype = HXR_DTYPE_HX4_V81, .ndim = 2, .shape = {VEC_N, VEC_K, 0, 0}};
    hxr_tensor_t sub_t = {&sub_desc, (const uint8_t *)w_sub};
    hexrex_linear_f32(NULL, x_fp16_dq, &sub_t, y_m32_ref, VEC_M);
    hexrex_linear_f32(NULL, x_fp16_dq, &sub_t, y_m1_ref, 1u);

    /* ---- Section B: FULL Real LFM3-1.7B Layer-0 11-Op Conv+SwiGLU Sub-Block ---- */
    const uint32_t h_tiles = L0_H >> 5;
    const uint32_t i_tiles = L0_I >> 5;
    const uint32_t full_H_tiles = conv_in.desc->shape[1] >> 5; /* 2048/32 = 64 */

    hx4_v81_tile_t *l0_conv_in = (hx4_v81_tile_t *)calloc(3u * h_tiles * h_tiles, sizeof(hx4_v81_tile_t));
    /* Extract B, C, X slices from real conv.in_proj [6144, 2048] */
    extract_hx4_subblock(l0_conv_in + 0u * h_tiles * h_tiles, &conv_in, 0u * full_H_tiles, h_tiles, h_tiles);
    extract_hx4_subblock(l0_conv_in + 1u * h_tiles * h_tiles, &conv_in, 1u * full_H_tiles, h_tiles, h_tiles);
    extract_hx4_subblock(l0_conv_in + 2u * h_tiles * h_tiles, &conv_in, 2u * full_H_tiles, h_tiles, h_tiles);

    /* Pre-transpose real [2048, 7] conv.conv.weight -> [7, 128] tap-major */
    float l0_conv_w_tap[L0_CONV_W * L0_H];
    const float *cw_src = (const float *)conv_w.data;
    for (uint32_t tap = 0u; tap < L0_CONV_W; ++tap) {
        for (uint32_t d = 0u; d < L0_H; ++d) {
            l0_conv_w_tap[tap * L0_H + d] = cw_src[(size_t)d * L0_CONV_W + tap];
        }
    }

    /* Extract real F16 conv.out_proj [128, 128] */
    uint16_t *l0_conv_out_f16 = (uint16_t *)malloc((size_t)L0_H * L0_H * sizeof(uint16_t));
    const uint16_t *cout_all = (const uint16_t *)conv_out.data;
    const uint32_t cout_stride = conv_out.desc->shape[1];
    for (uint32_t r = 0u; r < L0_H; ++r) {
        memcpy(l0_conv_out_f16 + (size_t)r * L0_H, cout_all + (size_t)r * cout_stride, L0_H * sizeof(uint16_t));
    }

    hx4_v81_tile_t *l0_w1 = (hx4_v81_tile_t *)calloc(i_tiles * h_tiles, sizeof(hx4_v81_tile_t));
    hx4_v81_tile_t *l0_w3 = (hx4_v81_tile_t *)calloc(i_tiles * h_tiles, sizeof(hx4_v81_tile_t));
    hx4_v81_tile_t *l0_w2 = (hx4_v81_tile_t *)calloc(h_tiles * i_tiles, sizeof(hx4_v81_tile_t));
    extract_hx4_subblock(l0_w1, &w1, 0u, i_tiles, h_tiles);
    extract_hx4_subblock(l0_w3, &w3, 0u, i_tiles, h_tiles);
    extract_hx4_subblock(l0_w2, &w2, 0u, h_tiles, i_tiles);

    float *l0_h_in = (float *)malloc((size_t)L0_M * L0_H * sizeof(float));
    for (uint32_t m = 0u; m < L0_M; ++m) {
        memcpy(l0_h_in + (size_t)m * L0_H, x_f32 + (size_t)m * VEC_K, L0_H * sizeof(float));
    }
    float *l0_cstate_init = (float *)malloc((size_t)L0_CONV_S * L0_H * sizeof(float));
    for (uint32_t s = 0u; s < L0_CONV_S; ++s) {
        hexrex_embed_lookup(&emb, (s * 173u + 42u) % emb.desc->shape[0], emb_full);
        for (uint32_t d = 0u; d < L0_H; ++d) {
            l0_cstate_init[s * L0_H + d] = emb_full[d] * 0.25f;
        }
    }

    float *l0_h_out_m1_ref = (float *)malloc(L0_H * sizeof(float));
    float *l0_cs_m1_ref = (float *)malloc((size_t)L0_CONV_S * L0_H * sizeof(float));
    float *l0_h_out_m32_ref = (float *)malloc((size_t)L0_M * L0_H * sizeof(float));
    float *l0_cs_m32_ref = (float *)malloc((size_t)L0_CONV_S * L0_H * sizeof(float));

    run_host_layer0_ref(1u, eps, l0_h_in, l0_cstate_init, (const float *)op_norm.data, l0_conv_in, l0_conv_w_tap,
                        l0_conv_out_f16, (const float *)post_op_norm.data, (const float *)ffn_norm.data, l0_w1, l0_w3,
                        l0_w2, (const float *)post_ffn_norm.data, l0_h_out_m1_ref, l0_cs_m1_ref);

    run_host_layer0_ref(L0_M, eps, l0_h_in, l0_cstate_init, (const float *)op_norm.data, l0_conv_in, l0_conv_w_tap,
                        l0_conv_out_f16, (const float *)post_op_norm.data, (const float *)ffn_norm.data, l0_w1, l0_w3,
                        l0_w2, (const float *)post_ffn_norm.data, l0_h_out_m32_ref, l0_cs_m32_ref);

    FILE *fp = fopen(out_path, "wb");
    if (!fp) {
        perror("fopen");
        return 1;
    }
    vec_hdr_t hdr = {VEC_MAGIC, VEC_M, VEC_N, VEC_K, n_tiles, L0_M, L0_H, L0_I, eps};
    fwrite(&hdr, sizeof(hdr), 1, fp);
    /* Section A */
    fwrite(w_sub, sizeof(hx4_v81_tile_t), n_tiles, fp);
    fwrite(x_fp16, sizeof(uint16_t), VEC_M * VEC_K, fp);
    fwrite(x_f32, sizeof(float), VEC_K, fp);
    fwrite(norm_w, sizeof(float), VEC_K, fp);
    fwrite(norm_ref, sizeof(float), VEC_K, fp);
    fwrite(y_m32_ref, sizeof(float), VEC_M * VEC_N, fp);
    fwrite(y_m1_ref, sizeof(float), VEC_N, fp);
    /* Section B: Full Layer-0 Conv+SwiGLU */
    fwrite((const float *)op_norm.data, sizeof(float), L0_H, fp);
    fwrite(l0_conv_in, sizeof(hx4_v81_tile_t), 3u * h_tiles * h_tiles, fp);
    fwrite(l0_conv_w_tap, sizeof(float), L0_CONV_W * L0_H, fp);
    fwrite(l0_conv_out_f16, sizeof(uint16_t), L0_H * L0_H, fp);
    fwrite((const float *)post_op_norm.data, sizeof(float), L0_H, fp);
    fwrite((const float *)ffn_norm.data, sizeof(float), L0_H, fp);
    fwrite(l0_w1, sizeof(hx4_v81_tile_t), i_tiles * h_tiles, fp);
    fwrite(l0_w3, sizeof(hx4_v81_tile_t), i_tiles * h_tiles, fp);
    fwrite(l0_w2, sizeof(hx4_v81_tile_t), h_tiles * i_tiles, fp);
    fwrite((const float *)post_ffn_norm.data, sizeof(float), L0_H, fp);
    fwrite(l0_h_in, sizeof(float), L0_M * L0_H, fp);
    fwrite(l0_cstate_init, sizeof(float), L0_CONV_S * L0_H, fp);
    fwrite(l0_h_out_m1_ref, sizeof(float), L0_H, fp);
    fwrite(l0_cs_m1_ref, sizeof(float), L0_CONV_S * L0_H, fp);
    fwrite(l0_h_out_m32_ref, sizeof(float), L0_M * L0_H, fp);
    fwrite(l0_cs_m32_ref, sizeof(float), L0_CONV_S * L0_H, fp);
    fclose(fp);

    printf("[EXPORT] Exported REAL LFM3-1.7B Layer-0 full 11-op Conv+SwiGLU (H=%u, I=%u, M=1 & M=%u) -> %s\n", L0_H,
           L0_I, L0_M, out_path);

    free(w_sub);
    free(emb_full);
    free(x_f32);
    free(x_fp16);
    free(x_fp16_dq);
    free(norm_w);
    free(norm_ref);
    free(y_m32_ref);
    free(y_m1_ref);
    free(l0_conv_in);
    free(l0_conv_out_f16);
    free(l0_w1);
    free(l0_w3);
    free(l0_w2);
    free(l0_h_in);
    free(l0_cstate_init);
    free(l0_h_out_m1_ref);
    free(l0_cs_m1_ref);
    free(l0_h_out_m32_ref);
    free(l0_cs_m32_ref);
    hxr_close(&hf);
    return 0;
}
