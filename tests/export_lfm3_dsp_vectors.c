/*
 * export_lfm3_dsp_vectors.c — Extracts REAL quantized HX4_V81 weight tiles and
 * real token activations from LiquidAI/LFM3-1.7B (models/lfm3-1.7b-hx4.hxr) and
 * computes Host AVX-512 reference outputs for bit-accurate verification inside
 * Qualcomm's official `hexagon-sim` running our real `dsp/hexrex_skel.c`!
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include "../include/hexrex_types.h"
#include "../include/hexrex_hxr.h"

#define VEC_MAGIC 0x4C464D33u /* "LFM3" */
#define VEC_M     32u
#define VEC_N     128u
#define VEC_K     256u

typedef struct {
    uint32_t magic;
    uint32_t M, N, K;
    uint32_t n_tiles;
} vec_hdr_t;

int main(int argc, char **argv) {
    const char *hxr_path = (argc > 1) ? argv[1] : "models/lfm3-1.7b-hx4.hxr";
    const char *out_path = (argc > 2) ? argv[2] : "build/sim/skel/lfm3_dsp_vectors.bin";

    hxr_file_t hf;
    if (hxr_open(&hf, hxr_path, true) != HEXREX_OK) {
        fprintf(stderr, "[EXPORT] Failed to open %s\n", hxr_path);
        return 1;
    }

    hxr_tensor_t w1, emb, ffn_norm;
    if (hxr_find_tensor(&hf, "model.layers.0.feed_forward.w1.weight", &w1) != HEXREX_OK ||
        hxr_find_tensor(&hf, "model.embed_tokens.weight", &emb) != HEXREX_OK ||
        hxr_find_tensor(&hf, "model.layers.0.ffn_norm.weight", &ffn_norm) != HEXREX_OK) {
        fprintf(stderr, "[EXPORT] Missing required LFM3 tensors in %s\n", hxr_path);
        hxr_close(&hf);
        return 1;
    }
    if (w1.desc->dtype != HXR_DTYPE_HX4_V81) {
        fprintf(stderr, "[EXPORT] Expected HX4_V81 w1 tensor, got dtype=%u\n", w1.desc->dtype);
        hxr_close(&hf);
        return 1;
    }

    const uint32_t full_K_tiles = w1.desc->shape[1] >> 5;
    const uint32_t sub_N_tiles = VEC_N >> 5;
    const uint32_t sub_K_tiles = VEC_K >> 5;
    const uint32_t n_tiles = sub_N_tiles * sub_K_tiles;

    hx4_v81_tile_t *w_sub = (hx4_v81_tile_t *)calloc(n_tiles, sizeof(hx4_v81_tile_t));
    const hx4_v81_tile_t *w_all = (const hx4_v81_tile_t *)w1.data;
    for (uint32_t nt = 0; nt < sub_N_tiles; ++nt) {
        for (uint32_t kt = 0; kt < sub_K_tiles; ++kt) {
            w_sub[nt * sub_K_tiles + kt] = w_all[(size_t)nt * full_K_tiles + kt];
        }
    }

    /* Extract 32 real LFM3 token embeddings (first VEC_K=256 dims) + real ffn_norm weights */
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

    /* Host AVX-512 reference RMSNorm on row 0 */
    hexrex_rmsnorm_f32(norm_ref, x_f32, norm_w, VEC_K, 1e-5f);

    /* Host AVX-512 reference HX4_V81 linear (M=32 prefill & M=1 decode) on real LFM3 weights */
    hxr_tensor_desc_t sub_desc;
    memset(&sub_desc, 0, sizeof(sub_desc));
    sub_desc.dtype = HXR_DTYPE_HX4_V81;
    sub_desc.ndim = 2u;
    sub_desc.shape[0] = VEC_N;
    sub_desc.shape[1] = VEC_K;
    sub_desc.nbytes = (uint64_t)n_tiles * sizeof(hx4_v81_tile_t);
    hxr_tensor_t sub_t = {&sub_desc, (const uint8_t *)w_sub};

    hexrex_linear_f32(NULL, x_fp16_dq, &sub_t, y_m32_ref, VEC_M);
    hexrex_linear_f32(NULL, x_fp16_dq, &sub_t, y_m1_ref, 1u);

    FILE *fp = fopen(out_path, "wb");
    if (!fp) {
        perror("fopen");
        return 1;
    }
    vec_hdr_t hdr = {VEC_MAGIC, VEC_M, VEC_N, VEC_K, n_tiles};
    fwrite(&hdr, sizeof(hdr), 1, fp);
    fwrite(w_sub, sizeof(hx4_v81_tile_t), n_tiles, fp);
    fwrite(x_fp16, sizeof(uint16_t), VEC_M * VEC_K, fp);
    fwrite(x_f32, sizeof(float), VEC_K, fp);
    fwrite(norm_w, sizeof(float), VEC_K, fp);
    fwrite(norm_ref, sizeof(float), VEC_K, fp);
    fwrite(y_m32_ref, sizeof(float), VEC_M * VEC_N, fp);
    fwrite(y_m1_ref, sizeof(float), VEC_N, fp);
    fclose(fp);

    printf("[EXPORT] Exported real LFM3-1.7B Layer-0 HX4_V81 weights (%u tiles, %ux%u) + activations -> %s\n", n_tiles,
           VEC_N, VEC_K, out_path);

    free(w_sub);
    free(emb_full);
    free(x_f32);
    free(x_fp16);
    free(x_fp16_dq);
    free(norm_w);
    free(norm_ref);
    free(y_m32_ref);
    free(y_m1_ref);
    hxr_close(&hf);
    return 0;
}
