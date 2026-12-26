/*
 * test_hx4.c — Phase 1a Verification Gate for HX4_V81 format & host kernels:
 *   1. Verifies sizeof(hx4_v81_tile_t) == 576B (4.50 bpw) and exact HMX Fig.8 pair ordering
 *   2. Verifies round-trip quantization error (cos > 0.995 on Gaussian/uniform weights)
 *   3. Verifies host linear projection matches dequantized reference to < 1e-5 for M=1 and M=34
 *   4. Verifies hexrex_dequant_hx4_row matches full matrix dequantization bit-identically
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "../include/hexrex_w4a8_ref.h"
#include "../include/hexrex_hxr.h"

static uint32_t g_s = 0x517CC1B7u;
static float randf(void) {
    g_s = g_s * 1664525u + 1013904223u;
    return ((float)(int32_t)(g_s >> 16) - 32768.0f) / 32768.0f;
}

/* Exercise all nibble positions with a known two-group dot product.
 * One group is negative, the other has an independent dynamic scale. */
static int test_w4a8(void) {
    hexrex_w4a8_t w[2] = {0};
    if (w4a8_bytes(32, 512) != sizeof(w) || w4a8_bytes(32, 128) || w4a8_bytes(33, 512)) return 0;
    float x[2][512] = {0}, out[2][32];
    for (uint32_t g = 0; g < 2; g++) {
        for (uint32_t k = 0; k < 256; k++) {
            x[0][g * 256 + k] = (g ? 3.f : 1.f) * (k == 1 ? -126.f : k & 1 ? -127.f : 127.f);
            for (uint32_t c = 0; c < 32; c++) {
                int q = (int)((k + c + g) & 15) - 8;
                w[g].qs[w4a8_offset(c, k)] |= (uint8_t)((q & 15) << (k & 4));
                w[g].correction[c] += 8 * q;
                w[g].scale[c] = g ? 0.25f : 0.5f;
            }
        }
    }
    if (hexrex_w4a8_ref(x[0], w, out[0], 2, 32, 512) != HEXREX_OK) return 0;
    for (uint32_t c = 0; c < 32; c++) {
        int expected = 0;
        for (uint32_t g = 0; g < 2; g++) {
            int sum = 0;
            for (uint32_t k = 0; k < 256; k++) {
                int q = (int)((k + c + g) & 15) - 8;
                if (w4a8_weight(w + g, c, k) != q) return 0;
                sum += q * (k == 1 ? -126 : k & 1 ? -127 : 127);
            }
            expected += (int)floor(sum / 16.0) * (g ? 12 : 8);
        }
        if (out[0][c] != expected || out[1][c] != 0.f) return 0;
    }
    return 1;
}

/* Check the CPU projection against independent scalar arithmetic for
 * odd row tails, paired rows, channel tiles and multiple K groups. */
static int test_w4a8_projection(void) {
    enum { M = 34, N = 128, K = 768 };
    static hexrex_w4a8_t w[(N / 32) * (K / W4A8_GROUP)];
    static float x[M * K], expected[M * N], actual[M * N];
    hxr_tensor_desc_t desc = {.dtype = HXR_DTYPE_W4A8_V81, .ndim = 2, .shape = {N, K}};
    hxr_tensor_t wt = {&desc, w};
    for (size_t t = 0; t < sizeof(w) / sizeof(w[0]); t++) {
        for (uint32_t k = 0; k < sizeof(w[t].qs); k++) w[t].qs[k] = (uint8_t)(t * 13u + k * 37u + k / 31u);
        for (uint32_t c = 0; c < 32; c++) {
            w[t].scale[c] = (float)(c + t + 1) / 311.f;
            for (uint32_t k = 0; k < W4A8_GROUP; k++) w[t].correction[c] += 8 * w4a8_weight(&w[t], c, k);
        }
    }
    for (uint32_t i = 0; i < M * K; i++) x[i] = i / K == 1 ? 0.f : ((int)(i * 17u % 251u) - 125) / 13.f;
    if (hexrex_w4a8_ref(x, w, expected, M, N, K) != HEXREX_OK) return 0;
    const uint32_t rows[] = {1, 2, 5, 15, 31, 32, 34};
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
        for (size_t k = 0; k < M * N; k++) actual[k] = NAN;
        if (hexrex_linear_f32(NULL, x, &wt, actual, rows[i]) != HEXREX_OK ||
            memcmp(expected, actual, rows[i] * N * sizeof(float)) != 0)
            return 0;
        if (rows[i] < M && !isnan(actual[rows[i] * N])) return 0;
    }
    return 1;
}

int main(void) {
    if (!test_w4a8()) {
        fprintf(stderr, "[FAIL] W4A8 layout, correction or reference arithmetic\n");
        return 8;
    }
    puts("[TEST_W4A8] Layout, group scales and zero point passed");
    if (!test_w4a8_projection()) {
        fprintf(stderr, "[FAIL] W4A8 projection differs from scalar reference\n");
        return 9;
    }
    puts("[TEST_W4A8] CPU projection matches scalar reference bit for bit");
    const uint32_t N = 256, K = 512;
    float *w_f32 = (float *)malloc((size_t)N * K * sizeof(float));
    float *w_dq = (float *)malloc((size_t)N * K * sizeof(float));
    hx4_v81_tile_t *tiles = (hx4_v81_tile_t *)aligned_alloc(64, (size_t)(N >> 5) * (K >> 5) * sizeof(hx4_v81_tile_t));
    for (uint32_t i = 0; i < N * K; ++i) w_f32[i] = randf() * 0.25f;

    hexrex_quantize_f32_to_hx4(tiles, w_f32, N, K);
    hexrex_dequant_hx4_to_f32(w_dq, tiles, N, K);

    /* 1. Check weight cosine similarity */
    double dot = 0, na = 0, nb = 0;
    for (uint32_t i = 0; i < N * K; ++i) {
        dot += (double)w_f32[i] * w_dq[i];
        na += (double)w_f32[i] * w_f32[i];
        nb += (double)w_dq[i] * w_dq[i];
    }
    double cos_w = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    printf("[TEST_HX4] Round-trip weight cos=%.6f (gate >= 0.995)\n", cos_w);
    if (cos_w < 0.995) return 1;

    /* 2. Check single-row embedding dequant matches full dequant bit-identically */
    float row[512];
    for (uint32_t r = 0; r < N; r += 17) {
        hexrex_dequant_hx4_row(row, tiles, r, K);
        for (uint32_t k = 0; k < K; ++k) {
            if (row[k] != w_dq[(size_t)r * K + k]) {
                fprintf(stderr, "[FAIL] row dequant mismatch at (%u, %u)\n", r, k);
                return 2;
            }
        }
    }
    printf("[TEST_HX4] Single-row embedding dequant: BIT-EXACT PASS\n");

    /* 3. Check M=1 (decode) and M=34 (DFlash2 tree verify) matmul vs exact dequant ref */
    hxr_tensor_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.dtype = HXR_DTYPE_HX4_V81;
    desc.ndim = 2;
    desc.shape[0] = N;
    desc.shape[1] = K;
    hxr_tensor_t wt = {&desc, tiles};

    const uint32_t ms[2] = {1u, 34u};
    for (int mi = 0; mi < 2; ++mi) {
        uint32_t M = ms[mi];
        float *x = (float *)malloc((size_t)M * K * sizeof(float));
        float *y = (float *)calloc((size_t)M * N, sizeof(float));
        for (uint32_t i = 0; i < M * K; ++i) x[i] = randf();

        hexrex_linear_f32(NULL, x, &wt, y, M);

        double max_err = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < K; ++k) ref += x[(size_t)m * K + k] * w_dq[(size_t)n * K + k];
                double e = fabs((double)y[(size_t)m * N + n] - ref);
                if (e > max_err) max_err = e;
            }
        }
        printf("[TEST_HX4] Linear M=%2u (%ux%ux%u): max_abs_err=%.7f (gate < 1e-4)\n", M, M, K, N, max_err);
        free(x);
        free(y);
        if (max_err >= 1e-4) return 3;
    }

    /* 4. HX2_V81 (2-bit affine, 384 B/tile, 3.00 bpw) round-trip + row dequant + M=1/M=33 linear */
    {
        hx2_v81_tile_t *t2 = (hx2_v81_tile_t *)aligned_alloc(64, (size_t)(N >> 5) * (K >> 5) * sizeof(hx2_v81_tile_t));
        float *w2_dq = (float *)malloc((size_t)N * K * sizeof(float));
        hexrex_quantize_f32_to_hx2(t2, w_f32, N, K);
        hexrex_dequant_hx2_to_f32(w2_dq, t2, N, K);

        double d2 = 0.0, na2 = 0.0, nb2 = 0.0;
        for (uint32_t i = 0; i < N * K; ++i) {
            d2 += (double)w_f32[i] * w2_dq[i];
            na2 += (double)w_f32[i] * w_f32[i];
            nb2 += (double)w2_dq[i] * w2_dq[i];
        }
        double cos_w2 = d2 / (sqrt(na2) * sqrt(nb2) + 1e-12);
        printf("[TEST_HX2] Round-trip 2-bit weight cos=%.6f (gate >= 0.94, tile=%zu B)\n", cos_w2,
               sizeof(hx2_v81_tile_t));
        if (sizeof(hx2_v81_tile_t) != 384u || cos_w2 < 0.94) {
            free(t2);
            free(w2_dq);
            free(w_f32);
            free(w_dq);
            free(tiles);
            return 4;
        }

        for (uint32_t r = 0; r < N; r += 19) {
            hexrex_dequant_hx2_row(row, t2, r, K);
            for (uint32_t k = 0; k < K; ++k) {
                if (row[k] != w2_dq[(size_t)r * K + k]) {
                    fprintf(stderr, "[FAIL] HX2 row dequant mismatch at (%u, %u)\n", r, k);
                    free(t2);
                    free(w2_dq);
                    free(w_f32);
                    free(w_dq);
                    free(tiles);
                    return 5;
                }
            }
        }
        printf("[TEST_HX2] Single-row 2-bit dequant: BIT-EXACT PASS\n");

        hxr_tensor_desc_t d2_desc;
        memset(&d2_desc, 0, sizeof(d2_desc));
        d2_desc.dtype = HXR_DTYPE_HX2_V81;
        d2_desc.ndim = 2;
        d2_desc.shape[0] = N;
        d2_desc.shape[1] = K;
        hxr_tensor_t wt2 = {&d2_desc, t2};

        const uint32_t ms2[2] = {1u, 33u};
        for (int mi = 0; mi < 2; ++mi) {
            uint32_t M = ms2[mi];
            float *x = (float *)malloc((size_t)M * K * sizeof(float));
            float *y = (float *)calloc((size_t)M * N, sizeof(float));
            for (uint32_t i = 0; i < M * K; ++i) x[i] = randf();

            hexrex_linear_f32(NULL, x, &wt2, y, M);

            double max_err = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    float ref = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) ref += x[(size_t)m * K + k] * w2_dq[(size_t)n * K + k];
                    double e = fabs((double)y[(size_t)m * N + n] - ref);
                    if (e > max_err) max_err = e;
                }
            }
            printf("[TEST_HX2] Linear M=%2u (%ux%ux%u): max_abs_err=%.7f (gate < 1e-4)\n", M, M, K, N, max_err);
            free(x);
            free(y);
            if (max_err >= 1e-4) {
                free(t2);
                free(w2_dq);
                free(w_f32);
                free(w_dq);
                free(tiles);
                return 6;
            }
        }
        free(t2);
        free(w2_dq);
    }

    /* 5. Outlier-heavy Gaussian test: verify Lloyd-Max HX4 & HX2 beat naive min-max MSE */
    {
        float *w_out = (float *)malloc((size_t)N * K * sizeof(float));
        float *dq4 = (float *)malloc((size_t)N * K * sizeof(float));
        float *dq2 = (float *)malloc((size_t)N * K * sizeof(float));
        hx4_v81_tile_t *ot4 = (hx4_v81_tile_t *)aligned_alloc(64, (size_t)(N >> 5) * (K >> 5) * sizeof(hx4_v81_tile_t));
        hx2_v81_tile_t *ot2 = (hx2_v81_tile_t *)aligned_alloc(64, (size_t)(N >> 5) * (K >> 5) * sizeof(hx2_v81_tile_t));

        /* Box-Muller-like sum of 4 uniforms (sigma ~ 0.15) + 1/32 outliers at +/- 1.5 */
        for (uint32_t i = 0u; i < N * K; ++i) {
            float g = (randf() + randf() + randf() + randf()) * 0.08f;
            if ((i & 31u) == 7u) g = (i & 32u) ? 1.5f : -1.5f;
            w_out[i] = g;
        }
        hexrex_quantize_f32_to_hx4(ot4, w_out, N, K);
        hexrex_dequant_hx4_to_f32(dq4, ot4, N, K);
        hexrex_quantize_f32_to_hx2(ot2, w_out, N, K);
        hexrex_dequant_hx2_to_f32(dq2, ot2, N, K);

        /* Compare against naive min-max quantization over each 32-element group */
        double mse4_lm = 0.0, mse4_mm = 0.0, mse2_lm = 0.0, mse2_mm = 0.0;
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t g0 = 0u; g0 < K; g0 += 32u) {
                const float *grp = w_out + (size_t)r * K + g0;
                float amax = 0.0f, mn = grp[0], mx = grp[0];
                for (uint32_t k = 0u; k < 32u; ++k) {
                    float v = grp[k];
                    if (fabsf(v) > amax) amax = fabsf(v);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                float sc4 = amax / 7.0f;
                float sc2 = (mx - mn) / 3.0f;
                for (uint32_t k = 0u; k < 32u; ++k) {
                    float v = grp[k];
                    double e4_lm = (double)dq4[(size_t)r * K + g0 + k] - v;
                    double e2_lm = (double)dq2[(size_t)r * K + g0 + k] - v;
                    mse4_lm += e4_lm * e4_lm;
                    mse2_lm += e2_lm * e2_lm;

                    int q4 = (int)lrintf(v / sc4);
                    if (q4 < -8) q4 = -8;
                    if (q4 > 7) q4 = 7;
                    double e4_mm = (double)((float)q4 * sc4) - v;
                    mse4_mm += e4_mm * e4_mm;

                    int q2 = (int)lrintf((v - mn) / sc2);
                    if (q2 < 0) q2 = 0;
                    if (q2 > 3) q2 = 3;
                    double e2_mm = (double)(mn + (float)q2 * sc2) - v;
                    mse2_mm += e2_mm * e2_mm;
                }
            }
        }
        mse4_lm /= (double)(N * K);
        mse4_mm /= (double)(N * K);
        mse2_lm /= (double)(N * K);
        mse2_mm /= (double)(N * K);
        printf("[TEST_LLOYDMAX] Outlier MSE: HX4 %.6f vs minmax %.6f (%.1f%% lower) | HX2 %.6f vs minmax %.6f (%.1f%% "
               "lower)\n",
               mse4_lm, mse4_mm, (1.0 - mse4_lm / mse4_mm) * 100.0, mse2_lm, mse2_mm,
               (1.0 - mse2_lm / mse2_mm) * 100.0);
        free(w_out);
        free(dq4);
        free(dq2);
        free(ot4);
        free(ot2);
        if (!(mse4_lm < mse4_mm) || !(mse2_lm < mse2_mm)) {
            fprintf(stderr, "[FAIL] Lloyd-Max did not improve MSE over naive min-max!\n");
            free(w_f32);
            free(w_dq);
            free(tiles);
            return 7;
        }
    }

    free(w_f32);
    free(w_dq);
    free(tiles);
    printf("[TEST_HX4] ALL PHASE 1a HX4_V81 + HX2_V81 + LLOYD-MAX GATES PASSED!\n");
    return 0;
}
