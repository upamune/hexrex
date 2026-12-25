/*
 * hexrex_probe.c — Phase 0 Fold8 Ultra NPU Hardware Probe & Minimal MatMul Loop
 *
 * Verifies on-device (or host loopback):
 *   1. Unrooted CDSP Unsigned PD open via libcdsprpc.so
 *   2. VTCM 8 MiB acquisition, HMX lock, Turbo+ power vote
 *   3. Minimal FP16 HMX 32x128 x 128x64 matmul numerical parity vs FP32 reference
 *   4. Custom HX4_V81 4-bit matmul (M=32 HMX & M=1 HVX) numerical parity
 *   5. Sustained thermal soak loop (reports throughput, peak RSS, SoC temp)
 */
#define _POSIX_C_SOURCE 200809L
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "../include/hexrex_w4a8_ref.h"
#include "../include/hexrex_fastrpc.h"

static uint32_t g_rng = 0xCAFEBABEu;
static float frand(float s) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (((float)(int32_t)(g_rng >> 16) - 32768.0f) / 32768.0f) * s;
}

static void quantize_hx4_host(hx4_v81_tile_t *out, const float *w_nk, uint32_t N, uint32_t K) {
    const uint32_t n_ntiles = N >> 5, n_ktiles = K >> 5;
    for (uint32_t nt = 0; nt < n_ntiles; ++nt) {
        for (uint32_t kt = 0; kt < n_ktiles; ++kt) {
            hx4_v81_tile_t *t = &out[(size_t)nt * n_ktiles + kt];
            memset(t, 0, sizeof(*t));
            for (uint32_t n = 0; n < 32u; ++n) {
                const float *row = w_nk + (size_t)(nt * 32u + n) * K + kt * 32u;
                float amax = 0.0f;
                for (uint32_t k = 0; k < 32u; ++k) {
                    float a = fabsf(row[k]);
                    if (a > amax) amax = a;
                }
                uint16_t sc16 = hexrex_f32_to_fp16(amax > 1e-12f ? amax / 7.0f : 0.0f);
                t->scales[n] = sc16;
                float sc = hexrex_fp16_to_f32(sc16);
                float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                for (uint32_t kp = 0; kp < 16u; ++kp) {
                    int q0 = (int)lrintf(row[2u * kp + 0u] * inv) + 8;
                    int q1 = (int)lrintf(row[2u * kp + 1u] * inv) + 8;
                    if (q0 < 0) q0 = 0;
                    if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0;
                    if (q1 > 15) q1 = 15;
                    t->qs[kp * 32u + n] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
    }
}

/* The short microbenchmark cannot detect a truncated HMX deep load.
 * Exercise both real LFM3 inner dimensions. Each 32-wide tile contributes
 * exactly one, including the last tile of the FFN down projection. */
static int check_long_dot(hexrex_dsp_session_t *sess, uint32_t k) {
    uint16_t *a = calloc(32u * k, sizeof(*a));
    uint16_t *b = calloc(k * 32u, sizeof(*b));
    uint16_t out[32 * 32] = {0};
    int ok = 0;
    if (a && b) {
        for (uint32_t i = 0; i < k; i += 32u) {
            for (uint32_t j = 0; j < 32u; ++j) {
                a[j * k + i] = hexrex_f32_to_fp16(1.0f);
                b[i * 32u + j] = hexrex_f32_to_fp16(1.0f);
            }
        }
        uint64_t cycles = 0;
        int rc = hexrex_sess_probe_hmx_fp16(sess, a, b, 32u, 32u, k, out, &cycles);
        ok = rc == HEXREX_OK;
        for (uint32_t i = 0; i < 32u * 32u; ++i) ok &= hexrex_fp16_to_f32(out[i]) == (float)k / 32.0f;
        printf("[PROBE LONG] K=%u rc=%d pcycles=%llu first=%.0f expected=%u %s\n", k, rc, (unsigned long long)cycles,
               hexrex_fp16_to_f32(out[0]), k / 32u, ok ? "PASS" : "FAIL");
    }
    free(a);
    free(b);
    return ok;
}

/* One-hot inputs make every expected value exactly representable,
 * including the last column of a partially populated DMA panel. */
static int check_panels(hexrex_dsp_session_t *sess, uint32_t m, uint32_t k, uint32_t n, bool hx4) {
    if (m < 2u) return 0;
    const size_t wb = hx4 ? (size_t)(k / 32u) * (n / 32u) * sizeof(hx4_v81_tile_t) : (size_t)k * n * sizeof(uint16_t);
    const size_t ab = (size_t)m * (k + n) * sizeof(float);
    int wfd = -1, afd = -1;
    hx4_v81_tile_t *w = hexrex_sess_alloc_shared(sess, wb, &wfd);
    float *a = hexrex_sess_alloc_shared(sess, ab, &afd);
    int rc = HEXREX_ERR_INVALID;
    uint32_t matched = 0;
    hexrex_cpl_t cpl = {0};
    if (w && a) {
        memset(a, 0, ab);
        for (uint32_t r = 0; r < m; ++r) a[r * k + r * (k - 1u) / (m - 1u)] = 1.0f;
        if (hx4) {
            for (uint32_t t = 0; t < n / 32u; ++t) {
                for (uint32_t i = 0; i < k / 32u; ++i) {
                    hx4_v81_tile_t *tile = w + t * (k / 32u) + i;
                    memset(tile->qs, (i & 1u) ? 0x77 : 0x99, sizeof(tile->qs));
                    for (uint32_t j = 0; j < 32u; ++j)
                        tile->scales[j] = hexrex_f32_to_fp16((float)(t * 32u + j + 1u) / 1024.0f);
                }
            }
        } else {
            uint16_t *nk = (uint16_t *)w;
            for (uint32_t j = 0; j < n; ++j) {
                for (uint32_t i = 0; i < k; ++i) {
                    float sign = (i & 32u) ? -1.0f : 1.0f;
                    nk[j * k + i] = hexrex_f32_to_fp16(sign * (float)(j + 1u) / 1024.0f);
                }
            }
        }
        hexrex_sess_sync_dmabuf(sess, wfd, true);
        rc = hexrex_sess_bind_ring(sess, w, wfd, wb, a, afd, ab);
        if (rc == HEXREX_OK) {
            hexrex_cmd_t cmd = {.opcode = hx4 ? HEXREX_OP_MATMUL_HX4_HMX : HEXREX_OP_LINEAR_F16_HVX,
                                .flags = HEXREX_FLAG_ACT_F32,
                                .m = m,
                                .n = n,
                                .k = k,
                                .c_va = m * k * sizeof(float),
                                .sync_in_bytes = m * k * sizeof(float),
                                .sync_out_bytes = m * n * sizeof(float)};
            rc = hexrex_sess_ring_exec_batch(sess, &cmd, &cpl, 1u);
            hexrex_sess_unbind_ring(sess);
            if (rc == HEXREX_OK) {
                for (uint32_t r = 0; r < m; ++r) {
                    const uint32_t i = r * (k - 1u) / (m - 1u) / 32u;
                    const float sign = (i & 1u) ? -1.0f : 1.0f;
                    for (uint32_t j = 0; j < n; ++j)
                        matched += a[m * k + r * n + j] == sign * (float)(j + 1u) / 1024.0f;
                }
            }
        }
    }
    if (a) hexrex_sess_free_shared(sess, a, ab);
    if (w) hexrex_sess_free_shared(sess, w, wb);
    printf("[PROBE %s RING] M=%u K=%u N=%u rc=%d pcycles=%llu exact=%u/%u %s\n", hx4 ? "HX4" : "FP16", m, k, n, rc,
           (unsigned long long)cpl.pcycles, matched, m * n, matched == m * n ? "PASS" : "FAIL");
    return matched == m * n;
}

/* One-hot rows exercise both halves of an HMX pair. Include ties within
 * a lane, across tiles, and across the old slab boundary, plus a partial
 * final DMA panel and token IDs that do not fit in 16 bits. */
static int check_lm_greedy(hexrex_dsp_session_t *sess) {
    enum { M = 32, K = 2048, V = 65600 };
    const uint32_t sizes[] = {1, 3, 15, 16, 17, 31, 32};
    const size_t wb = (V / 32u) * (K / 32u) * sizeof(hx4_v81_tile_t);
    const size_t ab = M * K * sizeof(float) + M * sizeof(hexrex_topk_row_t);
    int wfd = -1, afd = -1;
    hx4_v81_tile_t *w = hexrex_sess_alloc_shared(sess, wb, &wfd);
    float *a = hexrex_sess_alloc_shared(sess, ab, &afd);
    int rc = HEXREX_ERR_INVALID;
    uint32_t matched = 0, total = 0, first[M];
    int score[M];
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) total += sizes[i];
    if (w && a) {
        memset(a, 0, ab);
        memset(w, 0, wb);
        for (uint32_t r = 0; r < M; ++r) {
            a[r * K + r] = 1.0f;
            first[r] = r == 0 ? V - 1u : r == 1 ? 31u : r == 2 ? 32767u : r == 3 ? 0u : V - r * 2u;
            score[r] = r == 3 ? 0 : (int)(r % 13u) - 6;
        }
        for (uint32_t j = 0; j < V; ++j) {
            hx4_v81_tile_t *t = w + (j / 32u) * (K / 32u);
            t->scales[j % 32u] = hexrex_f32_to_fp16(0.25f);
            for (uint32_t r = 0; r < M; ++r) {
                int winner = j == first[r] || (r == 1 && (j == 32u || j == 63u)) || (r == 2 && j == 32768u) || r == 3;
                int q = winner ? score[r] : -7;
                t->qs[(r / 2u) * 32u + j % 32u] |= (uint8_t)((q + 8) << (4u * (r % 2u)));
            }
        }
        hexrex_sess_sync_dmabuf(sess, wfd, true);
        rc = hexrex_sess_bind_ring(sess, w, wfd, wb, a, afd, ab);
        if (rc == HEXREX_OK) {
            hexrex_topk_row_t *out = (hexrex_topk_row_t *)(a + M * K);
            for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
                uint32_t m = sizes[i];
                hexrex_cmd_t cmd = {.opcode = HEXREX_OP_LM_HEAD_TOPK_HVX,
                                    .flags = HEXREX_FLAG_LM_TOPK_ONLY | HEXREX_FLAG_WGT_HX4,
                                    .m = m,
                                    .n = V,
                                    .k = K,
                                    .aux0 = 1u,
                                    .c_va = M * K * sizeof(float),
                                    .sync_in_bytes = m * K * sizeof(float),
                                    .sync_out_bytes = m * sizeof(*out)};
                hexrex_cpl_t cpl = {0};
                rc = hexrex_sess_ring_exec_batch(sess, &cmd, &cpl, 1u);
                if (rc != HEXREX_OK) break;
                for (uint32_t r = 0; r < m; ++r)
                    matched +=
                        out[r].ids[0] == (int32_t)first[r] && out[r].vals[0] == score[r] * 0.25f && out[r].ids[1] == -1;
            }
            hexrex_sess_unbind_ring(sess);
        }
    }
    if (a) hexrex_sess_free_shared(sess, a, ab);
    if (w) hexrex_sess_free_shared(sess, w, wb);
    printf("[PROBE LM GREEDY] K=%u V=%u rc=%d exact=%u/%u %s\n", (unsigned)K, (unsigned)V, rc, matched, total,
           matched == total ? "PASS" : "FAIL");
    return matched == total;
}

/* Compare the packed FFN against the four individual ring operations,
 * using distinct weights for all three matrices and every output channel. */
static int check_ffn(hexrex_dsp_session_t *sess, uint32_t width, bool w4) {
    const uint32_t h = 2048u, rows = w4 ? 34u : 32u, span = rows * h, tmp = rows * width;
    const uint32_t tiles = (width / 32u) * (h / 32u), wb = w4 ? (uint32_t)w4a8_bytes(width, h) : tiles * HX4_TILE_BYTES;
    const uint32_t linear = w4 ? HEXREX_OP_MATMUL_W4A8 : HEXREX_OP_MATMUL_HX4_HMX;
    const uint32_t fused = w4 ? HEXREX_OP_FFN_W4A8 : HEXREX_OP_FFN_HX4;
    const uint32_t ab = (3u * span + 2u * tmp) * sizeof(float);
    int wfd = -1, afd = -1;
    hx4_v81_tile_t *w = hexrex_sess_alloc_shared(sess, 3u * wb, &wfd);
    float *a = hexrex_sess_alloc_shared(sess, ab, &afd);
    const uint32_t sizes[] = {1, 2, 7, 16, 17, 19, 31, 32, 33, 34};
    const uint32_t cases = w4 ? 10u : 8u;
    uint32_t passed = 0u;
    int rc = HEXREX_ERR_INVALID;
    if (w && a) {
        uint32_t seed = 42u;
        if (w4) {
            hexrex_w4a8_t *p = (hexrex_w4a8_t *)w;
            for (uint32_t i = 0; i < 3u * wb / sizeof(*p); i++) {
                for (uint32_t j = 0; j < sizeof(p[i].qs); j += 4u) {
                    seed = seed * 1664525u + 1013904223u;
                    memcpy(p[i].qs + j, &seed, sizeof(seed));
                }
                for (uint32_t c = 0; c < 32; c++) {
                    p[i].scale[c] = (float)(1u + ((i + c) % 7u)) / 1024.0f;
                    int sum = 0;
                    for (uint32_t k = 0; k < W4A8_GROUP; k++) sum += w4a8_weight(p + i, c, k);
                    p[i].correction[c] = 8 * sum;
                }
            }
        } else
            for (uint32_t i = 0; i < 3u * tiles; i++) {
                for (uint32_t j = 0; j < sizeof(w[i].qs); j += 4u) {
                    seed = seed * 1664525u + 1013904223u;
                    memcpy(w[i].qs + j, &seed, sizeof(seed));
                }
                for (uint32_t j = 0; j < 32u; j++)
                    w[i].scales[j] = hexrex_f32_to_fp16((float)(1u + ((i + j) % 7u)) / 1024.0f);
            }
        memset(a, 0, ab);
        for (uint32_t i = 0; i < span; i++) a[i] = frand(1.0f);
        hexrex_sess_sync_dmabuf(sess, wfd, true);
        rc = hexrex_sess_bind_ring(sess, w, wfd, 3u * wb, a, afd, ab);
        if (rc == HEXREX_OK) {
            const uint32_t bytes = span * sizeof(float);
            const uint32_t gate = 3u * bytes, up = gate + tmp * sizeof(float);
            const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;
            for (uint32_t i = 0; i < cases; i++) {
                uint32_t m = sizes[i];
                /* A missing write or a reused prefix must not pass the comparison. */
                for (uint32_t j = 0; j < span; ++j) {
                    a[span + j] = 1.0f;
                    a[2u * span + j] = -1.0f;
                }
                hexrex_cmd_t ops[] = {{.opcode = linear,
                                       .m = m,
                                       .k = h,
                                       .n = width,
                                       .flags = HEXREX_FLAG_ACT_F32 | HEXREX_FLAG_SKIP_CACHE_FLUSH,
                                       .c_va = gate,
                                       .sync_in_bytes = 3u * bytes},
                                      {.opcode = linear,
                                       .m = m,
                                       .k = h,
                                       .n = width,
                                       .flags = HEXREX_FLAG_ACT_F32 | mid,
                                       .b_va = wb,
                                       .c_va = up},
                                      {.opcode = HEXREX_OP_SWIGLU_HVX,
                                       .m = m,
                                       .k = width,
                                       .n = width,
                                       .flags = mid,
                                       .a_va = gate,
                                       .b_va = up,
                                       .c_va = gate},
                                      {.opcode = linear,
                                       .m = m,
                                       .k = width,
                                       .n = h,
                                       .flags = HEXREX_FLAG_ACT_F32 | mid,
                                       .a_va = gate,
                                       .b_va = 2u * wb,
                                       .c_va = bytes},
                                      {.opcode = fused,
                                       .m = m,
                                       .k = h,
                                       .n = width,
                                       .flags = HEXREX_FLAG_ACT_F32 | HEXREX_FLAG_SKIP_CACHE_INVAL,
                                       .d_va = wb,
                                       .e_va = 2u * wb,
                                       .c_va = 2u * bytes}};
                rc = hexrex_sess_ring_exec_batch(sess, ops, NULL, 5u);
                if (rc != HEXREX_OK) break;
                if (memcmp(a + span, a + 2u * span, m * h * sizeof(float)) != 0) break;
                /* A delayed output tile must not touch padding in any column. */
                uint32_t j = m * h;
                for (; j < span; ++j)
                    if (a[span + j] != 1.0f || a[2u * span + j] != -1.0f) break;
                if (j < span) break;
                passed++;
            }
            hexrex_sess_unbind_ring(sess);
        }
    }
    if (a) hexrex_sess_free_shared(sess, a, ab);
    if (w) hexrex_sess_free_shared(sess, w, 3u * wb);
    int ok = passed == cases;
    if (w4)
        printf("[PROBE W4A8 FFN] width=%u rows=1,2,7,16,17,19,31,32,33,34 exact=%u/%u rc=%d %s\n", width, passed, cases,
               rc, ok ? "PASS" : "FAIL");
    else
        printf("[PROBE FFN] width=%u rows=1,2,7,16,17,19,31,32 exact=%u/8 rc=%d %s\n", width, passed, rc,
               ok ? "PASS" : "FAIL");
    return ok;
}

/* Compare every byte, including cache positions outside the accepted path.
 * Keep the source tree disjoint from the destination state. */
typedef struct __attribute__((aligned(128))) {
    hexrex_commit_tree_desc_t desc;
    _Alignas(128) uint32_t conv[13][6][2048], bx[13][32][2048];
    uint16_t kv[2][11][20][512], tree[2][11][32][512];
} commit_test_t;

static int check_commit(hexrex_dsp_session_t *sess) {
    int wfd = -1, afd = -1, rc = HEXREX_ERR_NOMEM;
    uint32_t passed = 0;
    void *w = hexrex_sess_alloc_shared(sess, 4096u, &wfd);
    commit_test_t *a = hexrex_sess_alloc_shared(sess, sizeof(*a), &afd);
    commit_test_t *ref = NULL;
    if (!w || !a || posix_memalign((void **)&ref, 128, sizeof(*ref))) goto done;
    rc = hexrex_sess_bind_ring(sess, w, wfd, 4096u, a, afd, sizeof(*a));
    if (rc != HEXREX_OK) goto done;

    memset(a, 0, sizeof(*a));
    hexrex_commit_tree_desc_t *desc = &a->desc;
    desc->num_conv_layers = 13u;
    desc->num_attn_layers = 11u;
    desc->conv_dim = 2048u;
    desc->kv_row_bytes = sizeof(a->kv[0][0][0]);
    for (uint32_t l = 0; l < 13u; ++l) {
        desc->conv_state_off[l] = (uint8_t *)a->conv[l] - (uint8_t *)a;
        desc->tree_bx_off[l] = (uint8_t *)a->bx[l] - (uint8_t *)a;
    }
    for (uint32_t l = 0; l < 11u; ++l) {
        desc->k_cache_off[l] = (uint8_t *)a->kv[0][l] - (uint8_t *)a;
        desc->v_cache_off[l] = (uint8_t *)a->kv[1][l] - (uint8_t *)a;
        desc->tree_k_off[l] = (uint8_t *)a->tree[0][l] - (uint8_t *)a;
        desc->tree_v_off[l] = (uint8_t *)a->tree[1][l] - (uint8_t *)a;
    }
    uint32_t seed = 1u;
    for (size_t i = offsetof(commit_test_t, conv); i < sizeof(*a); ++i) {
        seed = seed * 1664525u + 1013904223u;
        ((uint8_t *)a)[i] = (uint8_t)(seed >> 24);
    }
    memcpy(ref, a, sizeof(*ref));
    for (uint32_t count = 1u; count <= 16u; ++count) {
        /* Alternate branches so previously written KV rows must also change. */
        for (uint32_t i = 1u; i < count; ++i)
            ref->desc.accepted_nodes[i] = desc->accepted_nodes[i] = 2u * i - (count & 1u);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t node = ref->desc.accepted_nodes[i];
            for (uint32_t l = 0; l < 13u; ++l) {
                size_t row = sizeof(ref->conv[l][0]);
                memmove(ref->conv[l][0], ref->conv[l][1], 5u * row);
                memcpy(ref->conv[l][5], ref->bx[l][node], row);
            }
            for (uint32_t t = 0; t < 2u; ++t)
                for (uint32_t l = 0; l < 11u; ++l)
                    memcpy(ref->kv[t][l][i + 3u], ref->tree[t][l][node], ref->desc.kv_row_bytes);
        }
        hexrex_cmd_t cmd = {.opcode = HEXREX_OP_COMMIT_TREE_HVX,
                            .m = count,
                            .aux0 = 3u,
                            .sync_in_bytes = sizeof(*a),
                            .sync_out_bytes = sizeof(*a)};
        rc = hexrex_sess_ring_exec_batch(sess, &cmd, NULL, 1u);
        if (rc != HEXREX_OK || memcmp(a->conv, ref->conv, sizeof(a->conv)) != 0 ||
            memcmp(a->kv, ref->kv, sizeof(a->kv)) != 0 || memcmp(a->bx, ref->bx, sizeof(a->bx)) != 0 ||
            memcmp(a->tree, ref->tree, sizeof(a->tree)) != 0)
            break;
        ++passed;
    }
    hexrex_sess_unbind_ring(sess);
done:
    free(ref);
    if (a) hexrex_sess_free_shared(sess, a, sizeof(*a));
    if (w) hexrex_sess_free_shared(sess, w, 4096u);
    printf("[PROBE COMMIT] Conv-7 + KV accepted lengths exact=%u/16 rc=%d %s\n", passed, rc,
           passed == 16u ? "PASS" : "FAIL");
    return passed == 16u;
}

/* Tree rows 4..7 are descendants, so they cannot affect the first four
 * queries. Four rows use the direct FP16 path, eight can share VTCM. */
typedef struct __attribute__((aligned(128))) {
    hexrex_gqa_desc_t desc;
    hexrex_tree_meta_t meta;
    _Alignas(128) float q[256][2048], k[256][512], v[256][512], gates[256][16], out[256][2048];
    uint16_t tk[34][512], tv[34][512], kv[][512];
} gqa_test_t;

enum gqa_case { GQA_PREFIX, GQA_TREE, GQA_DRAFT, GQA_PREFILL };
static int check_gqa(hexrex_dsp_session_t *sess, enum gqa_case mode, uint32_t rows) {
    const bool bidir = mode == GQA_DRAFT;
    const bool causal = mode == GQA_PREFILL;
    const bool prefix = mode == GQA_PREFIX;
    /* Cover every possible tail of the 32-key HVX block, then exercise
     * sliding windows, the VTCM boundary, and the direct fallback. */
    static const uint32_t lengths[] = {16u,  31u,  145u, 257u, 511u,  512u,  513u,  513u,  832u,  832u,  833u,  833u,
                                       847u, 847u, 848u, 848u, 1024u, 1024u, 1248u, 1248u, 2048u, 2048u, 4097u, 4097u};
    /* For DFlash2 the cache also contains the 16 draft rows. */
    static const uint32_t prefixes[] = {0u,    1u,    15u,   16u,   17u,    63u,    95u,   128u,  145u,
                                        192u,  223u,  239u,  240u,  241u,   496u,   497u,  816u,  817u,
                                        831u,  832u,  1008u, 1232u, 2032u,  2927u,  2928u, 2929u, 4081u,
                                        5871u, 5872u, 5873u, 8176u, 11759u, 11760u, 11761u};
    static const uint32_t full_lengths[] = {513, 1792, 1793, 1807, 1808, 2048, 3585, 4097};
    /* Causal rows finish at different points in the 1,280-key block.
     * Cover a short last block, a row on the boundary and two carries. */
    static const uint32_t causal_lengths[] = {1025u, 1279u, 1280u, 2529u};
    uint64_t elapsed[2] = {0};
    const uint32_t count = causal             ? sizeof(causal_lengths) / sizeof(causal_lengths[0])
                           : mode == GQA_TREE ? sizeof(full_lengths) / sizeof(full_lengths[0])
                                              : 32u + (bidir ? sizeof(prefixes) / sizeof(prefixes[0])
                                                             : sizeof(lengths) / sizeof(lengths[0]));
    double min_cos = 1, max_err = 0;
    int wfd = -1, afd = -1, rc = HEXREX_ERR_NOMEM;
    uint32_t passed = 0;
    float *w = hexrex_sess_alloc_shared(sess, 4096u, &wfd);
    const uint32_t capacity = bidir ? 11777u : 4097u;
    const uint32_t bytes = sizeof(gqa_test_t) + 2u * capacity * sizeof(((gqa_test_t *)0)->kv[0]);
    gqa_test_t *a = hexrex_sess_alloc_shared(sess, bytes, &afd);
    const size_t reference_bytes = (prefix ? 4u : rows) * sizeof(a->out[0]);
    float *reference = malloc(reference_bytes);
    if (!w || !a || !reference) goto done;
    for (uint32_t i = 0; i < 256u; ++i) w[i] = 1.0f + frand(.1f);
    for (uint32_t i = 0; i < 64u; ++i) w[256u + i] = powf(10000.0f, -(float)i / 64.f);
    rc = hexrex_sess_bind_ring(sess, w, wfd, 4096u, a, afd, bytes);
    if (rc != HEXREX_OK) goto done;
    memset(a, 0, bytes);
    a->desc = (hexrex_gqa_desc_t){.q_off = offsetof(gqa_test_t, q),
                                  .k_off = offsetof(gqa_test_t, k),
                                  .v_off = offsetof(gqa_test_t, v),
                                  .gate_off = offsetof(gqa_test_t, gates),
                                  .out_off = offsetof(gqa_test_t, out),
                                  .k_cache_off = offsetof(gqa_test_t, kv),
                                  .v_cache_off = offsetof(gqa_test_t, kv) + capacity * sizeof(a->kv[0]),
                                  .tree_k_off = offsetof(gqa_test_t, tk),
                                  .tree_v_off = offsetof(gqa_test_t, tv),
                                  .tree_meta_off = offsetof(gqa_test_t, meta),
                                  .k_norm_w_off = 512u,
                                  .inv_freq_w_off = 1024u,
                                  .num_heads = 16u,
                                  .num_kv_heads = 4u,
                                  .head_dim = 128u,
                                  .norm_eps = 1e-5f,
                                  .attn_scale = 1.f / sqrtf(128.f)};
    for (uint32_t p = 0; p < capacity; ++p)
        for (uint32_t i = 0; i < 512u; ++i) {
            a->kv[p][i] = hexrex_f32_to_fp16(frand(1.f));
            a->kv[capacity + p][i] = hexrex_f32_to_fp16(frand(1.f));
        }
    for (uint32_t l = 0; l < count; ++l) {
        const uint32_t pos = causal             ? causal_lengths[l]
                             : mode == GQA_TREE ? full_lengths[l]
                             : l < 32u          ? 32u + l
                                                : (bidir ? prefixes : lengths)[l - 32u];
        uint32_t seed = g_rng;
        for (uint32_t pass = 0; pass < 2u; pass++) {
            const uint32_t m = prefix ? (pass ? 8u : 4u) : rows;
            /* A nonzero window larger than the entire prefix selects the
             * original HVX path without masking any bidirectional keys. */
            a->desc.sliding_win = !prefix ? (pass ? 0u : 16384u) : ((l & 1u) ? 256u : 0u);
            g_rng = seed;
            for (uint32_t r = 0; r < (prefix ? 8u : rows); ++r) {
                if (prefix || mode == GQA_TREE) {
                    a->meta.parent_idx[r] = r ? (int32_t)((r - 1u) / 2u) : -1;
                    a->meta.pos_ids[r] = r ? a->meta.pos_ids[(r - 1u) / 2u] + 1u : pos;
                }
                for (uint32_t i = 0; i < 2048u; ++i) a->q[r][i] = frand(1.f);
                for (uint32_t i = 0; i < 512u; ++i) {
                    a->k[r][i] = frand(1.f);
                    a->v[r][i] = frand(1.f);
                }
                for (uint32_t i = 0; i < 16u; ++i) a->gates[r][i] = frand(1.f);
            }
            memset(a->out, !pass ? 0 : 0xff, sizeof(a->out));
            hexrex_cmd_t cmd = {.opcode = HEXREX_OP_GQA_ATTN_HVX,
                                .flags = causal  ? HEXREX_FLAG_ATTN_HAS_GATE
                                         : bidir ? (HEXREX_FLAG_ATTN_BIDIR | HEXREX_FLAG_ROPE_INTERLEAVED)
                                                 : (HEXREX_FLAG_TREE_VERIFY | HEXREX_FLAG_ATTN_HAS_GATE),
                                .m = m,
                                .aux0 = pos,
                                .aux1 = pos,
                                .sync_in_bytes = bytes,
                                .sync_out_bytes = bytes};
            hexrex_cpl_t cpl = {0};
            rc = hexrex_sess_ring_exec_batch(sess, &cmd, &cpl, 1u);
            elapsed[pass] += cpl.pcycles;
            if (rc != HEXREX_OK) break;
            if (!pass) memcpy(reference, a->out, reference_bytes);
        }
        if (rc != HEXREX_OK || !isfinite(a->out[0][0])) break;
        if (!bidir || pos + 16u > 11776u) {
            if (memcmp(reference, a->out, reference_bytes) != 0) {
                fprintf(stderr, "GQA mismatch bidir=%u pos=%u window=%u\n", bidir, pos, a->desc.sliding_win);
                break;
            }
        } else {
            /* HMX rounds queries, logits and probabilities to FP16. */
            double dot = 0, xx = 0, yy = 0;
            for (uint32_t r = 0; r < 16u; ++r) {
                for (uint32_t c = 0; c < 2048u; ++c) {
                    double x = reference[r * 2048u + c], y = a->out[r][c];
                    dot += x * y;
                    xx += x * x;
                    yy += y * y;
                    max_err = fmax(max_err, fabs(x - y));
                }
            }
            double cosine = dot / sqrt(xx * yy);
            if (!isfinite(cosine)) break;
            min_cos = fmin(min_cos, cosine);
            if (min_cos < 0.99999 || max_err > 0.002) break;
        }
        ++passed;
    }
    hexrex_sess_unbind_ring(sess);
done:
    free(reference);
    if (a) hexrex_sess_free_shared(sess, a, bytes);
    if (w) hexrex_sess_free_shared(sess, w, 4096u);
    if (bidir)
        printf("[PROBE DRAFT] direct=%llu optimized=%llu pcycles\n", (unsigned long long)elapsed[0],
               (unsigned long long)elapsed[1]);
    if (mode == GQA_TREE || causal)
        printf("[PROBE GQA] M=%u %s direct=%llu staged=%llu pcycles exact=%u/%u rc=%d %s\n", rows,
               causal ? "causal prefix=1025..2529" : "KV=513..4097", (unsigned long long)elapsed[0],
               (unsigned long long)elapsed[1], passed, count, rc, passed == count ? "PASS" : "FAIL");
    else if (bidir)
        printf("[PROBE BIDIR] M=16 KV=16..11777 (bit exact above 11776) cos_min=%.9f max_err=%.7f matched=%u/%u rc=%d "
               "%s\n",
               min_cos, max_err, passed, count, rc, passed == count ? "PASS" : "FAIL");
    else
        printf("[PROBE GQA] tree prefix 4 vs 8 rows, KV=16..4097 exact=%u/%u rc=%d %s\n", passed, count, rc,
               passed == count ? "PASS" : "FAIL");
    return passed == count;
}

/* Compare actual integer results to a separate calculation on ARM. Include
 * a zero row, both sign extremes, a second M tile and a partial DMA panel. */
static int check_w4a8(hexrex_dsp_session_t *sess, uint32_t m, uint32_t k, uint32_t n) {
    const size_t wb = w4a8_bytes(n, k), ab = (size_t)m * (n + k) * sizeof(float);
    if (!wb || !m) return 0;
    int wfd = -1, afd = -1, rc = HEXREX_ERR_NOMEM;
    hexrex_w4a8_t *w = hexrex_sess_alloc_shared(sess, wb, &wfd);
    float *a = hexrex_sess_alloc_shared(sess, ab, &afd);
    float *ref = calloc((size_t)m * n, sizeof(float));
    uint32_t exact = 0, seed = 123;
    hexrex_cpl_t cpl = {0};
    if (w && a && ref) {
        memset(w, 0, wb);
        memset(a, 0, ab);
        for (uint32_t r = 0; r < m; r++)
            for (uint32_t i = 0; i < k; i++) {
                seed = 1664525u * seed + 1013904223u;
                a[r * k + i] = r == 2 ? 0.f : r == 1 || i % W4A8_GROUP == 0 ? 127.f : (float)((int)(seed % 255u) - 127);
            }
        for (uint32_t t = 0; t < wb / sizeof(*w); t++)
            for (uint32_t c = 0; c < 32; c++) {
                w[t].scale[c] = (float)(1 + (c + t) % 5) / 16.f;
                for (uint32_t i = 0; i < W4A8_GROUP; i++) {
                    seed = 1664525u * seed + 1013904223u;
                    int v = c == 0 ? -8 : c == 1 ? 7 : (int)(seed >> 28) - 8;
                    w[t].qs[w4a8_offset(c, i)] |= (uint8_t)((v & 15) << (i & 4));
                    w[t].correction[c] += 8 * v;
                }
            }
        rc = hexrex_w4a8_ref(a, w, ref, m, n, k);
        if (rc != HEXREX_OK) goto done;
        for (uint32_t i = 0; i < m * n; i++) a[m * k + i] = NAN;
        hexrex_sess_sync_dmabuf(sess, wfd, true);
        rc = hexrex_sess_bind_ring(sess, w, wfd, wb, a, afd, ab);
        if (rc == HEXREX_OK) {
            hexrex_cmd_t cmd = {.opcode = HEXREX_OP_MATMUL_W4A8,
                                .flags = HEXREX_FLAG_ACT_F32,
                                .m = m,
                                .n = n,
                                .k = k,
                                .c_va = m * k * sizeof(float),
                                .sync_in_bytes = m * k * sizeof(float),
                                .sync_out_bytes = m * n * sizeof(float)};
            rc = hexrex_sess_ring_exec_batch(sess, &cmd, &cpl, 1u);
            hexrex_sess_unbind_ring(sess);
            if (rc == HEXREX_OK)
                for (uint32_t i = 0; i < m * n; i++) {
                    if (a[m * k + i] == ref[i])
                        exact++;
                    else if (i == exact)
                        fprintf(stderr, "W4A8 at %u expected %g got %g\n", i, ref[i], a[m * k + i]);
                }
        }
    }
done:
    free(ref);
    if (a) hexrex_sess_free_shared(sess, a, ab);
    if (w) hexrex_sess_free_shared(sess, w, wb);
    printf("[PROBE W4A8] M=%u K=%u N=%u rc=%d pcycles=%llu exact=%u/%u %s\n", m, k, n, rc,
           (unsigned long long)cpl.pcycles, exact, m * n, exact == m * n ? "PASS" : "FAIL");
    return exact == m * n;
}

int main(int argc, char **argv) {
    bool force_cpu = false;
    bool require_dsp = false;
    int soak_iters = 5;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--cpu") == 0)
            force_cpu = true;
        else if (strcmp(argv[i], "--require-dsp") == 0)
            require_dsp = true;
        else if (strcmp(argv[i], "--soak") == 0 && i + 1 < argc)
            soak_iters = atoi(argv[++i]);
    }

    printf("=============================================================\n");
    printf("HEXREX Phase 0 Hardware Probe (Galaxy Z Fold8 Ultra / v81)\n");
    printf("=============================================================\n");

    hexrex_dsp_session_t *sess = NULL;
    int rc = hexrex_sess_open(&sess, force_cpu);
    if (rc != HEXREX_OK) {
        fprintf(stderr, "[FAIL] hexrex_sess_open failed: %d\n", rc);
        return 1;
    }

    hexrex_hw_info_t hw;
    hexrex_sess_query_hw(sess, &hw);
    printf("[HW]  DSP Arch:      0x%02x (%s)\n", hw.dsp_arch,
           hw.dsp_arch == 0x81 ? "Hexagon v81 CDSP" : "Host Loopback");
    printf("[HW]  Max Threads:   %u (HVX units: %u)\n", hw.max_hw_threads, hw.hvx_units);
    printf("[HW]  VTCM Total:    %.2f MiB (Acquired: %.2f MiB)\n", hw.vtcm_total_bytes / 1048576.0,
           hw.vtcm_avail_bytes / 1048576.0);
    printf("[HW]  HMX Active:    %s (mode=%u) | Unsigned PD: %s | Turbo Vote: %s\n", hw.hmx_available ? "YES" : "NO",
           hw.hmx_available, hw.unsigned_pd ? "YES" : "NO", hw.turbo_voted ? "YES" : "NO");
    printf("[SYS] Initial Temp:  %.1f C\n", hexrex_get_soc_temp_c());

    if (require_dsp && hw.dsp_arch != 0x81u) {
        fprintf(stderr,
                "[FAIL] --require-dsp set, but CDSP 0x81 was not opened (got 0x%02x). Refusing Host Loopback.\n",
                hw.dsp_arch);
        hexrex_sess_close(sess);
        return 2;
    }

    if (require_dsp && !hw.hmx_available) {
        fprintf(stderr, "[FAIL] HMX unavailable on CDSP\n");
        hexrex_sess_close(sess);
        return 2;
    }

    /* Test 1: FP16 HMX MatMul [32 x 256] x [256 x 128] */
    const uint32_t M = 32, K = 256, N = 128;
    uint16_t *A = (uint16_t *)calloc((size_t)M * K, sizeof(uint16_t));
    uint16_t *B = (uint16_t *)calloc((size_t)K * N, sizeof(uint16_t));
    uint16_t *C = (uint16_t *)calloc((size_t)M * N, sizeof(uint16_t));
    for (uint32_t i = 0; i < M * K; ++i) A[i] = hexrex_f32_to_fp16(frand(1.0f));
    for (uint32_t i = 0; i < K * N; ++i) B[i] = hexrex_f32_to_fp16(frand(0.5f));

    uint64_t pcyc = 0;
    double t0 = hexrex_now_sec();
    rc = hexrex_sess_probe_hmx_fp16(sess, A, B, M, N, K, C, &pcyc);
    double dt_ms = (hexrex_now_sec() - t0) * 1e3;

    int ok = rc == HEXREX_OK;
    double dot = 0, na = 0, nb = 0, max_err = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                ref += hexrex_fp16_to_f32(A[m * K + k]) * hexrex_fp16_to_f32(B[k * N + n]);
            }
            float got = hexrex_fp16_to_f32(C[m * N + n]);
            double e = fabs((double)got - ref);
            if (e > max_err) max_err = e;
            dot += (double)got * ref;
            na += (double)got * got;
            nb += (double)ref * ref;
        }
    }
    double cos_fp16 = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    printf("[PROBE FP16] 32x256x128: rc=%d time=%.3f ms pcycles=%llu cos=%.6f max_err=%.5f\n", rc, dt_ms,
           (unsigned long long)pcyc, cos_fp16, max_err);

    /* Test 2: Custom HX4_V81 4-bit MatMul [32 x 256] x [128 x 256]^T + soak */
    float *Wf = (float *)calloc((size_t)N * K, sizeof(float));
    hx4_v81_tile_t *Whx4 = (hx4_v81_tile_t *)calloc((size_t)(N >> 5) * (K >> 5), sizeof(hx4_v81_tile_t));
    float *Chx4 = (float *)calloc((size_t)M * N, sizeof(float));
    for (uint32_t i = 0; i < N * K; ++i) Wf[i] = frand(0.5f);
    quantize_hx4_host(Whx4, Wf, N, K);

    double best_ms = 1e9, sum_ms = 0.0;
    for (int it = 0; it < soak_iters; ++it) {
        double s0 = hexrex_now_sec();
        rc = hexrex_sess_probe_hx4_matmul(sess, A, Whx4, M, N, K, Chx4, &pcyc);
        ok &= rc == HEXREX_OK;
        double ms = (hexrex_now_sec() - s0) * 1e3;
        if (ms < best_ms) best_ms = ms;
        sum_ms += ms;
    }

    dot = na = nb = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < K; ++k) ref += hexrex_fp16_to_f32(A[m * K + k]) * Wf[n * K + k];
            float got = Chx4[m * N + n];
            dot += (double)got * ref;
            na += (double)got * got;
            nb += (double)ref * ref;
        }
    }
    double cos_hx4 = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    double gflops = (2.0 * M * N * K) / ((sum_ms / soak_iters) * 1e6);
    printf("[PROBE HX4]  32x256x128 (%d iters): rc=%d avg=%.3f ms best=%.3f ms (%.2f GFLOP/s) pcycles=%llu "
           "cos_vs_fp32=%.6f\n",
           soak_iters, rc, sum_ms / soak_iters, best_ms, gflops, (unsigned long long)pcyc, cos_hx4);
    ok &= check_long_dot(sess, 2048u);
    ok &= check_long_dot(sess, 7680u);
    if (hw.dsp_arch == 0x81u && hw.hmx_available) {
        /* One partial panel, a partial sixth prefetch, a seventh panel
         * submitted after startup, then two wraps with a partial tail. */
        ok &= check_panels(sess, 2u, 2048u, 32u, true);
        ok &= check_panels(sess, 12u, 2048u, 352u, true);
        ok &= check_panels(sess, 17u, 2048u, 416u, true);
        ok &= check_panels(sess, 32u, 2048u, 1056u, true);
        /* Odd final tiles and an unpaired output row on the short path. */
        ok &= check_panels(sess, 19u, 7680u, 288u, true);
        ok &= check_panels(sess, 19u, 6144u, 160u, true);
        ok &= check_panels(sess, 19u, 2048u, 352u, false);
        ok &= check_panels(sess, 34u, 2048u, 1056u, true);
        ok &= check_panels(sess, 34u, 7680u, 288u, true);
        ok &= check_panels(sess, 34u, 6144u, 160u, true);
        ok &= check_panels(sess, 34u, 10240u, 96u, true);
        ok &= check_panels(sess, 34u, 2048u, 352u, false);
        ok &= check_ffn(sess, 6144u, false);
        ok &= check_ffn(sess, 7680u, false);
        ok &= check_ffn(sess, 7680u, true);
        ok &= check_lm_greedy(sess);
        ok &= check_commit(sess);
        ok &= check_gqa(sess, GQA_PREFIX, 0);
        ok &= check_gqa(sess, GQA_TREE, 32);
        ok &= check_gqa(sess, GQA_TREE, 34);
        ok &= check_gqa(sess, GQA_DRAFT, 16);
        ok &= check_gqa(sess, GQA_PREFILL, 256);
        ok &= check_w4a8(sess, 1, 2048, 992);
        ok &= check_w4a8(sess, 34, 256, 64);
        ok &= check_w4a8(sess, 17, 7680, 288);
        ok &= check_w4a8(sess, 34, 2048, 2048);
    }
    printf("[MEM] Peak RSS (VmHWM): %.2f MiB | Final Temp: %.1f C\n", hexrex_get_peak_rss_bytes() / 1048576.0,
           hexrex_get_soc_temp_c());

    free(A);
    free(B);
    free(C);
    free(Wf);
    free(Whx4);
    free(Chx4);
    hexrex_sess_close(sess);
    return (ok && cos_fp16 > 0.9999 && cos_hx4 > 0.99) ? 0 : 1;
}
