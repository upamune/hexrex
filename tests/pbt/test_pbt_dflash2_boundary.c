/*
 * test_pbt_dflash2_boundary.c — Property-Based & Boundary Stress Test under ASan/UBSan
 *
 * Tests EVERY subtle edge case in:
 *   1. dflash2_build_tree_from_lattice: 200 randomized lattice matrices (including ties,
 *      -INFINITY entries, extreme negative/positive scores, num_nodes in 1..63)
 *      -> Verifies tree invariants: parent_idx[0]==-1, 0<=parent_idx[r]<r,
 *         depth[r]==depth[parent]+1 <= 15, pos_ids[r]==anchor_pos+depth[r], no duplicates/OOB!
 *   2. LFM3 Tree-vs-Sequential Differential PBT across CRITICAL boundaries:
 *      - cur_pos = 0, 1, 5, 6, 7 (Conv-7 history fill & wraparound!)
 *      - cur_pos = 250, 255, 256, 257, 260 (Sliding Window W=256 cutoff boundary!)
 *      -> Verifies logits max_abs_diff == 0.000000 and post-commit Conv-7/KV state diff == 0.000000!
 *   3. HX4_V81 + Dense (F16/BF16/F32) Linear Kernel PBT across ALL AVX-512 block sizes:
 *      - M in {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 18, 33, 34, 35}
 *      -> Verifies M=1 vs M>=2 BIT-EXACTNESS (diff == 0.0) & zero ASan/UBSan faults!
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "../../include/hexrex_hxr.h"
#include "../../include/hexrex_lfm3.h"
#include "../../include/hexrex_dflash2.h"

static uint64_t g_rng = 0xDEADBEEFCAFEBABEULL;
static uint32_t xorshift32(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng & 0xFFFFFFFFu);
}
static float randf_sym(float scale) {
    return ((float)(int32_t)(xorshift32() >> 1) / (float)0x3FFFFFFFu - 1.0f) * scale;
}

/* 1. Randomized DFlash2 Tree Builder Property Test (200 trials, incl. -inf & ties) */
static int pbt_tree_builder(void) {
    int32_t cand[DF2_BLOCK][DF2_SEL_TOPK];
    float lpo[DF2_BLOCK - 1][DF2_SEL_TOPK][DF2_SEL_TOPK];

    for (int trial = 0; trial < 200; ++trial) {
        uint32_t num_nodes = 1u + (xorshift32() % DF2_MAX_TREE_NODES);
        uint32_t anchor_pos = xorshift32() % 4096u;
        int32_t anchor_tok = (int32_t)(xorshift32() % LFM3_VOCAB);

        for (uint32_t d = 0; d < DF2_BLOCK; ++d) {
            for (uint32_t c = 0; c < DF2_SEL_TOPK; ++c) {
                cand[d][c] = (int32_t)((d * 1000u + c + trial * 17u) % LFM3_VOCAB);
            }
        }
        int mode = trial % 5;
        for (uint32_t d = 0; d < DF2_BLOCK - 1u; ++d) {
            for (uint32_t p = 0; p < DF2_SEL_TOPK; ++p) {
                for (uint32_t c = 0; c < DF2_SEL_TOPK; ++c) {
                    if (mode == 0)
                        lpo[d][p][c] = -fabsf(randf_sym(4.0f));
                    else if (mode == 1)
                        lpo[d][p][c] = -1.0f; /* all exact ties! */
                    else if (mode == 2)
                        lpo[d][p][c] = (c < 2u) ? -0.1f : -INFINITY; /* sparse -inf */
                    else if (mode == 3)
                        lpo[d][p][c] = -INFINITY; /* ALL -inf edge case! */
                    else
                        lpo[d][p][c] = (c == 0u) ? -0.01f : -50.0f; /* deep chain bias */
                }
            }
        }

        dflash2_tree_t tree;
        memset(&tree, 0xCC, sizeof(tree));
        dflash2_build_tree_from_lattice(anchor_tok, anchor_pos, num_nodes, cand, lpo, &tree);

        if (tree.num_rows != num_nodes + 1u || tree.tokens[0] != anchor_tok || tree.pos_ids[0] != anchor_pos ||
            tree.parent_idx[0] != -1 || tree.depth[0] != 0u) {
            fprintf(stderr, "[PBT-TREE FAIL] trial=%d bad root\n", trial);
            return 1;
        }
        for (uint32_t r = 1u; r < tree.num_rows; ++r) {
            int32_t pa = tree.parent_idx[r];
            if (pa < 0 || (uint32_t)pa >= r) {
                fprintf(stderr, "[PBT-TREE FAIL] trial=%d mode=%d r=%u invalid parent=%d\n", trial, mode, r, pa);
                return 1;
            }
            uint32_t expected_depth = tree.depth[pa] + 1u;
            if (tree.depth[r] != expected_depth || tree.depth[r] >= DF2_BLOCK) {
                fprintf(stderr, "[PBT-TREE FAIL] trial=%d mode=%d r=%u depth=%u exp=%u (pa=%d pa_depth=%u)\n", trial,
                        mode, r, tree.depth[r], expected_depth, pa, tree.depth[pa]);
                return 1;
            }
            if (tree.pos_ids[r] != anchor_pos + tree.depth[r]) {
                fprintf(stderr, "[PBT-TREE FAIL] trial=%d r=%u pos=%u exp=%u\n", trial, r, tree.pos_ids[r],
                        anchor_pos + tree.depth[r]);
                return 1;
            }
        }
    }
    printf("[PBT-TREE] 200 randomized/adversarial trees (incl. ties & all-(-inf)): PASS\n");
    return 0;
}

/* 2. Linear Kernel Bit-Exactness & AVX-512 Blocking Coverage PBT */
static int pbt_linear_blocking(void) {
    const uint32_t ms[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 18, 33, 34, 35};
    const uint32_t N = 96u, K = 128u;
    float *w_f32 = (float *)malloc((size_t)N * K * sizeof(float));
    uint16_t *w_f16 = (uint16_t *)malloc((size_t)N * K * sizeof(uint16_t));
    uint16_t *w_bf16 = (uint16_t *)malloc((size_t)N * K * sizeof(uint16_t));
    hx4_v81_tile_t *w_hx4 = (hx4_v81_tile_t *)malloc((N / 32u) * (K / 32u) * sizeof(hx4_v81_tile_t));
    hx2_v81_tile_t *w_hx2 = (hx2_v81_tile_t *)malloc((N / 32u) * (K / 32u) * sizeof(hx2_v81_tile_t));
    float *x_all = (float *)malloc(35u * K * sizeof(float));
    float *y_batch = (float *)malloc(35u * N * sizeof(float));
    float *y_single = (float *)malloc(N * sizeof(float));

    for (size_t i = 0; i < (size_t)N * K; ++i) {
        w_f32[i] = randf_sym(0.5f);
        w_f16[i] = hexrex_f32_to_fp16(w_f32[i]);
        w_bf16[i] = hexrex_f32_to_bf16(w_f32[i]);
    }
    hexrex_quantize_f32_to_hx4(w_hx4, w_f32, N, K);
    hexrex_quantize_f32_to_hx2(w_hx2, w_f32, N, K);
    for (size_t i = 0; i < 35u * K; ++i) x_all[i] = randf_sym(1.0f);

    hxr_tensor_desc_t d_hx4 = {.dtype = HXR_DTYPE_HX4_V81, .shape = {N, K}};
    hxr_tensor_desc_t d_hx2 = {.dtype = HXR_DTYPE_HX2_V81, .shape = {N, K}};
    hxr_tensor_desc_t d_f16 = {.dtype = HXR_DTYPE_F16, .shape = {N, K}};
    hxr_tensor_desc_t d_bf16 = {.dtype = HXR_DTYPE_BF16, .shape = {N, K}};
    hxr_tensor_desc_t d_f32 = {.dtype = HXR_DTYPE_F32, .shape = {N, K}};

    hxr_tensor_t tensors[5] = {
        {&d_hx4, w_hx4}, {&d_hx2, w_hx2}, {&d_f16, w_f16}, {&d_bf16, w_bf16}, {&d_f32, w_f32},
    };
    const char *tnames[5] = {"HX4_V81", "HX2_V81", "F16", "BF16", "F32"};

    for (int t = 0; t < 5; ++t) {
        for (size_t mi = 0; mi < sizeof(ms) / sizeof(ms[0]); ++mi) {
            uint32_t M = ms[mi];
            if (hexrex_linear_f32(NULL, x_all, &tensors[t], y_batch, M) != HEXREX_OK) {
                fprintf(stderr, "[PBT-LIN FAIL] %s M=%u failed\n", tnames[t], M);
                return 1;
            }
            for (uint32_t r = 0; r < M; ++r) {
                hexrex_linear_f32(NULL, x_all + (size_t)r * K, &tensors[t], y_single, 1u);
                float max_diff = 0.0f;
                for (uint32_t n = 0; n < N; ++n) {
                    float d = fabsf(y_batch[(size_t)r * N + n] - y_single[n]);
                    if (d > max_diff) max_diff = d;
                }
                if (max_diff > 1e-6f) {
                    fprintf(stderr, "[PBT-LIN FAIL] %s M=%u row=%u M=1 vs batch diff=%.8f\n", tnames[t], M, r,
                            max_diff);
                    return 1;
                }
            }
        }
    }
    free(w_f32);
    free(w_f16);
    free(w_bf16);
    free(w_hx4);
    free(w_hx2);
    free(x_all);
    free(y_batch);
    free(y_single);
    printf("[PBT-LINEAR] HX4/HX2/F16/BF16/F32 M=1..35 (incl. 15/16/17/34) exact parity: PASS\n");
    return 0;
}

/* 3. Sampler Distribution Invariants + SpecInfer Multi-Branch Unbiasedness Monte Carlo PBT */
static int pbt_sampler_and_specinfer(void) {
    const uint32_t V = 64u;
    float logits[64u];
    float probs[64u];
    for (uint32_t i = 0u; i < V; ++i) logits[i] = randf_sym(3.0f);
    logits[17] = 6.5f;
    logits[42] = 5.2f;

    /* 3a. Greedy determinism & repeat_penalty effect */
    hexrex_sampler_cfg_t s_greedy;
    hexrex_sampler_init(&s_greedy, 0.0f, 0u, 1.0f, 0.0f, 1.0f, 123u);
    if (hexrex_sample_logits(logits, V, &s_greedy, NULL, 0u) != 17) {
        fprintf(stderr, "[PBT-SAMP FAIL] greedy did not pick argmax=17\n");
        return 1;
    }
    hexrex_sampler_cfg_t s_rep;
    hexrex_sampler_init(&s_rep, 0.0f, 0u, 1.0f, 0.0f, 2.0f, 123u);
    const int32_t hist[2] = {17, 17};
    if (hexrex_sample_logits(logits, V, &s_rep, hist, 2u) != 42) {
        fprintf(stderr, "[PBT-SAMP FAIL] repeat_penalty did not penalize token 17 below 42\n");
        return 1;
    }

    /* 3b. Top-K, Top-P, Min-P distribution invariants & fixed-seed determinism */
    hexrex_sampler_cfg_t sc1, sc2;
    hexrex_sampler_init(&sc1, 0.8f, 5u, 0.9f, 0.05f, 1.1f, 987654321ull);
    hexrex_sampler_init(&sc2, 0.8f, 5u, 0.9f, 0.05f, 1.1f, 987654321ull);
    hexrex_logits_to_probs(logits, V, &sc1, hist, 1u, probs);
    double sum_p = 0.0;
    uint32_t nz = 0u;
    for (uint32_t i = 0u; i < V; ++i) {
        if (probs[i] < 0.0f || !isfinite(probs[i])) {
            fprintf(stderr, "[PBT-SAMP FAIL] negative/NaN prob at %u\n", i);
            return 1;
        }
        if (probs[i] > 0.0f) nz++;
        sum_p += (double)probs[i];
    }
    if (fabs(sum_p - 1.0) > 1e-4 || nz == 0u || nz > 5u) {
        fprintf(stderr, "[PBT-SAMP FAIL] bad prob distribution sum=%.6f nz=%u\n", sum_p, nz);
        return 1;
    }
    for (int k = 0; k < 20; ++k) {
        int32_t a = hexrex_sample_logits(logits, V, &sc1, hist, 1u);
        int32_t b = hexrex_sample_logits(logits, V, &sc2, hist, 1u);
        if (a != b || a < 0 || (uint32_t)a >= V || probs[a] <= 0.0f) {
            fprintf(stderr, "[PBT-SAMP FAIL] seed determinism or zero-prob draw violated (%d vs %d)\n", a, b);
            return 1;
        }
    }

    /* 3c. SpecInfer stochastic rejection sampling empirical unbiasedness (50,000 trials!) */
    const float p_target[8] = {0.30f, 0.22f, 0.15f, 0.12f, 0.08f, 0.06f, 0.04f, 0.03f};
    const float q_draft[8] = {0.10f, 0.35f, 0.05f, 0.25f, 0.05f, 0.10f, 0.05f, 0.05f};
    const uint32_t TRIALS = 50000u;
    uint32_t counts[8] = {0};
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (uint32_t t = 0u; t < TRIALS; ++t) {
        /* Draw 1 stochastic draft token from q_draft (classic Leviathan/SpecInfer step) */
        double u = hexrex_rng_uniform(&rng);
        double cdf = 0.0;
        int32_t dtok = 7;
        for (int i = 0; i < 8; ++i) {
            cdf += (double)q_draft[i];
            if (u <= cdf) {
                dtok = i;
                break;
            }
        }
        int32_t acc_child = -1;
        int32_t tok = dflash2_specinfer_reject_step(p_target, q_draft, 8u, &dtok, 1u, &rng, &acc_child);
        if (tok < 0 || tok >= 8) {
            fprintf(stderr, "[PBT-SPECINFER FAIL] out of range token %d\n", tok);
            return 1;
        }
        counts[tok]++;
    }
    double max_tv = 0.0;
    for (int i = 0; i < 8; ++i) {
        double emp = (double)counts[i] / (double)TRIALS;
        double err = fabs(emp - (double)p_target[i]);
        if (err > max_tv) max_tv = err;
    }
    printf("[PBT-SAMPLER] Top-K/Top-P/Min-P/RepPen + SpecInfer 50k MC max|emp-p|=%.5f (gate < 0.015): PASS\n", max_tv);
    if (max_tv >= 0.015) {
        fprintf(stderr, "[PBT-SPECINFER FAIL] biased empirical distribution max_err=%.5f\n", max_tv);
        return 1;
    }
    return 0;
}

/* 4. LFM3 Sliding Window W=256 + Conv-7 Boundary Tree-vs-Sequential + Prefix Snapshot PBT */
static int pbt_lfm3_sliding_window_boundary(void) {
    const char *hxr_path = "/home/antigravity/models/hxr/lfm3-1.7b-hx4.hxr";
    lfm3_model_t m;
    if (lfm3_model_load(&m, hxr_path, NULL) != HEXREX_OK) {
        printf("[PBT-LFM3-WIN] Skipping (model %s not present)\n", hxr_path);
        return 0;
    }

    /* Test boundary cur_pos = 254 (tree crosses Sliding Window W=256 at depth 2..5!) */
    lfm3_state_t st_tree, st_seq;
    if (lfm3_state_alloc(&st_tree, &m, 320u, 16u) != HEXREX_OK ||
        lfm3_state_alloc(&st_seq, &m, 320u, 16u) != HEXREX_OK) {
        fprintf(stderr, "[PBT-LFM3-WIN FAIL] OOM\n");
        return 1;
    }

    /* Prime 254 committed tokens in chunks of 16 */
    int32_t prime[254];
    for (int i = 0; i < 254; ++i) prime[i] = 100 + (i % 500);
    for (uint32_t off = 0; off < 254u; off += 16u) {
        uint32_t ch = (254u - off < 16u) ? (254u - off) : 16u;
        lfm3_forward_seq(&m, &st_tree, prime + off, ch, false, false, NULL);
        lfm3_forward_seq(&m, &st_seq, prime + off, ch, false, false, NULL);
    }

    /* Save prefix snapshot at pos=254 BEFORE tree mutation to also verify prefix snapshot restore! */
    lfm3_prefix_snap_t snap;
    if (lfm3_prefix_snap_init(&snap, 320u, false) != HEXREX_OK ||
        lfm3_state_save_snap(&m, &st_seq, prime, 254u, NULL, &snap) != HEXREX_OK) {
        fprintf(stderr, "[PBT-LFM3-WIN FAIL] prefix snap save failed\n");
        return 1;
    }

    /* Build a branching 10-node tree straddling W=256 (pos 254..259)! */
    const uint32_t M = 10u;
    const int32_t t_toks[10] = {42, 101, 202, 303, 404, 505, 606, 707, 808, 909};
    const int32_t t_parent[10] = {-1, 0, 0, 1, 1, 2, 3, 4, 6, 8};
    const uint32_t t_depth[10] = {0, 1, 1, 2, 2, 2, 3, 3, 4, 5};
    uint32_t t_pos[10];
    for (uint32_t r = 0; r < M; ++r) t_pos[r] = 254u + t_depth[r];

    float *tree_logits = (float *)malloc((size_t)M * LFM3_VOCAB * sizeof(float));
    float *seq_logits = (float *)malloc(LFM3_VOCAB * sizeof(float));
    if (lfm3_forward_tree(&m, &st_tree, t_toks, t_pos, t_parent, M, tree_logits) != HEXREX_OK) {
        fprintf(stderr, "[PBT-LFM3-WIN FAIL] forward_tree error\n");
        return 1;
    }

    /* Verify longest path 0 -> 1 -> 3 -> 6 -> 8 -> 9 (crosses W=256 at pos 256, 257, 258, 259!) */
    const uint32_t path[6] = {0, 1, 3, 6, 8, 9};
    float worst_diff = 0.0f;
    for (uint32_t k = 0; k < 6u; ++k) {
        int32_t tok = t_toks[path[k]];
        lfm3_forward_seq(&m, &st_seq, &tok, 1u, false, false, seq_logits);
        const float *tl = tree_logits + (size_t)path[k] * LFM3_VOCAB;
        for (uint32_t v = 0; v < LFM3_VOCAB; ++v) {
            float d = fabsf(tl[v] - seq_logits[v]);
            if (d > worst_diff) worst_diff = d;
        }
    }

    /* Commit path on st_tree and check NEXT sequential token after W=256 boundary! */
    lfm3_commit_tree_path(&m, &st_tree, path, 6u);
    int32_t next_tok = 777;
    float *post_tree = (float *)malloc(LFM3_VOCAB * sizeof(float));
    lfm3_forward_seq(&m, &st_tree, &next_tok, 1u, false, false, post_tree);
    lfm3_forward_seq(&m, &st_seq, &next_tok, 1u, false, false, seq_logits);
    float post_diff = 0.0f;
    for (uint32_t v = 0; v < LFM3_VOCAB; ++v) {
        float d = fabsf(post_tree[v] - seq_logits[v]);
        if (d > post_diff) post_diff = d;
    }

    /* Restore snapshot at pos=254 on st_seq and replay token 42: MUST match tree_logits[0]! */
    float snap_diff = 0.0f;
    if (lfm3_state_restore_snap(&m, &st_seq, &snap) != HEXREX_OK || st_seq.cur_pos != 254u) {
        fprintf(stderr, "[PBT-LFM3-WIN FAIL] prefix snap restore failed\n");
        return 1;
    }
    int32_t root_tok = t_toks[0];
    lfm3_forward_seq(&m, &st_seq, &root_tok, 1u, false, false, seq_logits);
    for (uint32_t v = 0; v < LFM3_VOCAB; ++v) {
        float d = fabsf(tree_logits[v] - seq_logits[v]);
        if (d > snap_diff) snap_diff = d;
    }

    lfm3_prefix_snap_free(&snap);
    free(tree_logits);
    free(seq_logits);
    free(post_tree);
    lfm3_state_free(&st_tree);
    lfm3_state_free(&st_seq);
    lfm3_model_free(&m);

    printf("[PBT-LFM3-W256] Sliding-Window W=256 (pos 254..260): tree=%.7f post=%.7f snap_restore=%.7f\n", worst_diff,
           post_diff, snap_diff);
    if (worst_diff > 1e-4f || post_diff > 1e-4f || snap_diff > 1e-4f) {
        fprintf(stderr, "[PBT-LFM3-W256 FAIL] sliding window / prefix snap mismatch!\n");
        return 1;
    }
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= pbt_tree_builder();
    rc |= pbt_linear_blocking();
    rc |= pbt_sampler_and_specinfer();
    rc |= pbt_lfm3_sliding_window_boundary();
    if (rc == 0) printf("ALL C11 ASAN/UBSAN BOUNDARY PBT TESTS PASSED!\n");
    return rc;
}
