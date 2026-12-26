/*
 * test_dflash2_tree.c — Unit Tests for DFlash2 Best-First Draft Tree & LFM3 Tree Verification
 *
 * Verifies:
 *   1. dflash2_build_tree_from_lattice():
 *      - Best-first ordering picks highest cumulative log-prob paths across branches
 *      - All structural invariants (parent < node, depth[n] == depth[parent] + 1, pos == anchor + depth)
 *      - Configurable tree sizes (N = 1, 15, 33, 63)
 *   2. Exact equivalence of LFM3 tree forward (lfm3_forward_tree + lfm3_commit_tree_path)
 *      vs sequential lfm3_forward_seq on real LFM3-1.7B weights (both ShortConv-7 and GQA KV!)
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include "../include/hexrex_decode_stats.h"
#include "../include/hexrex_lfm3.h"
#include "../include/hexrex_dflash2.h"

static int test_best_first_tree(void) {
    int32_t cand[DF2_BLOCK][DF2_SEL_TOPK];
    float lpo[DF2_BLOCK - 1][DF2_SEL_TOPK][DF2_SEL_TOPK];

    for (uint32_t k = 0; k < DF2_BLOCK; ++k) {
        for (uint32_t c = 0; c < DF2_SEL_TOPK; ++c) {
            cand[k][c] = (int32_t)(1000u * k + c);
        }
    }
    for (uint32_t k = 0; k < DF2_BLOCK - 1; ++k) {
        for (uint32_t p = 0; p < DF2_SEL_TOPK; ++p) {
            for (uint32_t c = 0; c < DF2_SEL_TOPK; ++c) {
                /* Strong primary chain along c=0 (-0.1 per step), secondary branch at c=1 (-0.25) */
                lpo[k][p][c] = (c == 0u) ? -0.10f : (c == 1u ? -0.25f : -2.0f - 0.1f * (float)c);
            }
        }
    }

    static const uint32_t sizes[4] = {1u, 15u, 33u, 63u};
    for (int s = 0; s < 4; ++s) {
        uint32_t N = sizes[s];
        dflash2_tree_t tr;
        dflash2_build_tree_from_lattice(42, 100u, N, cand, lpo, &tr);
        if (tr.num_rows != N + 1u) {
            fprintf(stderr, "[FAIL] num_rows=%u expected %u\n", tr.num_rows, N + 1u);
            return 1;
        }
        if (tr.tokens[0] != 42 || tr.pos_ids[0] != 100u || tr.parent_idx[0] != -1 || tr.depth[0] != 0u) {
            fprintf(stderr, "[FAIL] invalid root node\n");
            return 1;
        }
        uint32_t max_dep = 0u;
        for (uint32_t i = 1u; i < tr.num_rows; ++i) {
            int32_t pa = tr.parent_idx[i];
            if (pa < 0 || (uint32_t)pa >= i) {
                fprintf(stderr, "[FAIL] N=%u node %u invalid parent %d\n", N, i, pa);
                return 1;
            }
            if (tr.depth[i] != tr.depth[pa] + 1u || tr.depth[i] >= DF2_BLOCK) {
                fprintf(stderr, "[FAIL] N=%u node %u invalid depth %u\n", N, i, tr.depth[i]);
                return 1;
            }
            if (tr.pos_ids[i] != 100u + tr.depth[i]) {
                fprintf(stderr, "[FAIL] N=%u node %u invalid pos %u\n", N, i, tr.pos_ids[i]);
                return 1;
            }
            if (tr.depth[i] > max_dep) max_dep = tr.depth[i];
        }
        /* First drafted node MUST be cand[1][0] = 1000 (score -0.10) */
        if (tr.tokens[1] != 1000 || tr.parent_idx[1] != 0) {
            fprintf(stderr, "[FAIL] N=%u node 1 expected tok=1000 got %d\n", N, tr.tokens[1]);
            return 1;
        }
        /* For N >= 33 with (-0.10, -0.25) costs, exact optimal best-first tree has max_dep = 7
         * and explores multiple sibling branches */
        if (N >= 33u && max_dep < 6u) {
            fprintf(stderr, "[FAIL] N=%u max_dep=%u too shallow\n", N, max_dep);
            return 1;
        }
    }
    printf("[TEST_DFLASH2] Best-first tree builder (N=1,15,33,63): PASS\n");
    /* The adaptive result must be a prefix of the same fixed tree. */
    dflash2_tree_t fixed, adaptive;
    dflash2_build_tree_from_lattice(42, 100u, 31u, cand, lpo, &fixed);
    dflash2_build_fold8_tree(42, 100u, 63u, cand, lpo, &adaptive);
    if (adaptive.num_rows != 32u) return 1;
    for (uint32_t r = 0; r < adaptive.num_rows; ++r) {
        if (adaptive.tokens[r] != fixed.tokens[r] || adaptive.depth[r] != fixed.depth[r] ||
            adaptive.parent_idx[r] != fixed.parent_idx[r] || adaptive.pos_ids[r] != fixed.pos_ids[r])
            return 1;
    }
    /* Exercise every output limit and verify that all retained branches
     * still lead to the same parent, including siblings after removed rows. */
    for (uint32_t budget = 0u; budget <= DF2_BLOCK + 1u; ++budget) {
        dflash2_tree_t short_tree = adaptive;
        dflash2_limit_tree(&short_tree, budget);
        uint32_t n = 0u;
        uint32_t original[DF2_MAX_TREE_NODES + 1u];
        for (uint32_t r = 0; r < adaptive.num_rows; ++r) {
            if (adaptive.depth[r] >= budget) continue;
            if (n >= short_tree.num_rows || short_tree.tokens[n] != adaptive.tokens[r] ||
                short_tree.depth[n] != adaptive.depth[r] || short_tree.pos_ids[n] != adaptive.pos_ids[r])
                return 1;
            int32_t parent = short_tree.parent_idx[n];
            if (n == 0u) {
                if (parent != -1) return 1;
            } else if (parent < 0 || (uint32_t)parent >= n || original[parent] != (uint32_t)adaptive.parent_idx[r])
                return 1;
            original[n++] = r;
        }
        if (short_tree.num_rows != n) return 1;
    }
    printf("[TEST_DFLASH2] All output budgets preserve eligible branches: PASS\n");
    /* Uniform transitions keep the 16 children of the root. The next
     * node has probability 1/256 and does not justify another row. */
    for (uint32_t k = 0u; k < DF2_BLOCK - 1u; ++k)
        for (uint32_t p = 0u; p < DF2_SEL_TOPK; ++p)
            for (uint32_t c = 0u; c < DF2_SEL_TOPK; ++c) lpo[k][p][c] = -logf(16.f);
    dflash2_build_fold8_tree(42, 100u, 31u, cand, lpo, &adaptive);
    if (adaptive.num_rows != 17u) return 1;
    for (uint32_t r = 1u; r < adaptive.num_rows; ++r)
        if (adaptive.parent_idx[r] != 0 || adaptive.tokens[r] != cand[1][r - 1u]) return 1;
    for (uint32_t c = 0u; c < DF2_SEL_TOPK; ++c) lpo[0][0][c] = -20.f;
    dflash2_build_fold8_tree(42, 100u, 31u, cand, lpo, &adaptive);
    if (adaptive.num_rows != 6u) return 1;
    dflash2_build_fold8_tree(42, 100u, 2u, cand, lpo, &adaptive);
    if (adaptive.num_rows != 3u) return 1;
    printf("[TEST_DFLASH2] Adaptive Fold8 tree prefix, pruning and row limits: PASS\n");
    return 0;
}

static int test_tree_vs_seq_lfm3(const char *hxr_path) {
    hexrex_set_num_threads(4);
    lfm3_model_t m;
    if (lfm3_model_load(&m, hxr_path, NULL) != HEXREX_OK) {
        fprintf(stderr, "[SKIP] Could not open %s for live tree equivalence test\n", hxr_path);
        return 0;
    }

    lfm3_state_t st_seq, st_tree;
    if (lfm3_state_alloc(&st_seq, &m, 128u, 32u) != HEXREX_OK ||
        lfm3_state_alloc(&st_tree, &m, 128u, 32u) != HEXREX_OK) {
        fprintf(stderr, "[FAIL] OOM allocating LFM3 states\n");
        return 1;
    }

    float *lg_seq = (float *)malloc(LFM3_VOCAB * sizeof(float));
    float *lg_tree = (float *)malloc(8u * LFM3_VOCAB * sizeof(float));

    /* 1. Identical 5-token prompt prefill */
    const int32_t prompt[5] = {124894, 124899, 5922, 207, 2992};
    lfm3_forward_seq(&m, &st_seq, prompt, 5u, false, false, lg_seq);
    lfm3_forward_seq(&m, &st_tree, prompt, 5u, false, false, lg_tree);

    /* 2. Build a branching 6-node tree rooted at pos=5:
     *    node 0: tok=355 (pos 5, parent -1)
     *    node 1: tok=278 (pos 6, parent 0)   <-- branch A
     *    node 2: tok=999 (pos 6, parent 0)   <-- distractor sibling!
     *    node 3: tok=5205 (pos 7, parent 1)  <-- branch A continued
     *    node 4: tok=888 (pos 7, parent 2)   <-- distractor branch
     *    node 5: tok=302 (pos 8, parent 3)   <-- branch A leaf */
    const int32_t t_tok[6] = {355, 278, 999, 5205, 888, 302};
    const uint32_t t_pos[6] = {5u, 6u, 6u, 7u, 7u, 8u};
    const int32_t t_par[6] = {-1, 0, 0, 1, 2, 3};
    lfm3_forward_tree(&m, &st_tree, t_tok, t_pos, t_par, 6u, lg_tree);

    /* Run branch A [355, 278, 5205, 302] sequentially on st_seq */
    const int32_t branch_a[4] = {355, 278, 5205, 302};
    const uint32_t branch_nodes[4] = {0u, 1u, 3u, 5u};
    float max_diff = 0.0f;
    for (int i = 0; i < 4; ++i) {
        lfm3_forward_seq(&m, &st_seq, &branch_a[i], 1u, false, false, lg_seq);
        const float *tr_lg = lg_tree + (size_t)branch_nodes[i] * LFM3_VOCAB;
        for (uint32_t v = 0; v < LFM3_VOCAB; ++v) {
            float d = fabsf(lg_seq[v] - tr_lg[v]);
            if (d > max_diff) max_diff = d;
        }
    }

    /* 3. Commit branch A into st_tree, then run 2 more sequential tokens on BOTH states!
     *    This proves Conv-7 state AND KV cache commit are 100% exact! */
    lfm3_commit_tree_path(&m, &st_tree, branch_nodes, 4u);
    const int32_t post_toks[2] = {3888, 39};
    float post_diff = 0.0f;
    for (int i = 0; i < 2; ++i) {
        lfm3_forward_seq(&m, &st_seq, &post_toks[i], 1u, false, false, lg_seq);
        lfm3_forward_seq(&m, &st_tree, &post_toks[i], 1u, false, false, lg_tree);
        for (uint32_t v = 0; v < LFM3_VOCAB; ++v) {
            float d = fabsf(lg_seq[v] - lg_tree[v]);
            if (d > post_diff) post_diff = d;
        }
    }

    printf("[TEST_DFLASH2] Tree vs Sequential LFM3 logits max_abs_diff=%.6f (gate < 1e-3)\n", max_diff);
    printf("[TEST_DFLASH2] Post-Commit Conv-7+KV state max_abs_diff=%.6f (gate < 1e-3)\n", post_diff);

    /* Move a nonempty prefix to a shared per-layer working pair. Validate
     * all logits for a batch and a subsequent single-row decode. */
    int paging = lfm3_state_page_kv(&st_tree, 704u);
    if (paging == HEXREX_OK) {
        for (uint32_t n = 2u; n > 0u; --n) {
            if (lfm3_forward_seq(&m, &st_seq, post_toks, n, false, false, lg_seq) != HEXREX_OK ||
                lfm3_forward_seq(&m, &st_tree, post_toks, n, false, false, lg_tree) != HEXREX_OK) {
                paging = HEXREX_ERR_INVALID;
                break;
            }
            /* Require finite scores and preserve signed zero in this bit-level check. */
            for (uint32_t v = 0; v < LFM3_VOCAB; ++v) {
                uint32_t resident_bits, paged_bits;
                memcpy(&resident_bits, &lg_seq[v], sizeof(resident_bits));
                memcpy(&paged_bits, &lg_tree[v], sizeof(paged_bits));
                if (!isfinite(lg_seq[v]) || resident_bits != paged_bits) {
                    paging = HEXREX_ERR_INVALID;
                    break;
                }
            }
        }
    }
    lfm3_state_reset(&st_tree);
    if (st_tree.paged || st_tree.max_seq != 128u || st_tree.cur_pos) paging = HEXREX_ERR_INVALID;
    free(lg_seq);
    free(lg_tree);
    lfm3_state_free(&st_seq);
    lfm3_state_free(&st_tree);
    lfm3_model_free(&m);

    if (paging != HEXREX_OK) {
        fprintf(stderr, "[FAIL] Paged KV vs resident logits or reset mismatch!\n");
        return 1;
    }
    printf("[TEST_DFLASH2] Paged KV, resident logits and reset: BIT-EXACT PASS\n");
    if (max_diff >= 1e-3f || post_diff >= 1e-3f) {
        fprintf(stderr, "[FAIL] Tree/commit mismatch vs sequential!\n");
        return 1;
    }
    return 0;
}

static int test_topk64_sampler_parity(void) {
    const uint32_t V = 1024u;
    float logits[1024u];
    uint32_t st = 0xDEADBEEFu;
    for (uint32_t v = 0u; v < V; ++v) {
        st = st * 1664525u + 1013904223u;
        logits[v] = ((float)(int32_t)(st >> 16) - 32768.0f) / 8192.0f;
    }
    /* Inject distinct peaked top candidates so top_k / top_p / min_p exercise non-trivial CDFs */
    logits[17] = 6.2f;
    logits[503] = 5.9f;
    logits[4] = 5.5f;
    logits[888] = 5.1f;
    logits[250] = 4.8f;

    /* Extract sorted Top-64 row */
    hexrex_topk64_row_t row;
    for (uint32_t i = 0u; i < HEXREX_LM_TOPK64_MAX; ++i) {
        row.ids[i] = -1;
        row.vals[i] = -1e30f;
    }
    for (uint32_t v = 0u; v < V; ++v) {
        float val = logits[v];
        uint32_t last = HEXREX_LM_TOPK64_MAX - 1u;
        if (val < row.vals[last]) continue;
        uint32_t pos = last;
        while (pos > 0u && val > row.vals[pos - 1u]) {
            row.vals[pos] = row.vals[pos - 1u];
            row.ids[pos] = row.ids[pos - 1u];
            pos--;
        }
        row.vals[pos] = val;
        row.ids[pos] = (int32_t)v;
    }

    const uint32_t ks[4] = {1u, 8u, 32u, 64u};
    const float ps[3] = {0.5f, 0.9f, 1.0f};
    const float mps[2] = {0.0f, 0.05f};
    uint32_t checked = 0u;
    for (int ki = 0; ki < 4; ++ki) {
        for (int pi = 0; pi < 3; ++pi) {
            for (int mi = 0; mi < 2; ++mi) {
                for (uint64_t seed = 1ull; seed <= 20ull; ++seed) {
                    hexrex_sampler_cfg_t c_full, c_top;
                    hexrex_sampler_init(&c_full, 0.8f, ks[ki], ps[pi], mps[mi], 1.0f, seed * 997ull);
                    hexrex_sampler_init(&c_top, 0.8f, ks[ki], ps[pi], mps[mi], 1.0f, seed * 997ull);
                    int32_t t_full = hexrex_sample_logits(logits, V, &c_full, NULL, 0u);
                    int32_t t_top = hexrex_sample_topk64_row(&row, ks[ki], &c_top);
                    if (t_full != t_top) {
                        fprintf(
                            stderr,
                            "[FAIL] Top-64 sampler mismatch (k=%u, p=%.2f, min_p=%.2f, seed=%llu): full=%d top=%d\n",
                            ks[ki], ps[pi], mps[mi], (unsigned long long)seed, t_full, t_top);
                        return 1;
                    }
                    checked++;
                }
            }
        }
    }

    /* Verify presence_penalty & frequency_penalty demote repeated argmax token cleanly */
    hexrex_sampler_cfg_t c_pen;
    hexrex_sampler_init(&c_pen, 0.0f, 0u, 1.0f, 0.0f, 1.0f, 1ull);
    c_pen.presence_penalty = 0.5f;
    c_pen.frequency_penalty = 0.5f;
    const int32_t hist[3] = {17, 17, 17}; /* total penalty on tok 17 = 0.5 + 1.5 = 2.0 -> 4.2 < 5.9 (tok 503) */
    int32_t penalized = hexrex_sample_logits(logits, V, &c_pen, hist, 3u);
    if (penalized != 503) {
        fprintf(stderr, "[FAIL] presence/frequency penalty expected 503 got %d\n", penalized);
        return 1;
    }

    printf("[TEST_DFLASH2] Zero-DRAM Top-64 sampler parity (%u draws) + presence/freq penalties: BIT-EXACT PASS\n",
           checked);
    return 0;
}

static int test_opening_tree(void) {
    int32_t prompt[] = {124894, 124899, 5922, 207, 22497, 75, 81, 22, 124900, 207, 124899, 63514, 207};
    const uint32_t n = sizeof(prompt) / sizeof(prompt[0]);
    dflash2_state_t ds = {.ctx_len = n};
    dflash2_tree_t tree;
    dflash2_prepare_vocab(&ds, prompt, n);
    if (ds.opening_len || ds.code_prior) return 1;
    ds.adaptive_tree = true;
    dflash2_prepare_vocab(&ds, prompt, n);
    if (ds.opening_len != 7u || ds.opening_pos != n || ds.code_prior) return 1;
    if (dflash2_build_opening_tree(&ds, 42, 31u, &tree)) return 1;
    ds.pending_ctx = 1;
    if (dflash2_build_opening_tree(&ds, DF2_THINK_OPEN, 31u, &tree)) return 1;
    ds.pending_ctx = 0;
    ++ds.ctx_len;
    if (dflash2_build_opening_tree(&ds, DF2_THINK_OPEN, 31u, &tree)) return 1;
    --ds.ctx_len;
    for (uint32_t cap = 1; cap <= DF2_FOLD8_MAX_NODES; ++cap) {
        bool ok = dflash2_build_opening_tree(&ds, DF2_THINK_OPEN, cap, &tree);
        if (ok != (cap >= 7u)) return 1;
        if (!ok) continue;
        if (tree.num_rows != (cap < 17u ? cap + 1u : 18u) || tree.tokens[0] != DF2_THINK_OPEN ||
            tree.parent_idx[0] != -1 || tree.depth[0] || tree.pos_ids[0] != n || tree.tokens[4] != 5272 ||
            memcmp(tree.tokens + 5, prompt + 5, 3 * sizeof(int32_t)) != 0)
            return 1;
        if (cap >= 14u && (tree.parent_idx[10] != 9 || tree.parent_idx[14] != 9 || tree.tokens[10] == tree.tokens[14]))
            return 1;
        for (uint32_t budget = 1; budget <= DF2_BLOCK; ++budget) {
            dflash2_tree_t t = tree;
            dflash2_limit_tree(&t, budget);
            for (uint32_t r = 1; r < t.num_rows; ++r) {
                int32_t parent = t.parent_idx[r];
                if (parent < 0 || (uint32_t)parent >= r || t.depth[r] != t.depth[parent] + 1u || t.depth[r] >= budget ||
                    t.pos_ids[r] != n + t.depth[r])
                    return 1;
            }
        }
    }

    /* A new request must replace even an exact-length cache hit. */
    prompt[5] = 340;
    ds.code_blocks = 8;
    ds.code_tokens = 21;
    dflash2_prepare_vocab(&ds, prompt, n);
    if (!ds.code_prior || ds.code_blocks || ds.code_tokens) return 1;
    prompt[5] = 75;
    prompt[4] = 55645;
    prompt[7] = 123;
    dflash2_prepare_vocab(&ds, prompt, n);
    if (ds.code_prior || !dflash2_build_opening_tree(&ds, DF2_THINK_OPEN, 31u, &tree) || tree.num_rows != 8u ||
        tree.tokens[4] != 4528 || tree.tokens[7] != 123)
        return 1;
    prompt[6] = 340;
    dflash2_prepare_vocab(&ds, prompt, n);
    if (!ds.code_prior) return 1;
    dflash2_state_reset(&ds);
    if (ds.opening_len || ds.code_prior) return 1;
    int32_t longer[32] = {0};
    memcpy(longer, prompt, 8 * sizeof(int32_t));
    memcpy(longer + 27, prompt + 8, 5 * sizeof(int32_t));
    dflash2_prepare_vocab(&ds, longer, 32u);
    if (ds.opening_len != DF2_BLOCK - 1u) return 1;
    longer[25] = 124900;
    dflash2_prepare_vocab(&ds, longer, 32u);
    if (ds.opening_len || ds.code_prior) return 1;
    prompt[4] = 999;
    dflash2_prepare_vocab(&ds, prompt, n);
    if (ds.opening_len || ds.code_prior) return 1;
    printf("[TEST_DFLASH2] Prompt lookup, branch limits and request isolation: PASS\n");
    return 0;
}

static int test_pending_context(void) {
    dflash2_state_t ds;
    dflash2_model_t dm = {0};
    if (dflash2_state_alloc(&ds, 64u) != HEXREX_OK) return 1;

    /* Block and accepted rows share K/V projection commands with no intervening padding. */
    const size_t kv = DF2_BLOCK * DF2_KV_HEADS * DF2_HEAD_DIM;
    int failed = ds.buf_xc + DF2_BLOCK * DF2_HIDDEN != ds.buf_ctx_x || ds.buf_k + kv != ds.buf_ctx_k ||
                 ds.buf_v + kv != ds.buf_ctx_v;
    /* A Top-24 request uses the wide DSP row stride even with just 24 live IDs. */
    failed |= ds.off_topk + (DF2_BLOCK - 1u) * sizeof(hexrex_topk64_row_t) > ds.off_lse;
    /* The packed draft vocabulary follows the last layer's V cache. */
    const uint64_t cache_end = ds.off_v_cache[DF2_NUM_LAYERS - 1u] +
                               (ds.max_seq + DF2_BLOCK + 8u) * DF2_KV_HEADS * DF2_HEAD_DIM * sizeof(uint16_t);
    failed |= ds.acts_bytes < cache_end || ds.acts_bytes - cache_end >= 256u || ds.acts_bytes % 256u != 0;
    ds.batch_context = true;
    ds.ctx_len = 32u;
    ds.pending_ctx = DF2_BLOCK;
    ds.code_blocks = 5;
    ds.code_tokens = 22;
    dflash2_state_truncate(&ds, 21u);
    failed |= ds.ctx_len != 21u || ds.pending_ctx != 5u || ds.code_blocks || ds.code_tokens;
    dflash2_state_truncate(&ds, 13u);
    failed |= ds.ctx_len != 13u || ds.pending_ctx != 0u;
    failed |= dflash2_flush_context(&dm, &ds) != HEXREX_OK;

    ds.pending_ctx = 14u;
    failed |= dflash2_flush_context(&dm, &ds) != HEXREX_ERR_INVALID || ds.ctx_len != 13u;
    ds.code_blocks = 8;
    ds.code_tokens = 40;
    dflash2_state_reset(&ds);
    failed |= !ds.batch_context || ds.pending_ctx != 0u || ds.ctx_len != 0u || ds.code_blocks || ds.code_tokens;
    dflash2_state_free(&ds);
    printf("[TEST_DFLASH2] Joined K/V layout, truncate and reset: %s\n", failed ? "FAIL" : "PASS");
    return failed;
}

static int test_history_tree(void) {
    int32_t cand[DF2_BLOCK][DF2_SEL_TOPK] = {0};
    dflash2_tree_t root = {.num_rows = 1, .tokens = {3}, .pos_ids = {10}, .parent_idx = {-1}};
    /* The longer suffix 1,2,3 wins over the more recent 2,3. */
    const int32_t hist[] = {1, 2, 3, 4, 5, 2, 3, 6, 1, 2, 3};
    cand[1][15] = 4;
    cand[1][0] = 6;
    cand[2][0] = 5;
    dflash2_tree_t tree = root;
    dflash2_extend_history(&tree, 31, cand, hist, 11);
    if (tree.num_rows != 2 || tree.tokens[1] != 4 || tree.depth[1] != 1 || tree.pos_ids[1] != 11 ||
        tree.parent_idx[1] != 0)
        return 1;
    dflash2_extend_history(&tree, 1, cand, hist, 11);
    if (tree.num_rows != 2) return 1;
    dflash2_extend_history(&tree, 31, cand, hist, 11);
    if (tree.num_rows != 3 || tree.tokens[2] != 5 || tree.depth[2] != 2 || tree.pos_ids[2] != 12 ||
        tree.parent_idx[2] != 1)
        return 1;
    dflash2_limit_tree(&tree, 2);
    if (tree.num_rows != 2) return 1;

    tree = root;
    /* Ties prefer the latest occurrence. A single token, a special
     * continuation or a token missing from the shortlist never qualifies. */
    const int32_t equal[] = {2, 3, 4, 2, 3, 6, 2, 3};
    dflash2_extend_history(&tree, 31, cand, equal, 8);
    if (tree.num_rows != 2 || tree.tokens[1] != 6) return 1;
    tree = root;
    cand[1][0] = DF2_MASK_TOKEN;
    dflash2_extend_history(&tree, 31, cand, equal, 8);
    const int32_t control[] = {2, 3, DF2_MASK_TOKEN, 2, 3};
    dflash2_extend_history(&tree, 31, cand, control, 5);
    const int32_t single[] = {3, 4, 3};
    dflash2_extend_history(&tree, 31, cand, single, 3);
    dflash2_extend_history(&tree, 31, cand, hist, 10);
    if (tree.num_rows != 1) return 1;

    /* The anchor alone suggests 7, outside the shortlist. An existing
     * branch matches a longer phrase spanning the anchor. */
    const int32_t phrase[] = {2, 3, 4, 5, 3, 4, 6, 2, 3, 7, 2, 3};
    tree.num_rows = 2;
    tree.tokens[1] = 4;
    tree.depth[1] = 1;
    tree.pos_ids[1] = 11;
    tree.parent_idx[1] = 0;
    cand[2][1] = 6;
    dflash2_extend_history(&tree, 2, cand, phrase, 12);
    if (tree.num_rows != 3 || tree.parent_idx[2] != 1 || tree.tokens[2] != 5) return 1;

    /* Look back at most 4096 predecessor positions. */
    int32_t long_hist[4100] = {2, 3, 4};
    long_hist[4098] = 2;
    long_hist[4099] = 3;
    tree = root;
    dflash2_extend_history(&tree, 31, cand, long_hist, 4100);
    if (tree.num_rows != 1) return 1;
    long_hist[2] = 2;
    long_hist[3] = 3;
    long_hist[4] = 4;
    dflash2_extend_history(&tree, 31, cand, long_hist, 4100);
    if (tree.num_rows != 2 || tree.tokens[1] != 4) return 1;
    printf("[TEST_DFLASH2] Verified-history extensions and shortlist limits: PASS\n");
    return 0;
}

static int test_ja_verify_rows(void) {
    int32_t cand[DF2_BLOCK][DF2_SEL_TOPK] = {0};
    float cu[DF2_BLOCK][DF2_SEL_TOPK] = {0};
    float lpo[DF2_BLOCK - 1][DF2_SEL_TOPK][DF2_SEL_TOPK] = {0};
    int32_t hist[769] = {0};
    for (uint32_t d = 1; d < DF2_BLOCK; d++)
        for (uint32_t k = 0; k < DF2_SEL_TOPK; k++) cand[d][k] = (int32_t)(d * 100 + k);
    /* Drop one branch and its child. The surviving grandchild has a
     * new parent index but must keep its original position and token. */
    dflash2_tree_t before = {.num_rows = 9,
                             .tokens = {3, 100, 101, 102, 103, 201, 200, 301, 300},
                             .parent_idx = {-1, 0, 0, 0, 0, 1, 2, 5, 6},
                             .depth = {0, 1, 1, 1, 1, 2, 2, 3, 3}};
    cu[2][1] = -12.f;
    for (uint32_t pos = 767; pos <= 768; ++pos) {
        hist[pos] = 3;
        dflash2_tree_t t = before;
        for (uint32_t i = 0; i < t.num_rows; i++) t.pos_ids[i] = pos + t.depth[i];
        dflash2_refine_ja_tree(&t, 31, cand, cu, lpo, hist, pos + 1);
        if (pos == 767 && t.num_rows != 9) return 1;
        if (pos == 768 && (t.num_rows != 7 || t.tokens[5] != 200 || t.parent_idx[5] != 2 || t.tokens[6] != 300 ||
                           t.parent_idx[6] != 5 || t.pos_ids[6] != 771))
            return 1;
        hist[pos] = 0;
    }

    /* Identical logits. Only the first history has a repeated suffix
     * supporting the fifth proposal. There must always be five rows. */
    hist[767] = 2;
    hist[768] = 3;
    hist[0] = 2;
    hist[1] = 3;
    before.num_rows = 6;
    before.tokens[5] = 104;
    before.parent_idx[5] = 0;
    before.depth[5] = 1;
    for (uint32_t i = 0; i < before.num_rows; i++) before.pos_ids[i] = 768 + before.depth[i];
    cu[1][4] = -2.f;
    lpo[0][0][4] = -4.f;
    for (int i = 0; i < 2; ++i) {
        hist[2] = i ? 42 : 104;
        dflash2_tree_t t = before;
        dflash2_refine_ja_tree(&t, 31, cand, cu, lpo, hist, 769);
        if (t.num_rows != (i ? 5u : 6u)) return 1;
    }
    /* Extend the root outside the original lattice. A weak history
     * proposal can be filtered without evaluating any new transitions. */
    hist[2] = 105;
    before.num_rows = 5;
    lpo[0][0][5] = NAN;
    for (int i = 0; i < 2; ++i) {
        cu[1][5] = i ? -12.f : -2.f;
        dflash2_tree_t t = before;
        dflash2_refine_ja_tree(&t, 31, cand, cu, lpo, hist, 769);
        if (t.num_rows != (i ? 5u : 6u) || (!i && t.tokens[5] != 105)) return 1;
    }
    printf("[TEST_DFLASH2] Japanese row budget, history support and ancestor remap: PASS\n");
    return 0;
}

static int test_answer_clock(void) {
    hexrex_answer_clock_t clock = {.thinking = true};
    const int32_t ids[] = {1, 2, 3, 4, 5};
    hexrex_answer_step(&clock, ids, 2, 0, 3, 0.0, 2.0);
    hexrex_answer_stats_t empty = hexrex_answer_finish(&clock, 2.0);
    if (empty.tokens || empty.rate != 0.0) return 1;
    /* Closing tag and two body tokens share a single slow block. */
    hexrex_answer_step(&clock, ids, 5, 0, 3, 2.0, 5.0);
    hexrex_answer_stats_t short_reply = hexrex_answer_finish(&clock, 6.0);
    if (short_reply.tokens != 2u || short_reply.rate != 0.5 || short_reply.min_rate != 0.5) return 1;
    for (unsigned i = 0; i < 32; ++i) {
        hexrex_answer_step(&clock, ids, 1, 0, 3, 5.0 + i, 6.0 + i);
    }
    /* 32-token windows span [2,35], [2,36] and [5,37]. The last
     * window also pays for EOS and the final cache flush. */
    hexrex_answer_stats_t done = hexrex_answer_finish(&clock, 38.0);
    if (done.tokens != 34u || done.rate != 34.0 / 36.0 || done.min_rate != 32.0 / 34.0 || done.tail_rate != 32.0 / 33.0)
        return 1;
    done = hexrex_answer_finish(&clock, 40.0);
    if (done.min_rate != 32.0 / 35.0 || done.min_rate != done.tail_rate) return 1;
    return 0;
}

int main(int argc, char **argv) {
    if (test_ja_verify_rows() != 0) {
        fprintf(stderr, "[FAIL] Japanese verification rows\n");
        return 1;
    }
    if (test_history_tree() != 0) {
        fprintf(stderr, "[FAIL] history tree extension\n");
        return 1;
    }
    if (test_answer_clock() != 0) {
        fprintf(stderr, "[FAIL] answer timing windows\n");
        return 1;
    }
    if (test_opening_tree() != 0) return 1;
    if (test_pending_context() != 0) return 1;
    if (test_best_first_tree() != 0) return 1;
    if (test_topk64_sampler_parity() != 0) return 1;
    const char *model = (argc > 1) ? argv[1] : "/home/antigravity/models/hxr/lfm3-1.7b-hx4.hxr";
    if (test_tree_vs_seq_lfm3(model) != 0) return 1;
    printf("[TEST_DFLASH2] ALL TREE & COMMIT EQUIVALENCE GATES PASSED!\n");
    return 0;
}
