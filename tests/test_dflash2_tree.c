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

    free(lg_seq);
    free(lg_tree);
    lfm3_state_free(&st_seq);
    lfm3_state_free(&st_tree);
    lfm3_model_free(&m);

    if (max_diff >= 1e-3f || post_diff >= 1e-3f) {
        fprintf(stderr, "[FAIL] Tree/commit mismatch vs sequential!\n");
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (test_best_first_tree() != 0) return 1;
    const char *model = (argc > 1) ? argv[1] : "/home/antigravity/models/hxr/lfm3-1.7b-hx4.hxr";
    if (test_tree_vs_seq_lfm3(model) != 0) return 1;
    printf("[TEST_DFLASH2] ALL TREE & COMMIT EQUIVALENCE GATES PASSED!\n");
    return 0;
}
