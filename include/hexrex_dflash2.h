/*
 * hexrex_dflash2.h — Specialized Bare-Metal DFlash2 Speculative Decoding Engine
 *
 * Target Drafter: LiquidAI/LFM3-1.7B-DFlash2 (5 layers, block_size=16, rank-256 selector)
 * Target Model:   LiquidAI/LFM3-1.7B (shares embed_tokens / lm_head at runtime)
 *
 * Exact architecture verified against native DFlash2 checkpoint & reference kernels:
 *   - Context encoder: concat 5 target tap residuals [2, 6, 10, 18, 22] -> fc [2048, 10240]
 *     -> hidden_norm -> per-layer K (k_layernorm + interleaved RoPE) & V into drafter KV cache
 *   - Block-16 bidirectional 5-layer transformer with block-local 2-tap dynamic conv
 *     (conv_group_size=16, NG=128) wrapping both attention and SwiGLU MLP sublayers
 *   - Shared target tied lm_head -> top-16 candidate selector + rank-256 predecessor/successor
 *     transition lattice -> best-first draft tree (configurable 1..63 nodes; 33 default for Fold8 Ultra)
 *   - Exact greedy tree verification against LFM3-1.7B via lfm3_forward_tree() + O(1) path commit
 */
#ifndef HEXREX_DFLASH2_H
#define HEXREX_DFLASH2_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "hexrex_types.h"
#include "hexrex_hxr.h"
#include "hexrex_lfm3.h"
#include "hexrex_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DF2_NUM_LAYERS     5u
#define DF2_HIDDEN         2048u
#define DF2_INTER          6144u
#define DF2_HEADS          16u
#define DF2_KV_HEADS       4u
#define DF2_HEAD_DIM       128u
#define DF2_BLOCK          16u
#define DF2_MASK_TOKEN     124893
#define DF2_THINK_OPEN     124901
#define DF2_CONV_GROUP     16u
#define DF2_CONV_NG        (DF2_HIDDEN / DF2_CONV_GROUP) /* 128 */
#define DF2_SEL_RANK       256u
#define DF2_SEL_TOPK       16u
#define DF2_MAX_TREE_NODES 63u

typedef struct {
    const float *input_layernorm;         /* [2048] F32 */
    const float *post_attention_layernorm;/* [2048] F32 */

    /* Attention block-local 2-tap dynamic conv */
    const float *attn_conv_base;          /* [2, 2, 2048] F32 */
    hxr_tensor_t attn_conv_proj;          /* [512, 2048] */

    /* Bidirectional GQA attention (no gate, no sandwich norm) */
    hxr_tensor_t q_proj;                  /* [2048, 2048] */
    hxr_tensor_t k_proj;                  /* [512, 2048] */
    hxr_tensor_t v_proj;                  /* [512, 2048] */
    hxr_tensor_t out_proj;                /* [2048, 2048] */
    const float *q_layernorm;             /* [128] F32 */
    const float *k_layernorm;             /* [128] F32 */

    /* MLP block-local 2-tap dynamic conv */
    const float *mlp_conv_base;           /* [2, 2, 2048] F32 */
    hxr_tensor_t mlp_conv_proj;           /* [512, 2048] */

    /* SwiGLU MLP */
    hxr_tensor_t w1;                      /* [6144, 2048] */
    hxr_tensor_t w2;                      /* [2048, 6144] */
    hxr_tensor_t w3;                      /* [6144, 2048] */
} dflash2_layer_w_t;

typedef struct {
    hxr_file_t hxr;
    hexrex_dsp_session_t *dsp;

    /* Context projection from 5 target tap layers */
    hxr_tensor_t fc;             /* [2048, 10240] */
    const float *hidden_norm;    /* [2048] F32 */
    const float *final_norm;     /* [2048] F32 */

    /* Rank-256 candidate selector */
    hxr_tensor_t sel_hidden_proj;/* [256, 2048] */
    hxr_tensor_t sel_pred_cb;    /* [128000, 256] */
    hxr_tensor_t sel_succ_cb;    /* [128000, 256] */

    dflash2_layer_w_t layers[DF2_NUM_LAYERS];

    /* Precomputed interleaved RoPE frequencies [64] + DMA-BUF tail offset */
    float inv_freq[DF2_HEAD_DIM / 2];
    uint64_t inv_freq_off;
    bool weights_ring_ready;
    bool all_layers_ring_ready;
} dflash2_model_t;

/* Best-first draft tree structure (row 0 = root anchor, rows 1..num_nodes = drafted nodes) */
typedef struct {
    uint32_t num_rows;                           /* num_nodes + 1 (<= 64) */
    int32_t tokens[DF2_MAX_TREE_NODES + 1];
    uint32_t pos_ids[DF2_MAX_TREE_NODES + 1];
    int32_t parent_idx[DF2_MAX_TREE_NODES + 1];
    uint32_t depth[DF2_MAX_TREE_NODES + 1];
} dflash2_tree_t;

#define DF2_DSP_ARENA_SLOT 1u

typedef struct {
    uint32_t max_seq;
    uint32_t ctx_len; /* Logical committed length including pending_ctx (matches target cur_pos) */

    /* Contiguous 128B-aligned DMA-BUF activation + KV arena bound to Arena Slot 1 */
    hexrex_dsp_session_t *acts_sess;
    /* Opt in to projecting accepted taps with the next block. Flush before exporting KV. */
    bool batch_context;
    uint32_t pending_ctx; /* Trailing rows of ctx_len still in buf_tap_pack. */
    bool adaptive_tree; /* Use the Fold8 cost model to stop expanding the tree. */
    bool code_prior; /* Request-local C token pair scores for adaptive greedy. */
    uint8_t code_blocks, code_tokens; /* First eight learned blocks, excluding prompt lookup. */
    uint32_t last_tree_nodes; /* Excludes the already verified anchor. */
    uint32_t opening_pos, opening_len;
    int32_t opening[DF2_BLOCK - 1u]; /* Request-local prompt lookup, excluding the anchor. */
    struct df2_vocab *vocab; /* Optional state-local draft projection. */
    uint8_t *acts_arena;
    size_t acts_bytes;
    int acts_fd;
    bool dsp_ring_active;
    bool needs_full_inval;
    uint64_t off_tap_pack;
    uint64_t off_ctx_y;
    uint64_t off_ctx_x;
    uint64_t off_ctx_k;
    uint64_t off_ctx_v;
    uint64_t off_h;
    uint64_t off_x;
    uint64_t off_xc;
    uint64_t off_kc;
    uint64_t off_q;
    uint64_t off_k;
    uint64_t off_v;
    uint64_t off_o;
    uint64_t off_ff1;
    uint64_t off_ff3;
    uint64_t off_hp;
    uint64_t off_topk;
    uint64_t off_lse;
    uint64_t off_gqa_ctx_desc[DF2_NUM_LAYERS];
    uint64_t off_gqa_blk_desc[DF2_NUM_LAYERS];
    uint64_t off_k_cache[DF2_NUM_LAYERS];
    uint64_t off_v_cache[DF2_NUM_LAYERS];

    /* Per-layer KV cache: [max_seq + DF2_BLOCK + 8, 4 * 128] FP16 (carved from acts_arena!) */
    uint16_t *k_cache[DF2_NUM_LAYERS];
    uint16_t *v_cache[DF2_NUM_LAYERS];

    /* Scratch buffers for context projection & block-16 forward (carved from acts_arena!) */
    float *buf_ctx_y;     /* [64, 2048] */
    float *buf_ctx_x;     /* [64, 2048] */
    float *buf_ctx_k;     /* [64, 512] */
    float *buf_ctx_v;     /* [64, 512] */
    float *buf_tap_pack;  /* [64, 5 * 2048] */

    float *buf_h;                /* [16, 2048] */
    float *buf_x;                /* [16, 2048] */
    float *buf_xc;               /* [16, 2048] */
    float *buf_kc;               /* [16, 512] */
    float *buf_q;                /* [16, 2048] */
    float *buf_k;                /* [16, 512] */
    float *buf_v;                /* [16, 512] */
    float *buf_o;                /* [16, 2048] */
    float *buf_ff1;              /* [16, 6144] */
    float *buf_ff3;              /* [16, 6144] */
    float *buf_dlogits;          /* [15, 128000] (CPU fallback only) */
    float *buf_hp;               /* [15, 256]    (block rows 1..15) */
    hexrex_topk_row_t *buf_topk; /* [15] Top-16 or 15 wide DSP rows for the C shortlist. */
    float *buf_lse;              /* [16]         (exact NPU log-sum-exp for cm[k], 64 B!) */
    float *buf_vlogits;          /* [64, 128000] (target verify tree logits for sampling) */
    int32_t *run_hist;           /* [max_seq + DF2_BLOCK + 8] reusable sampled-step history (0 malloc!) */
    uint32_t run_hist_cap;
} dflash2_state_t;

int dflash2_model_load(dflash2_model_t *dm, const char *hxr_path, hexrex_dsp_session_t *dsp);
void dflash2_model_free(dflash2_model_t *dm);

int dflash2_state_alloc(dflash2_state_t *ds, uint32_t max_seq);
int dflash2_state_alloc_for_model(dflash2_state_t *ds, const dflash2_model_t *dm, uint32_t max_seq);
/* Keep both models alive for the lifetime of the paired state. */
int dflash2_state_alloc_for_pair(dflash2_state_t *ds, const dflash2_model_t *dm, const lfm3_model_t *tm,
                                 uint32_t max_seq);
/* Optional tokenizer for Japanese greedy draft selection. Only used during allocation. */
int dflash2_state_alloc_for_chat(dflash2_state_t *ds, const dflash2_model_t *dm, const lfm3_model_t *tm,
                                 uint32_t max_seq, const hexrex_tokenizer_t *ja_tok);
bool dflash2_prepare_request(dflash2_state_t *ds, const int32_t *prompt, uint32_t n, bool greedy);
void dflash2_prepare_vocab(dflash2_state_t *ds, const int32_t *prompt, uint32_t n);
void dflash2_state_reset(dflash2_state_t *ds);
void dflash2_state_truncate(dflash2_state_t *ds, uint32_t new_ctx_len);
void dflash2_state_free(dflash2_state_t *ds);

/* Materialize any accepted rows left after the final draft block. */
int dflash2_flush_context(const dflash2_model_t *dm, dflash2_state_t *ds);
/* Append `n` committed target tap hidden vectors [n, 5*2048] into drafter KV cache at `ds->ctx_len` */
int dflash2_append_context(const dflash2_model_t *dm, dflash2_state_t *ds, const float *tap_hidden_n, uint32_t n);

/* Prefill prompt on target LFM3-1.7B while streaming tap hidden states into DFlash2 KV cache.
 * Writes last-token target logits into `out_last_logits[128000]`. */
int dflash2_prefill_and_prime(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm, dflash2_state_t *ds,
                              const int32_t *prompt_ids, uint32_t n_prompt, float *out_last_logits);

/* Build best-first draft tree of `num_nodes` drafted nodes (plus root anchor = num_nodes + 1 rows)
 * from precomputed transition lattice lpo[15][16][16] and candidate IDs cand[16][16].
 * Exposed publicly for unit testing. */
void dflash2_build_tree_from_lattice(int32_t anchor_tok, uint32_t anchor_pos, uint32_t num_nodes,
                                     const int32_t cand[DF2_BLOCK][DF2_SEL_TOPK],
                                     const float lpo[DF2_BLOCK - 1][DF2_SEL_TOPK][DF2_SEL_TOPK],
                                     dflash2_tree_t *out_tree);

/* Limit the tree to a single HMX tile and stop when another candidate
 * would lower predicted tokens per millisecond. */
#define DF2_FOLD8_MAX_NODES 31u
/* Optional first greedy tree for an adaptive single-turn request. */
bool dflash2_build_opening_tree(const dflash2_state_t *ds, int32_t anchor_tok, uint32_t max_nodes, dflash2_tree_t *out);
void dflash2_build_fold8_tree(int32_t anchor_tok, uint32_t anchor_pos, uint32_t max_nodes,
                              const int32_t cand[DF2_BLOCK][DF2_SEL_TOPK],
                              const float lpo[DF2_BLOCK - 1][DF2_SEL_TOPK][DF2_SEL_TOPK], dflash2_tree_t *out_tree);

/* Execute one full DFlash2 speculative cycle (zero-logits-DRAM greedy NPU path):
 *   1. Draft block-16 on DFlash2 + cross-slot NPU Top-16 lm_head + rank-256 selector tree
 *   2. Single-pass zero-logits-DRAM NPU tree verification on target LFM3-1.7B
 *   3. Exact greedy acceptance walk -> `out_tokens[0..*out_num_tokens-1]` (accepted + 1 bonus token)
 *   4. Commit accepted path to BOTH target Conv-7/KV caches AND drafter context KV cache!
 * Guaranteed mathematically identical to greedy target-only decoding! */
int dflash2_step_greedy(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm, dflash2_state_t *ds,
                        int32_t anchor_tok, uint32_t tree_nodes, int32_t *out_tokens, uint32_t *out_num_tokens);

/* Limit a best-first tree to rows that can contribute to the next budget outputs. */
void dflash2_limit_tree(dflash2_tree_t *tree, uint32_t budget);

/* As above, but emit and commit at most remaining tokens (must be positive). */
int dflash2_step_greedy_bounded(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm,
                                dflash2_state_t *ds, int32_t anchor_tok, uint32_t tree_nodes, uint32_t remaining,
                                int32_t *out_tokens, uint32_t *out_num_tokens);

/* Borrow the complete current prefix including the anchor for this step only. */
int dflash2_step_greedy_with_history(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm,
                                     dflash2_state_t *ds, const int32_t *history, uint32_t hist_len,
                                     uint32_t tree_nodes, uint32_t remaining, int32_t *out_tokens,
                                     uint32_t *out_num_tokens);

/* Extend a valid draft tree with matching history continuations in the draft top-16.
 * history ends at the verified root. max_nodes excludes that root. */
void dflash2_extend_history(dflash2_tree_t *tree, uint32_t max_nodes, const int32_t cand[DF2_BLOCK][DF2_SEL_TOPK],
                            const int32_t *history, uint32_t hist_len);

/* Refine an adaptive Japanese tree using verified history and draft scores.
 * cu holds sorted raw logits. Only transitions on original edges must be initialized. */
void dflash2_refine_ja_tree(dflash2_tree_t *tree, uint32_t max_nodes, const int32_t cand[DF2_BLOCK][DF2_SEL_TOPK],
                            const float cu[DF2_BLOCK][DF2_SEL_TOPK],
                            const float lpo[DF2_BLOCK - 1][DF2_SEL_TOPK][DF2_SEL_TOPK], const int32_t *history,
                            uint32_t hist_len);

/* Execute one full DFlash2 speculative cycle with temperature / top_k / top_p / min_p / repeat_penalty sampling:
 *   - Uses deterministic best-first tree + coupled exact target sampling at each tree node
 *   - Mathematically 100% unbiased (P(emit v) == p_target(v)) AND bit-for-bit identical to
 *     target-only autoregressive sampling under the same RNG seed!
 *   - `history[0..hist_len-1]` contains all tokens up to and including `anchor_tok` (for repeat_penalty). */
int dflash2_step_sampled(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm, dflash2_state_t *ds,
                         int32_t anchor_tok, uint32_t tree_nodes, hexrex_sampler_cfg_t *sampler, const int32_t *history,
                         uint32_t hist_len, int32_t *out_tokens, uint32_t *out_num_tokens);

/* Standalone stochastic Leviathan / SpecInfer multi-branch rejection verification step
 * (for arbitrary stochastic draft proposals q over children; exposed for PBT & Z3 parity tests). */
int32_t dflash2_specinfer_reject_step(const float *p_target, const float *q_draft, uint32_t vocab_size,
                                      const int32_t *draft_tokens, uint32_t n_draft, uint64_t *rng_state,
                                      int32_t *out_accepted_child);

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_DFLASH2_H */
