/*
 * hexrex_lfm3.h — Specialized Bare-Metal LiquidAI/LFM3-1.7B Inference Engine
 *
 * Designed from day one for:
 *   - 24-layer LFM3 tri-hybrid architecture:
 *       * 13 gated width-7 short_conv layers (0,1,3,5,7,9,11,13,15,17,19,21,23)
 *       *  6 full_attention GQA layers (2,6,10,14,18,22) w/ partial RoPE 0.5, theta=1e6
 *       *  5 sliding_attention GQA layers (4,8,12,16,20) w/ window=256, theta=1e4
 *       * Sandwich RMSNorm (operator_norm, post_operator_norm, ffn_norm, post_ffn_norm)
 *       * Per-head sigmoid output gate on all 11 attention layers
 *       * Tied embeddings / lm_head [128000, 2048]
 *   - Native DFlash2 speculative tree verification:
 *       * Captures post-layer residuals at target_layer_ids = [2, 6, 10, 18, 22]
 *       * Tree-aware ShortConv-7 and GQA attention (arbitrary parent_idx[M] tree!)
 *       * Exact commit/rollback of both Conv-7 state and KV caches after verification
 */
#ifndef HEXREX_LFM3_H
#define HEXREX_LFM3_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "hexrex_types.h"
#include "hexrex_hxr.h"
#include "hexrex_fastrpc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LFM3_NUM_LAYERS  24u
#define LFM3_NUM_TAPS    5u
#define LFM3_HIDDEN      2048u
#define LFM3_INTER       7680u
#define LFM3_HEADS       16u
#define LFM3_KV_HEADS    4u
#define LFM3_HEAD_DIM    128u
#define LFM3_CONV_WIDTH  7u
#define LFM3_CONV_STATE  6u
#define LFM3_SLIDING_WIN 256u
#define LFM3_CONTEXT     262144u
#define LFM3_RESIDENT    24576u
#define LFM3_VOCAB       128000u

/* Sums of squared projection inputs from a CPU prefill. */
typedef struct {
    float op_in[LFM3_HIDDEN], op_out[LFM3_HIDDEN];
    float ffn_in[LFM3_HIDDEN], ffn_down[LFM3_INTER];
} lfm3_calibration_t;

/* Exact DFlash2 tap layer indices */
static const uint32_t LFM3_TAP_LAYERS[LFM3_NUM_TAPS] = {2u, 6u, 10u, 18u, 22u};

typedef struct {
    uint8_t type; /* 0=conv, 1=full_attn, 2=sliding_attn */
    const float *operator_norm;
    const float *post_operator_norm;
    const float *ffn_norm;
    const float *post_ffn_norm;

    /* FFN SwiGLU */
    hxr_tensor_t w1;
    hxr_tensor_t w2;
    hxr_tensor_t w3;

    /* Conv layer weights (type == 0) */
    hxr_tensor_t conv_in_proj;   /* [6144, 2048] */
    hxr_tensor_t conv_out_proj;  /* [2048, 2048] */
    const float *conv_weight;    /* [2048, 7] F32 */

    /* Attention layer weights (type == 1 or 2) */
    hxr_tensor_t q_proj;         /* [2048, 2048] */
    hxr_tensor_t k_proj;         /* [512, 2048] */
    hxr_tensor_t v_proj;         /* [512, 2048] */
    hxr_tensor_t o_proj;         /* [2048, 2048] */
    hxr_tensor_t gate_proj;      /* [16, 2048] F32 */
    const float *q_norm;         /* [128] F32 */
    const float *k_norm;         /* [128] F32 */
} lfm3_layer_w_t;

typedef struct {
    hxr_file_t hxr;
    hexrex_dsp_session_t *dsp;       /* Optional Hexagon v81 CDSP session */
    hxr_tensor_t embed_tokens;
    const float *embedding_norm;
    lfm3_layer_w_t layers[LFM3_NUM_LAYERS];

    /* Precomputed RoPE inverse frequencies [64] */
    float inv_freq_full[LFM3_HEAD_DIM / 2];
    float inv_freq_sliding[LFM3_HEAD_DIM / 2];

    /* Pre-transposed [7, 2048] FP32 conv weights + RoPE inv_freq appended inside hxr.map_base tail
     * for zero-copy Hexagon v81 HVX execution */
    uint64_t conv_w_tap_off[LFM3_NUM_LAYERS];
    uint64_t inv_freq_full_off;
    uint64_t inv_freq_sliding_off;
    bool weights_ring_ready;
    bool all_layers_ring_ready;
} lfm3_model_t;

typedef struct {
    uint32_t max_seq;
    uint32_t resident_seq;
    int kv_file; /* Unlinked, per-request FP16 backing store while paging. */
    bool paged;
    uint32_t cur_pos; /* Number of committed tokens in cache */

    /* Contiguous 128B-aligned DMA-BUF / shared activation arena for zero-copy CDSP SPSC ring */
    hexrex_dsp_session_t *acts_sess;
    uint8_t *acts_arena;
    size_t acts_bytes;
    int acts_fd;
    bool dsp_ring_active;
    bool needs_full_inval;
    uint64_t off_tree_meta;
    uint64_t off_h;
    uint64_t off_norm;
    uint64_t off_op;
    uint64_t off_bcx;
    uint64_t off_q;
    uint64_t off_k;
    uint64_t off_v;
    uint64_t off_gate;
    uint64_t off_ffn1;
    uint64_t off_ffn3;
    uint64_t off_tap_hidden;
    uint64_t off_commit_desc;
    uint64_t off_topk;
    uint64_t off_topk64;
    uint64_t off_logits;
    uint64_t off_gqa_desc[LFM3_NUM_LAYERS];
    uint64_t off_conv_state[LFM3_NUM_LAYERS];
    uint64_t off_tree_bx[LFM3_NUM_LAYERS];
    uint64_t off_k_cache[LFM3_NUM_LAYERS];
    uint64_t off_v_cache[LFM3_NUM_LAYERS];
    uint64_t off_tree_k[LFM3_NUM_LAYERS];
    uint64_t off_tree_v[LFM3_NUM_LAYERS];

    hexrex_tree_meta_t *tree_meta;
    hexrex_commit_tree_desc_t *commit_desc;

    /* Per-layer KV cache (only allocated for the 11 attention layers):
     * Stored in FP16 for 2x bandwidth efficiency: [max_seq, 4, 128]
     * Carved out of acts_arena for zero-copy CDSP GQA_ATTN_HVX! */
    uint16_t *k_cache[LFM3_NUM_LAYERS];
    uint16_t *v_cache[LFM3_NUM_LAYERS];

    /* Per-layer Conv-7 state (only allocated for the 13 conv layers):
     * [6][2048] FP32 — index 5 is most recent committed token, 0 is oldest.
     * Carved out of acts_arena for zero-copy CDSP SHORTCONV7_HVX. */
    float *conv_state[LFM3_NUM_LAYERS];

    /* Scratch buffers for tree verification (up to max_batch = 64 rows, carved from acts_arena!) */
    uint32_t max_batch;
    float *tree_bx[LFM3_NUM_LAYERS];    /* [max_batch, 2048] saved B*x for O(1) path commit */
    uint16_t *tree_k[LFM3_NUM_LAYERS];  /* [max_batch, 512] saved K for O(1) path commit */
    uint16_t *tree_v[LFM3_NUM_LAYERS];  /* [max_batch, 512] saved V for O(1) path commit */

    /* Captured tap hidden states for DFlash2: [max_batch, 5 * 2048] (carved from acts_arena!) */
    float *tap_hidden;

    lfm3_calibration_t *calibration; /* optional caller-owned array, one entry per layer */
    /* Reusable forward scratch buffers (all carved from acts_arena for 100% NPU execution!) */
    float *buf_h;                    /* [max_batch, 2048] */
    float *buf_norm;                 /* [max_batch, 2048] */
    float *buf_op;                   /* [max_batch, 2048] */
    float *buf_bcx;                  /* [max_batch, 6144] */
    float *buf_q;                    /* [max_batch, 2048] */
    float *buf_k;                    /* [max_batch, 512] */
    float *buf_v;                    /* [max_batch, 512] */
    float *buf_gate;                 /* [max_batch, 16] */
    float *buf_ffn1;                 /* [max_batch, 7680] */
    float *buf_ffn3;                 /* [max_batch, 7680] */
    hexrex_topk_row_t *buf_topk;     /* [max_batch] zero-logits-DRAM NPU Top-16 output */
    hexrex_topk64_row_t *buf_topk64; /* [max_batch] zero-logits-DRAM NPU Top-64 sampling output */
    float *buf_logits;               /* [max_batch, 128000] NPU full-logits output */
} lfm3_state_t;

/* Sampling parameters (OpenAI-compatible: temperature, top_k, top_p, min_p, repeat/presence/frequency penalty, seed) */
typedef struct {
    float temperature; /* <= 0.0f => greedy argmax */
    float top_p; /* (0, 1], default 1.0f */
    uint32_t top_k; /* 0 => disabled */
    float min_p; /* [0, 1), default 0.0f */
    float repeat_penalty; /* <= 1.0f => disabled */
    float presence_penalty; /* OpenAI additive presence penalty (0.0f => disabled) */
    float frequency_penalty; /* OpenAI additive frequency penalty (0.0f => disabled) */
    uint64_t rng_state; /* SplitMix64 PRNG state */
} hexrex_sampler_cfg_t;

/* Lightweight multi-turn prefix snapshot (~624 KiB ShortConv-7 states + token IDs;
 * KV cache rows [0..cur_pos-1] stay in-place in acts_arena!). */
#define LFM3_NUM_CONV_LAYERS 13u

typedef struct {
    bool valid;
    uint32_t cur_pos;
    uint32_t max_tokens;
    int32_t *tokens; /* [cur_pos] exact prefix token IDs */
    float *conv_snap; /* [13 * 6 * 2048] FP32 (624 KiB) */
    float *last_logits; /* [LFM3_VOCAB] FP32 optional cached logits at cur_pos-1 */
    bool has_last_logits;
} lfm3_prefix_snap_t;

int lfm3_model_load(lfm3_model_t *m, const char *hxr_path, hexrex_dsp_session_t *dsp);
void lfm3_model_free(lfm3_model_t *m);

int lfm3_state_alloc(lfm3_state_t *st, const lfm3_model_t *m, uint32_t max_seq, uint32_t max_batch);
/* Switch a resident state to sequential attention, preserving its committed prefix.
 * Reset restores the resident layout and releases the temporary storage. */
int lfm3_state_page_kv(lfm3_state_t *st, uint32_t limit);
void lfm3_state_reset(lfm3_state_t *st);
void lfm3_state_free(lfm3_state_t *st);

/* Prefix cache snapshot save / restore (saves 13x ShortConv-7 rolling states + prefix tokens) */
int lfm3_prefix_snap_init(lfm3_prefix_snap_t *snap, uint32_t max_tokens, bool store_logits);
void lfm3_prefix_snap_free(lfm3_prefix_snap_t *snap);
int lfm3_state_save_snap(const lfm3_model_t *m, const lfm3_state_t *st, const int32_t *tokens, uint32_t n_tokens,
                         const float *last_logits, lfm3_prefix_snap_t *snap);
int lfm3_state_restore_snap(const lfm3_model_t *m, lfm3_state_t *st, const lfm3_prefix_snap_t *snap);

/* Forward pass for sequential prompt/decode tokens (automatically commits into cache).
 * If compute_all_logits is false, only computes logits for the LAST token (row M-1) into out_logits[128000].
 * If capture_taps is true, fills st->tap_hidden[0..M-1][5*2048] with post-layer residuals at [2,6,10,18,22]. */
int lfm3_forward_seq(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens, uint32_t M,
                     bool compute_all_logits, bool capture_taps, float *out_logits /* [128000] or [M * 128000] */
);

/* Zero-logits-DRAM NPU Top-K sequential forward pass (flushes only 128 B/row from NPU!). */
int lfm3_forward_seq_topk(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens, uint32_t M, bool capture_taps,
                          uint32_t k_top, hexrex_topk_row_t *out_topk);

/* DFlash2 Tree-Verification Forward Pass (does NOT mutate committed cache until commit!).
 *   - M nodes in tree (M <= max_batch, e.g. 34 for Fold8 Ultra)
 *   - tokens[m]: token ID at tree node m
 *   - pos_ids[m]: absolute sequence position (cur_pos + depth[m])
 *   - parent_idx[m]: index in [0..m-1] of tree parent, or -1 if attached to committed cache (root node 0)
 *   - Computes logits for all M nodes into out_logits[M * 128000]
 *   - Always captures tap_hidden[m][5*2048] for O(1) drafter KV commit! */
int lfm3_forward_tree(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens, const uint32_t *pos_ids,
                      const int32_t *parent_idx, uint32_t M, float *out_logits /* [M * 128000] */
);

/* Zero-logits-DRAM NPU Top-16 tree verification (flushes only M * 128 B instead of M * 512 KiB!). */
int lfm3_forward_tree_topk(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens, const uint32_t *pos_ids,
                           const int32_t *parent_idx, uint32_t M, uint32_t k_top, hexrex_topk_row_t *out_topk);

/* Zero-logits-DRAM NPU Top-64 tree verification for fast sampled decoding (flushes only M * 512 B = 17 KiB!). */
int lfm3_forward_tree_topk64(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens, const uint32_t *pos_ids,
                             const int32_t *parent_idx, uint32_t M, uint32_t k_top, hexrex_topk64_row_t *out_topk64);

/* Commit the accepted node path `accepted_nodes[0..num_accept-1]` from the last lfm3_forward_tree()
 * into the persistent Conv-7 state and KV caches, advancing st->cur_pos by num_accept! */
int lfm3_commit_tree_path(const lfm3_model_t *m, lfm3_state_t *st, const uint32_t *accepted_nodes, uint32_t num_accept);

/* Argmax & Sampling helpers */
int32_t lfm3_argmax(const float *logits, uint32_t vocab_size);
void hexrex_sampler_init(hexrex_sampler_cfg_t *cfg, float temperature, uint32_t top_k, float top_p, float min_p,
                         float repeat_penalty, uint64_t seed);
double hexrex_rng_uniform(uint64_t *rng_state);
void hexrex_logits_to_probs(const float *logits, uint32_t vocab_size, const hexrex_sampler_cfg_t *cfg,
                            const int32_t *history, uint32_t hist_len, float *out_probs);
int32_t hexrex_sample_logits(const float *logits, uint32_t vocab_size, hexrex_sampler_cfg_t *cfg,
                             const int32_t *history, uint32_t hist_len);
int32_t hexrex_sample_topk64_row(const hexrex_topk64_row_t *row, uint32_t k_cnt, hexrex_sampler_cfg_t *cfg);

/* Compute logits for a single normalized hidden vector using tied embed_tokens */
int lfm3_lm_head(const lfm3_model_t *m, const float *h_norm_mk, float *out_logits_mv, uint32_t M);

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_LFM3_H */
