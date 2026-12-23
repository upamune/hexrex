/*
 * hexrex_qwen4.h — Specialized Bare-Metal Qwen4-35B-A3B (+ 20B Engram) Inference Engine
 *
 * Designed specifically for Samsung Galaxy Z Fold8 Ultra (12 GB RAM, 6 GB RAM ceiling,
 * Hexagon v81 8 MiB VTCM + HMX + HVX, UFS 4.0):
 *   - 4-Stream Manifold Hyper-Connections (mHC) with Sinkhorn-Knopp doubly-stochastic mixing
 *   - Dedicated Gated DeltaNet (linear_attention) with causal Conv-4, exponential decay,
 *     gated RMSNorm, and HMX chunkwise C=32 DSP offload path
 *   - Grouped-Query Full Attention with partial RoPE and QK RMSNorm
 *   - 256-Expert Top-8 Sparse MoE + Gated Shared Expert:
 *       * VTCM-fused expert execution (w1/w3/w2 inside 8 MiB VTCM, 0 LPDDR intermediates)
 *       * Cold routed experts streamed on-demand via bounded-RAM UFS LRU cache (hexrex_ufs.h)
 *   - 20B Engram 3-gram conditional memory streamed directly from UFS (.hxen, 0 RAM pinned)
 */
#ifndef HEXREX_QWEN4_H
#define HEXREX_QWEN4_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "hexrex_types.h"
#include "hexrex_hxr.h"
#include "hexrex_ufs.h"
#include "hexrex_fastrpc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QWEN4_MAX_LAYERS     48u
#define QWEN4_MAX_HC_STREAMS 4u
#define QWEN4_MAX_TOP_K      8u
#define QWEN4_PREFILL_CHUNK  32u

typedef struct {
    uint8_t type; /* 0 = Gated DeltaNet (linear_attention), 1 = Full GQA Attention */

    /* Manifold Hyper-Connections (mHC) static mixing parameters:
     *   h_pre[S], h_post[S], h_res[S*S] (Sinkhorn-normalized at load/step) for op & moe */
    const float *mhc_op_pre;     /* [S] F32 */
    const float *mhc_op_post;    /* [S] F32 */
    const float *mhc_op_res;     /* [S*S] F32 */
    const float *mhc_moe_pre;    /* [S] F32 */
    const float *mhc_moe_post;   /* [S] F32 */
    const float *mhc_moe_res;    /* [S*S] F32 */

    const float *input_norm;     /* [H] F32 */
    const float *post_attn_norm; /* [H] F32 */

    /* ---- Type 0: Gated DeltaNet weights ---- */
    hxr_tensor_t gdn_in_qkv;     /* [key_dim*2 + val_dim, H] */
    hxr_tensor_t gdn_in_z;       /* [val_dim, H] (output gate) */
    hxr_tensor_t gdn_in_ba;      /* [val_heads*2, H] (beta & alpha decay projections) */
    const float *gdn_conv_w;     /* [key_dim*2 + val_dim, conv_k] F32 */
    const float *gdn_a_log;      /* [val_heads] F32 */
    const float *gdn_dt_bias;    /* [val_heads] F32 */
    const float *gdn_out_norm;   /* [head_dim] F32 */
    hxr_tensor_t gdn_out_proj;   /* [H, val_dim] */

    /* ---- Type 1: Full GQA Attention weights ---- */
    hxr_tensor_t attn_q_proj;    /* [num_heads * attn_head_dim, H] */
    hxr_tensor_t attn_k_proj;    /* [num_kv_heads * attn_head_dim, H] */
    hxr_tensor_t attn_v_proj;    /* [num_kv_heads * attn_head_dim, H] */
    hxr_tensor_t attn_o_proj;    /* [H, num_heads * attn_head_dim] */
    const float *attn_q_norm;    /* [attn_head_dim] F32 */
    const float *attn_k_norm;    /* [attn_head_dim] F32 */

    /* ---- MoE Router + Shared Expert + UFS-Streamed Routed Experts ---- */
    hxr_tensor_t router_w;       /* [num_experts, H] */
    bool has_shared_expert;
    hxr_tensor_t shared_w1;      /* [moe_inter, H] */
    hxr_tensor_t shared_w3;      /* [moe_inter, H] */
    hxr_tensor_t shared_w2;      /* [H, moe_inter] */
    const float *shared_gate_w;  /* [H] F32 (NULL => constant gate 1.0) */

    /* Contiguous slab descriptor for all `num_experts` routed experts on UFS/disk:
     * Slab e lives at `experts_desc->offset + e * expert_slab_bytes` containing:
     *   [w1 (moe_inter x H) | w3 (moe_inter x H) | w2 (H x moe_inter)]
     * in either HX4_V81, HX2_V81, or F32 format. */
    const hxr_tensor_desc_t *experts_desc;
    const uint8_t *experts_mmap; /* NULL when streaming from UFS! */

    /* Optional Engram injection gate weights at this layer */
    bool has_engram;
    hxr_tensor_t engram_k_proj;  /* [H, H] */
    hxr_tensor_t engram_v_proj;  /* [H, H] */
    const float *engram_k_norm;  /* [H] F32 */
    const float *engram_h_norm;  /* [H] F32 */
} qwen4_layer_w_t;

typedef struct {
    hxr_file_t hxr;
    hexrex_dsp_session_t *dsp;
    bool ufs_streaming;

    /* Dimensions read from .hxr header (supports full 35B-A3B and scaled parity fixtures) */
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t hc_count;
    uint32_t gdn_key_heads;
    uint32_t gdn_val_heads;
    uint32_t gdn_head_dim;
    uint32_t gdn_conv_k;
    uint32_t attn_heads;
    uint32_t attn_kv_heads;
    uint32_t attn_head_dim;
    uint32_t num_experts;
    uint32_t experts_per_tok;
    uint32_t moe_inter;
    float norm_eps;
    float rope_theta;
    float partial_rotary;

    /* Per-expert slab geometry */
    uint32_t expert_dtype;       /* HXR_DTYPE_HX4_V81, HXR_DTYPE_HX2_V81, or HXR_DTYPE_F32 */
    size_t expert_w1_bytes;
    size_t expert_w3_bytes;
    size_t expert_w2_bytes;
    size_t expert_slab_bytes;

    /* Resident dense weights DMA-BUF arena (packs non-expert dense tensors in UFS streaming mode) */
    hexrex_dsp_session_t *dense_sess;
    uint8_t *dense_arena;
    size_t dense_bytes;
    size_t dense_cursor;
    int dense_fd;

    /* Active contiguous weights arena for DSP SPSC ring (points to dense_arena or hxr.map_base) */
    uint8_t *weights_arena;
    size_t weights_bytes;
    int weights_fd;
    uint64_t inv_freq_off;
    bool weights_ring_ready;

    hxr_tensor_t embed_tokens;
    hxr_tensor_t lm_head;
    const float *final_norm;
    qwen4_layer_w_t layers[QWEN4_MAX_LAYERS];

    /* Bounded-RAM O(1) Zero-Copy UFS LRU cache for routed MoE experts */
    hexrex_ufs_cache_t expert_cache;
    bool has_expert_cache;

    /* Direct UFS 4-bit Engram 3-gram table (0 bytes pinned in RAM!) */
    hexrex_engram_ufs_t engram_ufs;
    bool has_engram_ufs;

    float *inv_freq; /* [attn_head_dim / 2] */
} qwen4_model_t;

#define QWEN4_UFS_ARENA_SLOT 2u

typedef struct {
    uint32_t max_seq;
    uint32_t cur_pos;
    int32_t prev_tok[2]; /* Rolling trigram history (t_{i-2}, t_{i-1}) for Engram 3-gram lookup */

    /* Contiguous 128B-aligned DMA-BUF activation + state + descriptor arena */
    hexrex_dsp_session_t *acts_sess;
    uint8_t *acts_arena;
    size_t acts_bytes;
    int acts_fd;
    bool dsp_ring_active;
    bool ufs_slot_bound;
    bool needs_full_inval;
    uint64_t off_streams;
    uint64_t off_streams_tmp;
    uint64_t off_u;
    uint64_t off_norm;
    uint64_t off_y;
    uint64_t off_qkv;
    uint64_t off_z;
    uint64_t off_ba;
    uint64_t off_gdn_out;
    uint64_t off_attn_out;
    uint64_t off_router;
    uint64_t off_moe_acc;
    uint64_t off_moe_h1;
    uint64_t off_moe_h3;
    uint64_t off_moe_out;
    uint64_t off_engram_raw;
    uint64_t off_engram_k;
    uint64_t off_engram_v;
    uint64_t off_gdn_c32_q;
    uint64_t off_gdn_c32_k;
    uint64_t off_gdn_c32_v;
    uint64_t off_gdn_c32_gb;
    uint64_t off_gdn_c32_so;
    uint64_t off_topk;
    uint64_t off_logits;
    uint64_t off_expert_slabs;
    uint64_t expert_slab_stride;
    uint64_t off_moe_batch_descs;
    uint64_t off_mhc_op_pre[QWEN4_MAX_LAYERS];
    uint64_t off_mhc_op_scat[QWEN4_MAX_LAYERS];
    uint64_t off_mhc_moe_pre[QWEN4_MAX_LAYERS];
    uint64_t off_mhc_moe_scat[QWEN4_MAX_LAYERS];
    uint64_t off_gdn_desc[QWEN4_MAX_LAYERS];
    uint64_t off_gqa_desc[QWEN4_MAX_LAYERS];
    uint64_t off_gdn_S[QWEN4_MAX_LAYERS];
    uint64_t off_gdn_conv[QWEN4_MAX_LAYERS];
    uint64_t off_k_cache[QWEN4_MAX_LAYERS];
    uint64_t off_v_cache[QWEN4_MAX_LAYERS];

    /* Recurrent state for Gated DeltaNet layers (carved from acts_arena!) */
    float *gdn_S[QWEN4_MAX_LAYERS];
    float *gdn_conv[QWEN4_MAX_LAYERS];

    /* KV cache for Full Attention layers: [max_seq, attn_kv_heads * attn_head_dim] FP32 (carved from acts_arena!) */
    float *k_cache[QWEN4_MAX_LAYERS];
    float *v_cache[QWEN4_MAX_LAYERS];

    /* Reusable scratch buffers (sized for QWEN4_PREFILL_CHUNK = 32 rows; ALL carved from acts_arena!) */
    float *buf_streams; /* [32, hc_count, H] */
    float *buf_streams_tmp; /* [32, hc_count, H] */
    float *buf_u; /* [32, H] */
    float *buf_norm; /* [32, H] */
    float *buf_y; /* [32, H] */
    float *buf_qkv; /* [32, max(gdn_qkv, attn_q+2*kv)] */
    float *buf_z; /* [32, val_dim] */
    float *buf_ba; /* [32, val_heads * 2] */
    float *buf_gdn_out; /* [32, val_dim] */
    float *buf_attn_out; /* [32, attn_q] */
    float *buf_router; /* [32, num_experts] */
    float *buf_moe_acc; /* [32, H] */
    float *buf_moe_h1; /* [32, moe_inter] */
    float *buf_moe_h3; /* [32, moe_inter] */
    float *buf_moe_out; /* [32, H] */
    float *buf_engram_raw; /* [32, H] */
    float *buf_engram_k; /* [32, H] */
    float *buf_engram_v; /* [32, H] */
    uint16_t *buf_gdn_c32_q; /* [32, 128] FP16 */
    uint16_t *buf_gdn_c32_k; /* [32, 128] FP16 */
    uint16_t *buf_gdn_c32_v; /* [32, 128] FP16 */
    float *buf_gdn_c32_gb; /* [64] decay_g[32] + beta[32] */
    float *buf_gdn_c32_so; /* [128*128 + 32*128] state + out */
    hexrex_topk_row_t *buf_topk; /* [1] zero-logits-DRAM NPU Top-K output */
    float *buf_logits; /* [vocab_size] NPU full-logits output */
    uint8_t *buf_expert_slab; /* Fallback CPU staging slab */
    hexrex_moe_batch_desc_t *buf_moe_batch_descs; /* [QWEN4_PREFILL_CHUNK * QWEN4_MAX_TOP_K] */

    /* Live MoE / UFS / WY-HMX Chunk-32 / Batched MoE telemetry */
    uint64_t experts_executed;
    uint64_t engram_lookups;
    uint64_t gdn_hmx_chunks;
    uint64_t moe_grouped_fetches;
    uint64_t moe_hmx_batches;
} qwen4_state_t;

/* Exact Multi-Turn Prefix Cache Snapshot for Qwen4-35B-A3B (GDN S + Conv + Engram history + logits) */
typedef struct {
    bool valid;
    uint32_t max_tokens;
    uint32_t cur_pos;
    int32_t prev_tok[2];
    int32_t *tokens;
    uint32_t num_gdn_layers;
    size_t gdn_s_bytes;
    size_t gdn_conv_bytes;
    float *gdn_s_blob;
    float *gdn_conv_blob;
    bool has_last_logits;
    uint32_t vocab_size;
    float *last_logits;
} qwen4_prefix_snap_t;

int qwen4_model_load(qwen4_model_t *m, const char *hxr_path, const char *engram_hxen_path, /* Optional (NULL if none) */
                     size_t expert_ram_budget, /* Strict RAM cap for UFS expert LRU cache */
                     bool ufs_streaming, /* true: never mmap experts, stream via pread+fadvise */
                     hexrex_dsp_session_t *dsp);
void qwen4_model_free(qwen4_model_t *m);

int qwen4_state_alloc(qwen4_state_t *st, const qwen4_model_t *m, uint32_t max_seq);
void qwen4_state_reset(qwen4_state_t *st, const qwen4_model_t *m);
void qwen4_state_free(qwen4_state_t *st);

int qwen4_prefix_snap_init(qwen4_prefix_snap_t *snap, const qwen4_model_t *m, uint32_t max_tokens, bool save_logits);
void qwen4_prefix_snap_free(qwen4_prefix_snap_t *snap);
int qwen4_state_save_snap(const qwen4_model_t *m, const qwen4_state_t *st, const int32_t *tokens, uint32_t n_tokens,
                          const float *last_logits, qwen4_prefix_snap_t *snap);
int qwen4_state_restore_snap(const qwen4_model_t *m, qwen4_state_t *st, const qwen4_prefix_snap_t *snap);

/* Forward a sequence of `M` tokens (Batched Prefill C=32 + WY-HMX GDN Chunk-32 + Batched HMX MoE + Zero-Copy UFS,
 * or M=1 Decode), updating Gated DeltaNet states, Full Attention KV caches, and Engram trigram history.
 * Writes last-token logits into `out_logits[vocab_size]` if non-NULL. */
int qwen4_forward_seq(qwen4_model_t *m, qwen4_state_t *st, const int32_t *tokens, uint32_t M, float *out_logits);

/* Zero-logits-DRAM NPU Top-K forward pass for greedy Qwen4 decode/prefill. */
int qwen4_forward_seq_topk(qwen4_model_t *m, qwen4_state_t *st, const int32_t *tokens, uint32_t M, uint32_t k_top,
                           hexrex_topk_row_t *out_topk);

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_QWEN4_H */
