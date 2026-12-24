/*
 * hexrex_dsp_abi.h — Shared Host ARM64 <-> Hexagon v81 DSP opcodes,
 * flags, and 8 MiB VTCM memory partition map.
 */
#ifndef HEXREX_DSP_ABI_H
#define HEXREX_DSP_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HEXREX_OP_NOP = 0,
    HEXREX_OP_MATMUL_FP16_HMX = 1,  /* Phase 0: FP16 [M,K] x [K,N] on HMX 32x32 croutons */
    HEXREX_OP_MATMUL_HX4_HMX = 2,   /* Phase 1/2: FP16/FP32 [M,K] x HX4_V81 [N,K]^T via VTCM unpack+HMX */
    HEXREX_OP_GEMV_HX4_HVX = 3,     /* Phase 1: M=1..2 decode GEMV on 6x HVX-128B (zero spills) */
    HEXREX_OP_RMSNORM_HVX = 4,      /* RMSNorm + optional fused residual add on HVX-128B */
    HEXREX_OP_SHORTCONV7_HVX = 5,   /* LFM3 width-7 gated short conv (sequential & DFlash2 tree mode) */
    HEXREX_OP_MOE_VTCM_FUSED = 6,   /* Phase 3: Qwen4 top-8 MoE fused completely in 8MB VTCM */
    HEXREX_OP_GDN_HMX_CHUNK = 7,    /* Phase 3: Qwen4 Gated DeltaNet chunk-32 HMX+HVX kernel */
    HEXREX_OP_SWIGLU_HVX = 8,       /* Elementwise HVX SwiGLU: c[i] = silu(a[i]) * b[i] (acts_base) */
    HEXREX_OP_RESIDUAL_ADD_HVX = 9, /* Elementwise HVX add: c[i] += a[i] (or fparam0 * a[i] w/ SCALE_ADD) */
    HEXREX_OP_LINEAR_F16_HVX = 10,  /* Multi-HVX FP32[M,K] x FP16[N,K]^T -> FP32[M,N] */
    HEXREX_OP_GQA_ATTN_HVX = 11,    /* Multi-HVX QK-RMSNorm + RoPE + KV write + Causal/Sliding/Bidir/Tree GQA */
    HEXREX_OP_LINEAR_F32_HVX = 12,  /* Multi-HVX FP32[M,K] x FP32[N,K]^T -> FP32[M,N] (LFM3 gate / Qwen4 F32) */
    HEXREX_OP_DCONV2_HVX = 13,      /* DFlash2 block-local 2-tap dynamic conv (input & output+residual) */
    HEXREX_OP_GDN_STEP_HVX = 14,    /* Phase 3: Qwen4 Multi-HVX Gated DeltaNet step (Conv-K+L2+Recurrence+Gate) */
    HEXREX_OP_COPY_HVX = 15,        /* DSP-side strided/contiguous buffer copy within acts_arena (e.g. taps) */
    HEXREX_OP_COMMIT_TREE_HVX = 16, /* O(1) DSP-side DFlash2 accepted tree path commit (Conv-7 & KV caches) */
    HEXREX_OP_BIND_ARENA = 17,      /* Dynamically bind DMA-BUF arena slot (0..3) on live ring worker */
    HEXREX_OP_UNBIND_ARENA = 18,    /* Dynamically unbind DMA-BUF arena slot (0..3) on live ring worker */
    HEXREX_OP_LM_HEAD_TOPK_HVX =
        19,/* NPU-resident lm_head (HMX/6xHVX) + fused argmax/Top-K (K<=16/64) or full logits */
    HEXREX_OP_MATMUL_HX2_HMX = 20,  /* Phase 3: 3.00-bpw HX2_V81 2-bit tile unpack + HMX/6xHVX matmul/GEMV */
    HEXREX_OP_MHC_HVX = 21,         /* Phase 3: Qwen4 mHC aggregate (aux0=0) / scatter (aux0=1) on HVX-128B */
    HEXREX_OP_ENGRAM_GATE_HVX = 22, /* Phase 3: Qwen4 Engram sigmoid(dot(a,b)*fparam0) * d residual add on HVX */
    HEXREX_OP_MOE_BATCH_HMX = 23,   /* Phase 3: Batched M=cnt grouped MoE expert on HMX 32x32 + VTCM SwiGLU */
    HEXREX_OP_MATMUL_W8A8_HMX = 24, /* Phase 1-3: HMX W8A8 (32x64 INT8, 2x K-density) dynamic-act HX4 matmul */
    /* FP32 [m,2048] -> HX4 gate/up [n,2048] -> SwiGLU -> HX4 down [2048,n].
     * a/c are input/output offsets, b/d/e are gate/up/down weight offsets. */
    HEXREX_OP_FFN_HX4 = 25,
    /* FP32 [m,k] dynamic A8, signed W4 [n,k]. Fused offsets match FFN_HX4. */
    HEXREX_OP_MATMUL_W4A8 = 26,
    HEXREX_OP_FFN_W4A8 = 27,
    HEXREX_OP_SHUTDOWN = 255
} hexrex_dsp_op_t;

#define HEXREX_MAX_ARENAS       4u
#define HEXREX_FEATURE_FFN_HX4  (1u << 0)
#define HEXREX_FEATURE_FFN_W4A8 (1u << 1)

/* Command flags */
#define HEXREX_FLAG_FUSE_SWIGLU       (1u << 0)
#define HEXREX_FLAG_FUSE_RESIDUAL     (1u << 1)
#define HEXREX_FLAG_USE_W8A8_HMX      (1u << 2)
#define HEXREX_FLAG_PERSIST_VTCM      (1u << 3)
#define HEXREX_FLAG_TREE_VERIFY       (1u << 4)
#define HEXREX_FLAG_ACT_F32           (1u << 5)  /* Activation a_va is FP32 (direct HVX/HMX pack, 0 DRAM FP16 copy) */
#define HEXREX_FLAG_SKIP_CACHE_INVAL  (1u << 6)  /* Input already hot in DSP L2/VTCM from previous ring op */
#define HEXREX_FLAG_SKIP_CACHE_FLUSH  (1u << 7)  /* Output stays hot in DSP L2/VTCM for next ring op */
#define HEXREX_FLAG_ACTS_ARENA_SHIFT  8u         /* Bits 8..9: activation arena slot (0..3) */
#define HEXREX_FLAG_WGT_ARENA_SHIFT   10u        /* Bits 10..11: weight arena slot (0..3) */
#define HEXREX_FLAG_ARENA_MASK        3u
#define HEXREX_CMD_ACTS_SLOT(flags)   (((flags) >> HEXREX_FLAG_ACTS_ARENA_SHIFT) & HEXREX_FLAG_ARENA_MASK)
#define HEXREX_CMD_WGT_SLOT(flags)    (((flags) >> HEXREX_FLAG_WGT_ARENA_SHIFT) & HEXREX_FLAG_ARENA_MASK)
#define HEXREX_FLAG_ARENA_SLOTS(a, w) ((((uint32_t)(a) & 3u) << 8u) | (((uint32_t)(w) & 3u) << 10u))
#define HEXREX_FLAG_WEIGHTS_IN_ACTS   (1u << 12) /* Weight offsets live in acts_arena (UFS-staged MoE experts!) */
#define HEXREX_FLAG_KV_F32            (1u << 13) /* KV cache uses FP32 elements instead of FP16 (Qwen4) */
#define HEXREX_FLAG_ROPE_INTERLEAVED  (1u << 14) /* Interleaved RoPE pairs (2i,2i+1) vs NeoX half-split */
#define HEXREX_FLAG_ATTN_BIDIR        (1u << 15) /* Bidirectional attention over [0 .. cur_pos + M - 1] (DFlash2) */
#define HEXREX_FLAG_ATTN_KV_ONLY      (1u << 16) /* K-norm + RoPE + KV write only (DFlash2 context append) */
#define HEXREX_FLAG_ATTN_HAS_GATE     (1u << 17) /* Apply per-head sigmoid output gate (LFM3 attention) */
#define HEXREX_FLAG_ZERO_ACCUM        (1u << 18) /* Zero c_va before accumulating (first routed MoE expert) */
#define HEXREX_FLAG_WGT_F32           (1u << 19) /* Weight matrix is FP32 (MoE / LM_HEAD) */
#define HEXREX_FLAG_SCALE_ADD         (1u << 20) /* RESIDUAL_ADD_HVX: c[i] += fparam0 * a[i] */
#define HEXREX_FLAG_LM_TOPK_ONLY      (1u << 21) /* LM_HEAD_TOPK_HVX: write ONLY top-k rows (0 logits DRAM!) */
#define HEXREX_FLAG_WGT_HX4           (1u << 22) /* LM_HEAD_TOPK_HVX: weight matrix is HX4_V81 */
#define HEXREX_FLAG_WGT_HX2           (1u << 23) /* Weight matrix is HX2_V81 2-bit 3.00-bpw (LM_HEAD / MoE) */
#define HEXREX_FLAG_LM_DUAL_OUT       (1u << 24) /* LM_HEAD_TOPK_HVX: write logits->c_va AND topk->d_va */
#define HEXREX_FLAG_LM_OUT_LSE        (1u << 25) /* LM_HEAD_TOPK_HVX (TOPK_ONLY): write exact logsumexp[M] to d_va */
#define HEXREX_FLAG_LM_TOPK64         (1u << 26) /* LM_HEAD_TOPK_HVX (TOPK_ONLY): output hexrex_topk64_row_t[M] (K<=64) */
#define HEXREX_FLAG_RESET_CONV7       (1u << 27) /* SHORTCONV7_HVX: clear the six history rows before a new sequence */

#define HEXREX_LM_TOPK_MAX            16u
#define HEXREX_LM_TOPK64_MAX          64u

/* 128-byte per-row Top-K result written by HEXREX_OP_LM_HEAD_TOPK_HVX (4.2 KB for M=33 vs 16.9 MB logits!) */
typedef struct __attribute__((aligned(64))) {
    int32_t ids[HEXREX_LM_TOPK_MAX]; /* Sorted descending by logit (lower id breaks ties) */
    float vals[HEXREX_LM_TOPK_MAX]; /* Exact corresponding logit values */
} hexrex_topk_row_t;

_Static_assert(sizeof(hexrex_topk_row_t) == 128, "hexrex_topk_row_t must be 128 bytes");

/* 512-byte per-row Top-64 result for zero-DRAM NPU sampled tree verification (17 KB vs 17.4 MB logits!) */
typedef struct __attribute__((aligned(64))) {
    int32_t ids[HEXREX_LM_TOPK64_MAX];
    float vals[HEXREX_LM_TOPK64_MAX];
} hexrex_topk64_row_t;

_Static_assert(sizeof(hexrex_topk64_row_t) == 512, "hexrex_topk64_row_t must be 512 bytes");

/* Descriptor for HEXREX_OP_MOE_BATCH_HMX (batched grouped prefill expert on HMX 32x32 + VTCM SwiGLU) */
typedef struct __attribute__((aligned(64))) {
    uint64_t x_all_off; /* acts: [C, H] FP32 normalized inputs */
    uint64_t y_all_off; /* acts: [C, H] FP32 accumulated outputs */
    uint64_t w_gate_off; /* w_eff: expert W_gate (HX4 / HX2 / F32) */
    uint64_t w_up_off; /* w_eff: expert W_up */
    uint64_t w_down_off; /* w_eff: expert W_down */
    uint32_t count; /* Number of tokens routed to this expert (1..32) */
    uint32_t h_dim;
    uint32_t i_dim;
    uint32_t pad0;
    uint32_t tok_idx[32]; /* Token row indices in [0..C-1] */
    float weights[32]; /* Router weights per token */
    uint32_t zero_mask; /* Bit r set => zero y_all[tok_idx[r]] before accumulating */
    uint32_t pad1[3];
} hexrex_moe_batch_desc_t;

/* Shared tree metadata placed inside acts_arena for DFlash2 tree verification (max 64 rows) */
typedef struct __attribute__((aligned(64))) {
    uint32_t pos_ids[64];
    int32_t parent_idx[64];
} hexrex_tree_meta_t;

/* 128-byte descriptor for HEXREX_OP_GQA_ATTN_HVX (written once in acts_arena per attention layer) */
typedef struct __attribute__((aligned(64))) {
    uint64_t q_off; /* acts: [M, num_heads * head_dim] FP32 (in-place Q-norm + RoPE) */
    uint64_t k_off; /* acts: [M, num_kv_heads * head_dim] FP32 (in-place K-norm + RoPE) */
    uint64_t v_off; /* acts: [M, num_kv_heads * head_dim] FP32 */
    uint64_t gate_off; /* acts: [M, num_heads] FP32 (used when HEXREX_FLAG_ATTN_HAS_GATE) */
    uint64_t out_off; /* acts: [M, num_heads * head_dim] FP32 */
    uint64_t k_cache_off; /* acts: [max_seq, kv_dim] FP16 or FP32 */
    uint64_t v_cache_off; /* acts: [max_seq, kv_dim] FP16 or FP32 */
    uint64_t tree_k_off; /* acts: [max_batch, kv_dim] FP16 (used when HEXREX_FLAG_TREE_VERIFY) */
    uint64_t tree_v_off; /* acts: [max_batch, kv_dim] FP16 (used when HEXREX_FLAG_TREE_VERIFY) */
    uint64_t tree_meta_off; /* acts: hexrex_tree_meta_t */
    uint64_t q_norm_w_off; /* weights: [head_dim] FP32 */
    uint64_t k_norm_w_off; /* weights: [head_dim] FP32 */
    uint64_t inv_freq_w_off; /* weights: [head_dim / 2] FP32 (0.0f skips partial rotary pair) */
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t sliding_win; /* 0 = full causal/bidir; e.g., 256 for LFM3 sliding attention */
    float norm_eps;
    float attn_scale;
} hexrex_gqa_desc_t;

_Static_assert(sizeof(hexrex_gqa_desc_t) == 128, "hexrex_gqa_desc_t must be 128 bytes");

/* 128-byte descriptor for HEXREX_OP_GDN_STEP_HVX (Qwen4 Gated DeltaNet layer) */
typedef struct __attribute__((aligned(64))) {
    uint64_t qkv_off; /* acts: [M, 2*key_dim + val_dim] FP32 (conv+SiLU in-place) */
    uint64_t z_off; /* acts: [M, val_dim] FP32 */
    uint64_t ba_off; /* acts: [M, 2*val_heads] FP32 */
    uint64_t out_off; /* acts: [M, val_dim] FP32 */
    uint64_t state_s_off; /* acts: [val_heads, D, D] FP32 */
    uint64_t conv_st_off; /* acts: [conv_k - 1, qkv_dim] FP32 */
    uint64_t conv_w_off; /* weights: [qkv_dim, conv_k] FP32 */
    uint64_t a_log_w_off; /* weights: [val_heads] FP32 */
    uint64_t dt_bias_w_off; /* weights: [val_heads] FP32 */
    uint64_t norm_w_off; /* weights: [D] FP32 */
    uint32_t key_heads;
    uint32_t val_heads;
    uint32_t head_dim;
    uint32_t conv_k;
    float norm_eps;
    float q_scale; /* 1.0f / sqrtf((float)head_dim) */
    uint32_t pad[6];
} hexrex_gdn_desc_t;

_Static_assert(sizeof(hexrex_gdn_desc_t) == 128, "hexrex_gdn_desc_t must be 128 bytes");

/* Descriptor for HEXREX_OP_COMMIT_TREE_HVX (LFM3 O(1) Conv-7 + KV path commit on DSP) */
typedef struct __attribute__((aligned(64))) {
    uint32_t num_conv_layers;
    uint32_t num_attn_layers;
    uint32_t conv_dim; /* 2048 */
    uint32_t kv_row_bytes; /* 512 * sizeof(uint16_t) = 1024 */
    uint32_t accepted_nodes[64];
    uint64_t conv_state_off[24];
    uint64_t tree_bx_off[24];
    uint64_t k_cache_off[24];
    uint64_t v_cache_off[24];
    uint64_t tree_k_off[24];
    uint64_t tree_v_off[24];
} hexrex_commit_tree_desc_t;

/* ============================================================================
 * 8 MiB VTCM Static Arena Layout for Hexagon v81 (8,388,608 bytes)
 * All regions are 2048-byte aligned (HMX crouton requirement).
 *
 *   [0x000000 .. 0x001000)   4 KB : HMX Bias/Scale register sets (4x 256B aligned) + scratch
 *   [0x001000 .. 0x201000)   2 MB : Ping-pong Weight Staging A (1MB) + B (1MB)
 *                                   (holds up to 512 HMX FP16/INT8 croutons = 1M weights)
 *   [0x201000 .. 0x401000)   2 MB : Activation Crouton Buffer (up to 1024 croutons:
 *                                   e.g. M=32..128 tokens x K=2048..8192 FP16)
 *   [0x401000 .. 0x581000) 1.5 MB : Output / SwiGLU Fused Scratchpad (zero LPDDR spill!)
 *   [0x581000 .. 0x781000)   2 MB : MoE Fused Expert Workspace (top-8 x intermediate=512:
 *                                   gate+up+down HX4 tiles + partial accumulators in VTCM!)
 *   [0x781000 .. 0x800000) 508 KB : Recurrent State Cache (LFM3 Conv-7 / Qwen4 GDN S[128x128])
 * ============================================================================ */
#define VTCM_OFF_BIAS      0x000000u
#define VTCM_SIZE_BIAS     0x001000u
#define VTCM_OFF_WGT_A     0x001000u
#define VTCM_SIZE_WGT_SLOT 0x100000u /* 1 MiB per ping-pong slot */
#define VTCM_OFF_WGT_B     0x101000u
#define VTCM_OFF_ACT       0x201000u
#define VTCM_SIZE_ACT      0x200000u /* 2 MiB */
#define VTCM_OFF_OUT       0x401000u
#define VTCM_SIZE_OUT      0x180000u /* 1.5 MiB */
#define VTCM_OFF_MOE       0x581000u
#define VTCM_SIZE_MOE      0x200000u /* 2 MiB */
#define VTCM_OFF_STATE     0x781000u
#define VTCM_SIZE_STATE    0x07F000u /* 508 KiB */

/* Hardware capability report returned by Phase 0 probe */
typedef struct {
    uint32_t dsp_arch; /* e.g. 0x81 */
    uint32_t max_hw_threads; /* Reported by qurt_sysenv_get_max_hw_threads */
    uint32_t hvx_units; /* 6 on Hexagon v79/v81 */
    uint32_t vtcm_total_bytes; /* 8388608 on Fold8 Ultra */
    uint32_t vtcm_avail_bytes;
    uint32_t hmx_available; /* 1 if qurt_hmx_lock succeeded */
    uint32_t unsigned_pd; /* 1 if running in Unsigned PD */
    uint32_t turbo_voted; /* 1 if HAP_power_set TURBO succeeded */
} hexrex_hw_info_t;

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_DSP_ABI_H */
