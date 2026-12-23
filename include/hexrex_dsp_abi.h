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
    HEXREX_OP_MATMUL_HX4_HMX = 2,  /* Phase 1/2: FP16 [M,K] x HX4_V81 [N,K]^T via VTCM unpack+HMX */
    HEXREX_OP_GEMV_HX4_HVX = 3,  /* Phase 1: M=1..4 decode GEMV on HVX-128B (zero spills) */
    HEXREX_OP_RMSNORM_HVX = 4,  /* RMSNorm + optional residual add in VTCM */
    HEXREX_OP_SHORTCONV7_HVX = 5,  /* LFM3 width-7 gated short convolution on HVX-128B */
    HEXREX_OP_MOE_VTCM_FUSED = 6,   /* Phase 3: Qwen4 top-8 MoE fused completely in 8MB VTCM */
    HEXREX_OP_GDN_HMX_CHUNK = 7,    /* Phase 3: Qwen4 Gated DeltaNet chunkwise HMX kernel */
    HEXREX_OP_SWIGLU_HVX = 8,       /* Elementwise HVX SwiGLU: c[i] = silu(a[i]) * b[i] (acts_base) */
    HEXREX_OP_RESIDUAL_ADD_HVX = 9, /* Elementwise HVX residual add: c[i] += a[i] (acts_base) */
    HEXREX_OP_LINEAR_F16_HVX = 10,  /* Multi-HVX FP32[M,K] x FP16[N,K]^T -> FP32[M,N] (LFM3 out_proj/k/v) */
    HEXREX_OP_SHUTDOWN = 255
} hexrex_dsp_op_t;

/* Command flags */
#define HEXREX_FLAG_FUSE_SWIGLU      (1u << 0)
#define HEXREX_FLAG_FUSE_RESIDUAL    (1u << 1)
#define HEXREX_FLAG_USE_W8A8_HMX     (1u << 2)
#define HEXREX_FLAG_PERSIST_VTCM     (1u << 3)
#define HEXREX_FLAG_TREE_VERIFY      (1u << 4)
#define HEXREX_FLAG_ACT_F32          (1u << 5) /* Activation a_va is FP32 (direct HVX/HMX pack, 0 DRAM FP16 copy) */
#define HEXREX_FLAG_SKIP_CACHE_INVAL (1u << 6) /* Input already hot in DSP L2/VTCM from previous ring op */
#define HEXREX_FLAG_SKIP_CACHE_FLUSH (1u << 7) /* Output stays hot in DSP L2/VTCM for next ring op */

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
#define VTCM_SIZE_WGT_SLOT 0x100000u  /* 1 MiB per ping-pong slot */
#define VTCM_OFF_WGT_B     0x101000u
#define VTCM_OFF_ACT       0x201000u
#define VTCM_SIZE_ACT      0x200000u  /* 2 MiB */
#define VTCM_OFF_OUT       0x401000u
#define VTCM_SIZE_OUT      0x180000u  /* 1.5 MiB */
#define VTCM_OFF_MOE       0x581000u
#define VTCM_SIZE_MOE      0x200000u  /* 2 MiB */
#define VTCM_OFF_STATE     0x781000u
#define VTCM_SIZE_STATE    0x07F000u  /* 508 KiB */

/* Hardware capability report returned by Phase 0 probe */
typedef struct {
    uint32_t dsp_arch;          /* e.g. 0x81 */
    uint32_t max_hw_threads;    /* Reported by qurt_sysenv_get_max_hw_threads */
    uint32_t hvx_units;         /* 6 on Hexagon v79/v81 */
    uint32_t vtcm_total_bytes;  /* 8388608 on Fold8 Ultra */
    uint32_t vtcm_avail_bytes;
    uint32_t hmx_available;     /* 1 if qurt_hmx_lock succeeded */
    uint32_t unsigned_pd;       /* 1 if running in Unsigned PD */
    uint32_t turbo_voted;       /* 1 if HAP_power_set TURBO succeeded */
} hexrex_hw_info_t;

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_DSP_ABI_H */
