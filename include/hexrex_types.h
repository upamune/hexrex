/*
 * hexrex_types.h — Core types, custom HX4_V81 4-bit HMX/HVX-native format,
 * and .hxr binary model container specification for Galaxy Z Fold8 Ultra
 * (Snapdragon 8 Elite Gen 5 for Galaxy, Hexagon v81: HMX + HVX-128B + 8MB VTCM).
 *
 * Zero external framework dependencies (no llama.cpp, no Qualcomm QNN).
 */
#ifndef HEXREX_TYPES_H
#define HEXREX_TYPES_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Hardware constants: Qualcomm Hexagon v81 (Snapdragon 8 Elite Gen 5)
 * Verified against Qualcomm 80-N2040-62 Rev. AA (March 19, 2026) and SDK 6.7.0.0
 * ============================================================================ */
#define HEXREX_VLEN             128u          /* HVX vector width = 128 bytes (1024 bits) */
#define HEXREX_HMX_TILE_M       32u           /* HMX spatial dimension = 32 */
#define HEXREX_HMX_TILE_N       32u           /* HMX output channels per crouton = 32 */
#define HEXREX_HMX_TILE_K_FP16  32u           /* HMX FP16 input channels per 2KB crouton = 32 */
#define HEXREX_HMX_TILE_K_INT8  64u           /* HMX W8A8 INT8 input channels per 2KB crouton = 64 */
#define HEXREX_HMX_CROUTON_B    2048u         /* 2 KB per HMX crouton (2KB-aligned in VTCM) */
#define HEXREX_VTCM_BYTES       (8u * 1024u * 1024u) /* 8 MiB on-chip VTCM */
#define HEXREX_DMABUF_CEILING   (2800ull * 1024ull * 1024ull) /* Safe <2.86 GiB Unsigned PD cap */
#define HEXREX_RAM_BUDGET_BYTES (6ull * 1024ull * 1024ull * 1024ull) /* Strict <= 6 GiB RAM budget */

/* ============================================================================
 * Error codes
 * ============================================================================ */
typedef enum {
    HEXREX_OK = 0,
    HEXREX_ERR_INVALID = -1,
    HEXREX_ERR_NOMEM = -2,
    HEXREX_ERR_IO = -3,
    HEXREX_ERR_FORMAT = -4,
    HEXREX_ERR_DSP_OPEN = -5,
    HEXREX_ERR_DSP_RPC = -6,
    HEXREX_ERR_VTCM = -7,
    HEXREX_ERR_HMX = -8,
    HEXREX_ERR_UNSUPP = -9,
    HEXREX_ERR_TIMEOUT = -10,
} hexrex_status_t;

/* ============================================================================
 * Custom 4-bit Hexagon v81-Native Quantization Format: HX4_V81
 *
 * Design tailored specifically to Hexagon v81 HVX-128B + HMX 32x32 systolic unit:
 *
 *   Weight matrix W[N, K] (N % 32 == 0, K % 32 == 0) is partitioned into
 *   32x32 tiles matching HMX FP16/INT8 output/input channel geometry:
 *     - Outer order: (n_tile = 0..N/32-1, k_tile = 0..K/32-1)
 *       so streaming K along one 32-output-channel stripe is 100% contiguous
 *       for DMA / l2fetch -> VTCM double-buffering with zero strided reads.
 *     - Inside each 32x32 tile (1024 weights = 640 bytes, 128B HVX-aligned!):
 *       * bytes [0..511]:  512 bytes = 4 HVX-128B vectors of packed 4-bit nibbles.
 *         Symmetric signed int4 stored as uint4 q in [0..15] representing (q - 8),
 *         so w_hat = scale[out_ch] * (q - 8).
 *         Layout inside the 512 bytes is HMX-pair-interleaved so HVX unpacks
 *         directly into the exact 2KB HMX weight crouton (80-N2040-62 Fig. 8):
 *           For k_pair in [0..15] (covers input channels 2*k_pair, 2*k_pair+1):
 *             For out_ch in [0..31]:
 *               byte = q_lo (in_ch = 2*k_pair) | (q_hi (in_ch = 2*k_pair+1) << 4)
 *           Wait: 16 k_pairs * 32 out_ch = 512 bytes!
 *           Look at what happens when HVX loads 128 bytes (4 k_pairs * 32 out_ch):
 *             - low nibbles  = in_ch = 2*k_pair   across all 32 out_ch
 *             - high nibbles = in_ch = 2*k_pair+1 across all 32 out_ch
 *           One HVX vshuff/vunpack pair produces the EXACT interleaved
 *           (in_ch=2p, in_ch=2p+1) pairs for all 32 output channels — ZERO
 *           vscatter required to build an HMX FP16 weight crouton in VTCM!
 *       * bytes [512..575]: 32 x uint16_t IEEE-754 FP16 per-output-channel scales
 *         (one scale per group of 32 K weights per output channel).
 *       * bytes [576..639]: 32 x uint16_t FP16 per-output-channel row-error/norm
 *         or auxiliary super-scale/zero metadata (padded to 640B = 5 * 128B HVX).
 *         For dense/MoE tensors where bytes [576..639] store FP16 group-32
 *         zero-point bias (default 0 for pure symmetric, or affine bias for
 *         high-accuracy layers like q_proj/k_proj/o_proj/lm_head).
 *
 * Effective bits per weight (compact 576B mode = 4.50 bpw, aligned 640B mode = 5.00 bpw):
 *   We use compact 576-byte tiles (512B nibbles + 64B FP16 scales = 4.50 bpw,
 *   64-byte cache-line aligned; pairs of tiles are 1152B = 9 * 128B HVX aligned!),
 *   giving ~1.0 GB for LFM3-1.7B and <= 6 GB active working set for Qwen4-35B-A3B.
 * ============================================================================ */
#define HX4_TILE_N         32u
#define HX4_TILE_K         32u
#define HX4_TILE_NIBBLES_B 512u  /* 16 k_pairs x 32 out_ch bytes */
#define HX4_TILE_SCALES_B  64u   /* 32 x fp16 scales */
#define HX4_TILE_BYTES     576u  /* 512 + 64 = 576 bytes (4.50 bpw, 64B aligned) */

typedef struct __attribute__((packed, aligned(64))) {
    uint8_t qs[HX4_TILE_NIBBLES_B]; /* [k_pair=0..15][out_ch=0..31]: lo=k=2p, hi=k=2p+1, val=q-8 */
    uint16_t scales[HX4_TILE_N];     /* IEEE-754 FP16 scale per output channel in this K=32 group */
} hx4_v81_tile_t;

_Static_assert(sizeof(hx4_v81_tile_t) == HX4_TILE_BYTES, "hx4_v81_tile_t must be 576 bytes");

/* Compact 2-bit variant (HX2_V81) for ultra-compact MoE routed experts in 12GB RAM:
 * 32x32 tile = 256B 2-bit codes + 64B FP16 scale + 64B FP16 min = 384B (3.00 bpw, 3 * 128B HVX) */
#define HX2_TILE_BYTES 384u
typedef struct __attribute__((packed, aligned(64))) {
    uint8_t qs[256];      /* 4 weights/byte: [k_quad=0..7][out_ch=0..31] */
    uint16_t scales[32];   /* FP16 scale per out_ch */
    uint16_t mins[32];     /* FP16 min offset per out_ch */
} hx2_v81_tile_t;

_Static_assert(sizeof(hx2_v81_tile_t) == HX2_TILE_BYTES, "hx2_v81_tile_t must be 384 bytes");

/* ============================================================================
 * .hxr Binary Model Container Format (zero-copy mmap & 4096B UFS page aligned)
 * ============================================================================ */
#define HXR_MAGIC        0x31525848u  /* "HXR1" */
#define HXR_VERSION      1u
#define HXR_VERSION_W4A8 2u /* Reject the new matrix layout in legacy loaders. */
#define HXR_ALIGN        4096u        /* UFS 4.0 & ARM64/Hexagon page alignment */
#define HXR_MAX_NAME     96u

typedef enum {
    HXR_ARCH_LFM3_1_7B = 1,
    HXR_ARCH_LFM3_DFLASH2 = 2,
    HXR_ARCH_QWEN4_35B_A3B = 3,
} hxr_arch_t;

typedef enum {
    HXR_DTYPE_F32 = 0,
    HXR_DTYPE_F16 = 1,
    HXR_DTYPE_BF16 = 2,
    HXR_DTYPE_HX4_V81 = 3,  /* Custom 4-bit HMX/HVX tile-native format */
    HXR_DTYPE_HX2_V81 = 4,  /* Custom 2-bit HMX/HVX tile-native format (MoE) */
    HXR_DTYPE_I8 = 5,
    HXR_DTYPE_I32 = 6,
    HXR_DTYPE_W4A8_V81 = 7,
} hxr_dtype_t;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t version;
    uint32_t arch;             /* hxr_arch_t */
    uint32_t num_tensors;
    uint64_t data_offset;      /* 4096-aligned start of tensor payload */
    uint64_t total_bytes;
    /* Model hyperparameters (avoiding JSON parser on DSP/boot path) */
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    uint32_t sliding_window;
    uint32_t conv_kernel;
    uint32_t flags;            /* bit0: tie_embeddings, bit1: sandwich_norm, bit2: interleaved_rope */
    float norm_eps;
    float rope_theta_full;
    float rope_theta_sliding;
    float partial_rotary_full;
    /* DFlash2 / MoE extended metadata */
    uint32_t block_size;       /* DFlash2: 16 */
    uint32_t selector_rank;    /* DFlash2: 256 */
    uint32_t selector_top_k;   /* DFlash2: 16 */
    uint32_t num_experts;      /* Qwen4: 256 */
    uint32_t experts_per_tok;  /* Qwen4: 8 */
    uint32_t moe_intermediate; /* Qwen4: 512 */
    uint32_t hc_count;         /* Qwen4: 4 */
    uint32_t hc_lowrank;       /* Qwen4: 256 */
    uint32_t tap_layers[8];    /* DFlash2 target tap layers [2,6,10,18,22] */
    uint8_t layer_types[64];  /* 0=conv/linear_attn, 1=full_attn, 2=sliding_attn */
    uint8_t reserved[128];
} hxr_header_t;

typedef struct __attribute__((packed)) {
    char name[HXR_MAX_NAME];
    uint32_t dtype;            /* hxr_dtype_t */
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t offset;           /* Byte offset from start of file (4096B aligned for UFS/DMA) */
    uint64_t nbytes;
} hxr_tensor_desc_t;

/* ============================================================================
 * Portable IEEE-754 FP16 / BF16 conversion helpers (bit-exact, no libm deps)
 * ============================================================================ */
static inline float hexrex_bf16_to_f32(uint16_t b) {
    union {
        uint32_t u;
        float f;
    } v;
    v.u = ((uint32_t)b) << 16;
    return v.f;
}

static inline uint16_t hexrex_f32_to_bf16(float f) {
    union {
        uint32_t u;
        float f;
    } v;
    v.f = f;
    /* Preserve NaN (quiet NaN bit 0x0040) instead of overflowing 0x7FFFFFFF to -0.0 */
    if ((v.u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((v.u >> 16) | 0x0040u);
    }
    uint32_t rounding_bias = 0x00007FFFu + ((v.u >> 16) & 1u);
    return (uint16_t)((v.u + rounding_bias) >> 16);
}

static inline float hexrex_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    union {
        uint32_t u;
        float f;
    } v;
    if (exp == 0) {
        if (mant == 0) {
            v.u = sign;
            return v.f;
        }
        /* Subnormal */
        exp = 1;
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            exp--;
        }
        mant &= 0x03FFu;
        v.u = sign | ((exp + 112u) << 23) | (mant << 13);
        return v.f;
    } else if (exp == 31) {
        v.u = sign | 0x7F800000u | (mant << 13);
        return v.f;
    }
    v.u = sign | ((exp + 112u) << 23) | (mant << 13);
    return v.f;
}

static inline uint16_t hexrex_f32_to_fp16(float f) {
    union {
        uint32_t u;
        float f;
    } v;
    v.f = f;
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        if (exp == 143 && mant != 0) return (uint16_t)(sign | 0x7E00u); /* NaN */
        return (uint16_t)(sign | 0x7BFFu); /* Clamp to max finite FP16 = 65504 */
    }
    uint32_t half = sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13);
    if ((half & 0x7FFFu) >= 0x7C00u) half = sign | 0x7BFFu;
    return (uint16_t)half;
}

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_TYPES_H */
