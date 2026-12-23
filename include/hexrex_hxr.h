/*
 * hexrex_hxr.h — Zero-copy mmap .hxr v1 model loader, HX4_V81 quantizer/dequantizer,
 * and multi-threaded SIMD host linear/GEMV/GEMM kernels (plus DSP offload hooks).
 */
#ifndef HEXREX_HXR_H
#define HEXREX_HXR_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "hexrex_types.h"
#include "hexrex_fastrpc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int fd;
    void *map_base;
    size_t file_size;
    hxr_header_t hdr;
    hxr_tensor_desc_t *descs;
    bool no_mmap; /* true for UFS streaming mode (> RAM budget) */

    /* Optional contiguous DMA-BUF / shared-arena backing for zero-copy CDSP SPSC ring */
    hexrex_dsp_session_t *dmabuf_sess;
    int dmabuf_fd;
    size_t dmabuf_size;
    size_t tail_offset; /* 128B-aligned byte offset after file payload for DSP-native tables */
} hxr_file_t;

typedef struct {
    const hxr_tensor_desc_t *desc;
    const void *data; /* NULL if no_mmap=true (must stream via pread) */
} hxr_tensor_t;

/* Return false to emit the separate projection and SwiGLU commands. */
bool hexrex_ffn_hx4_cmd(hexrex_cmd_t *cmd, const hexrex_dsp_session_t *sess, uint32_t rows, uint32_t width,
                        const hxr_tensor_t *gate, const hxr_tensor_t *up, const hxr_tensor_t *down, uint64_t in_off,
                        uint64_t out_off, uint32_t flags);

/* Open / close .hxr file (mmap_all=true maps whole file; false opens fd for UFS pread) */
int hxr_open(hxr_file_t *hf, const char *path, bool mmap_all);
int hxr_open_shared(hxr_file_t *hf, const char *path, hexrex_dsp_session_t *sess, size_t extra_tail_bytes);
void hxr_close(hxr_file_t *hf);

/* Find tensor by exact name; returns HEXREX_OK or HEXREX_ERR_FORMAT */
int hxr_find_tensor(const hxr_file_t *hf, const char *name, hxr_tensor_t *out);

/* Read tensor bytes via pread (works in both mmap and UFS streaming mode) */
int hxr_pread_tensor(const hxr_file_t *hf, const hxr_tensor_desc_t *desc, uint64_t rel_offset, void *dst,
                     size_t nbytes);

/* ============================================================================
 * HX4_V81 Quantize / Dequantize Primitives (bit-exact match with dsp/hexrex_hvx_v81.h)
 * ============================================================================ */
void hexrex_quantize_f32_to_hx4(hx4_v81_tile_t *out_tiles, const float *w_nk, uint32_t N, uint32_t K);
void hexrex_quantize_bf16_to_hx4(hx4_v81_tile_t *out_tiles, const uint16_t *w_nk_bf16, uint32_t N, uint32_t K);
void hexrex_quantize_f16_to_hx4(hx4_v81_tile_t *out_tiles, const uint16_t *w_nk_f16, uint32_t N, uint32_t K);

void hexrex_dequant_hx4_to_f32(float *out_nk, const hx4_v81_tile_t *tiles, uint32_t N, uint32_t K);
void hexrex_dequant_hx4_row(float *out_k, const hx4_v81_tile_t *tiles, uint32_t row_idx, uint32_t K);

/* ============================================================================
 * HX2_V81 (2-bit, 3.00 bpw) Quantize / Dequantize (bit-exact match with HVX)
 * ============================================================================ */
void hexrex_quantize_f32_to_hx2(hx2_v81_tile_t *out_tiles, const float *w_nk, uint32_t N, uint32_t K);
void hexrex_quantize_bf16_to_hx2(hx2_v81_tile_t *out_tiles, const uint16_t *w_nk_bf16, uint32_t N, uint32_t K);
void hexrex_quantize_f16_to_hx2(hx2_v81_tile_t *out_tiles, const uint16_t *w_nk_f16, uint32_t N, uint32_t K);

void hexrex_dequant_hx2_to_f32(float *out_nk, const hx2_v81_tile_t *tiles, uint32_t N, uint32_t K);
void hexrex_dequant_hx2_row(float *out_k, const hx2_v81_tile_t *tiles, uint32_t row_idx, uint32_t K);

/* ============================================================================
 * Multi-threaded Host Linear Projection: Y[M, N] = X[M, K] * W[N, K]^T
 * Supports HXR_DTYPE_HX4_V81, HXR_DTYPE_HX2_V81, HXR_DTYPE_F16, BF16, F32.
 * Dispatches to Hexagon v81 CDSP when sess != NULL and DSP is active!
 * ============================================================================ */
void hexrex_set_num_threads(int nthreads);
int hexrex_get_num_threads(void);

int hexrex_linear_f32(hexrex_dsp_session_t *sess,       /* Optional CDSP session (NULL -> host CPU) */
                      const float *x_mk,       /* [M, K] */
                      const hxr_tensor_t *w_nk,       /* [N, K] in HX4_V81, F16, BF16, or F32 */
                      float *y_mn,       /* [M, N] */
                      uint32_t M);

/* Direct embedding row lookup from HX4_V81, F16, BF16, or F32 [V, D] table */
int hexrex_embed_lookup(const hxr_tensor_t *table, uint32_t row_idx, float *out_d);

/* Multi-core lock-free spin-pool parallel_for (shared across linear, attention, and DFlash2) */
typedef void (*hexrex_task_fn)(uint32_t start, uint32_t end, void *arg);
void hexrex_parallel_for(uint32_t total, hexrex_task_fn fn, void *arg);

/* SIMD-accelerated (AVX-512/F16C / ARM64 NEON FP16) KV attention primitives */
float hexrex_dot_f32_f16(const float *q, const uint16_t *k_fp16, uint32_t dim);
void hexrex_axpy_f32_f16(float *acc, float weight, const uint16_t *v_fp16, uint32_t dim);

/* F32 RMSNorm: out[d] = (in[d] / sqrt(mean(in^2) + eps)) * weight[d] */
void hexrex_rmsnorm_f32(float *out, const float *in, const float *weight, uint32_t dim, float eps);

/* SiLU helper */
float hexrex_silu_f32(float x);

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_HXR_H */
