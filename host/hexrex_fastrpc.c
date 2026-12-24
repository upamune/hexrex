/*
 * hexrex_fastrpc.c — Bare-metal Host ARM64 <-> Hexagon v81 CDSP FastRPC
 * transport (zero QNN, zero root required on Samsung Galaxy Z Fold8 Ultra).
 *
 * Uses Qualcomm FastRPC Unsigned PD on Android CDSP with persistent lock-free
 * C11 SPSC ring execution, fastrpc_mmap(FASTRPC_MAP_FD) multi-slot SMMU
 * arenas (allowing LFM3 target + DFlash2 drafter to coexist simultaneously),
 * and an opcode-identical POSIX loopback worker for bit-accurate x86_64/ARM64
 * dev and CI testing without physical hardware.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <dlfcn.h>
#if defined(__linux__)
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
#endif
#if defined(__F16C__) && defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
#endif

#include "../include/hexrex_w4a8_ref.h"
#include "../include/hexrex_dsp_abi.h"
#include "../include/hexrex_ring.h"
#include "../include/hexrex_fastrpc.h"

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
#include "remote.h"
#include "rpcmem.h"
#include "hexrex_dsp.h"
#endif

typedef struct {
    bool bound;
    const uint8_t *weights_base;
    uint8_t *acts_base;
    int weights_fd;
    int acts_fd;
    uint64_t weights_bytes;
    uint64_t acts_bytes;
    bool weights_mapped;
    bool acts_mapped;
} hexrex_arena_slot_t;

struct hexrex_dsp_session {
    bool use_cdsp;
    void *dl_cdsp;
    uint64_t remote_h;
    size_t dmabuf_allocated;
    hexrex_hw_info_t hw;

    /* Lock-free C11 SPSC ring shared memory (loopback or uncached DMA-BUF) */
    hexrex_ring_shm_t *ring_shm;
    int ring_fd;
    bool ring_mapped;
    pthread_t loopback_tid;
    bool loopback_running;
    uint32_t next_seq;
    uint64_t compute_ops;
    bool profile;
    struct {
        uint64_t calls, cycles;
    } op_stats[HEXREX_OP_FFN_W4A8 + 1u];

    /* Multi-slot bound arenas (0..HEXREX_MAX_ARENAS-1) for zero-copy ring ops.
     * Host modifies `arenas[s]` only while the corresponding slot is quiescent
     * and publishes/retires via synchronous BIND_ARENA / UNBIND_ARENA commands
     * on the SPSC ring so the worker thread's local copy has zero data races. */
    _Atomic uint32_t bound_mask;
    hexrex_arena_slot_t arenas[HEXREX_MAX_ARENAS];
    hexrex_arena_slot_t pending_bind;
    pthread_t cdsp_ring_tid;
    bool cdsp_ring_running;
    int init_weights_fd;
    uint64_t init_weights_bytes;
    int init_acts_fd;
    uint64_t init_acts_bytes;

    /* CDSP Subsystem Restart (SSR, e.g. AEE_ECONNRESET 0x8000040d) & ring watchdog */
    _Atomic int ring_worker_exited;
    _Atomic int cdsp_rpc_err;
    uint32_t ssr_recoveries;
    uint32_t ring_timeout_ms;
    uint32_t watchdog_timeouts;
};

/* ============================================================================
 * Portable CPU bit-exact reference kernels (used by loopback & parity tests)
 * ============================================================================ */
static inline float lb_silu(float x) {
    return x / (1.0f + expf(-x));
}

static void cpu_matmul_fp16(const uint16_t *a, const uint16_t *b, uint16_t *c, uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                acc += hexrex_fp16_to_f32(a[(size_t)m * K + k]) * hexrex_fp16_to_f32(b[(size_t)k * N + n]);
            }
            c[(size_t)m * N + n] = hexrex_f32_to_fp16(acc);
        }
    }
}

static inline float lb_dot_f32(const float *restrict a, const float *restrict b, uint32_t K) {
    uint32_t k = 0u;
    float acc = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    for (; k + 32u <= K; k += 32u) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 0u), _mm256_loadu_ps(b + k + 0u), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8u), _mm256_loadu_ps(b + k + 8u), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 16u), _mm256_loadu_ps(b + k + 16u), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 24u), _mm256_loadu_ps(b + k + 24u), s3);
    }
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    for (; k + 8u <= K; k += 8u) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), s0);
    }
    __m128 lo = _mm256_castps256_ps128(s0);
    __m128 hi = _mm256_extractf128_ps(s0, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    acc = _mm_cvtss_f32(lo);
#elif defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    for (; k + 8u <= K; k += 8u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + k), vld1q_f32(b + k));
        s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4u), vld1q_f32(b + k + 4u));
    }
    acc = vaddvq_f32(vaddq_f32(s0, s1));
#endif
    for (; k < K; ++k) acc += a[k] * b[k];
    return acc;
}

static void cpu_matmul_hx4_generic(const void *a_ptr, bool act_f32, const hx4_v81_tile_t *w, float *c, uint32_t M,
                                   uint32_t N, uint32_t K) {
    const uint32_t n_ntiles = N >> 5;
    const uint32_t n_ktiles = K >> 5;
    memset(c, 0, (size_t)M * N * sizeof(float));
    float w_tile[32][32];
    for (uint32_t nt = 0u; nt < n_ntiles; ++nt) {
        const hx4_v81_tile_t *trow = w + (size_t)nt * n_ktiles;
        const uint32_t n0 = nt << 5;
        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            const hx4_v81_tile_t *t = &trow[kt];
            const uint32_t k0 = kt << 5;
            for (uint32_t n = 0u; n < 32u; ++n) {
                const float sc = hexrex_fp16_to_f32(t->scales[n]);
                float *wn = w_tile[n];
                for (uint32_t kp = 0u; kp < 16u; ++kp) {
                    const uint8_t byte = t->qs[kp * 32u + n];
                    wn[2u * kp + 0u] = (float)((int)(byte & 0x0Fu) - 8) * sc;
                    wn[2u * kp + 1u] = (float)((int)(byte >> 4) - 8) * sc;
                }
            }
            for (uint32_t m = 0u; m < M; ++m) {
                float a_k[32];
                const float *ak_ptr = a_k;
                if (act_f32) {
                    ak_ptr = (const float *)a_ptr + (size_t)m * K + k0;
                } else {
                    const uint16_t *arow = (const uint16_t *)a_ptr + (size_t)m * K + k0;
                    for (uint32_t j = 0u; j < 32u; ++j) a_k[j] = hexrex_fp16_to_f32(arow[j]);
                }
                float *crow = c + (size_t)m * N + n0;
                for (uint32_t n = 0u; n < 32u; ++n) {
                    crow[n] += lb_dot_f32(ak_ptr, w_tile[n], 32u);
                }
            }
        }
    }
}

static void cpu_matmul_hx2_generic(const float *a_f32, const hx2_v81_tile_t *w, float *c, uint32_t M, uint32_t N,
                                   uint32_t K) {
    const uint32_t n_ntiles = N >> 5;
    const uint32_t n_ktiles = K >> 5;
    for (uint32_t m = 0u; m < M; ++m) {
        const float *arow = a_f32 + (size_t)m * K;
        float *crow = c + (size_t)m * N;
        for (uint32_t nt = 0u; nt < n_ntiles; ++nt) {
            float acc[32];
            memset(acc, 0, sizeof(acc));
            const hx2_v81_tile_t *trow = w + (size_t)nt * n_ktiles;
            for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                const hx2_v81_tile_t *t = &trow[kt];
                const float *ak = arow + (kt << 5);
                for (uint32_t n = 0u; n < 32u; ++n) {
                    const float sc = hexrex_fp16_to_f32(t->scales[n]);
                    const float mn = hexrex_fp16_to_f32(t->mins[n]);
                    float sum_xq = 0.0f;
                    float sum_x = 0.0f;
                    for (uint32_t kq = 0u; kq < 8u; ++kq) {
                        uint8_t byte = t->qs[kq * 32u + n];
                        const float x0 = ak[4u * kq + 0u];
                        const float x1 = ak[4u * kq + 1u];
                        const float x2 = ak[4u * kq + 2u];
                        const float x3 = ak[4u * kq + 3u];
                        sum_x += x0 + x1 + x2 + x3;
                        sum_xq += x0 * (float)(byte & 0x03u) + x1 * (float)((byte >> 2) & 0x03u) +
                                  x2 * (float)((byte >> 4) & 0x03u) + x3 * (float)((byte >> 6) & 0x03u);
                    }
                    acc[n] += sc * sum_xq + mn * sum_x;
                }
            }
            memcpy(crow + (nt << 5), acc, sizeof(acc));
        }
    }
}

static inline void lb_unpack_f16_row(float *restrict dst, const uint16_t *restrict src, uint32_t K) {
    uint32_t k = 0u;
#if defined(__F16C__) && defined(__AVX2__)
    for (; k + 8u <= K; k += 8u) {
        __m128i h = _mm_loadu_si128((const __m128i *)(src + k));
        _mm256_storeu_ps(dst + k, _mm256_cvtph_ps(h));
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; k + 4u <= K; k += 4u) {
        float16x4_t h = vld1_f16((const __fp16 *)(src + k));
        vst1q_f32(dst + k, vcvt_f32_f16(h));
    }
#endif
    for (; k < K; ++k) dst[k] = hexrex_fp16_to_f32(src[k]);
}

static inline void cpu_topk_buf_init(int32_t *ids, float *vals, uint32_t cap) {
    for (uint32_t i = 0u; i < cap; ++i) {
        ids[i] = -1;
        vals[i] = -1e30f;
    }
}

static inline void cpu_topk_buf_insert(int32_t *ids, float *vals, uint32_t k_cnt, int32_t id, float val) {
    if (k_cnt == 1u) {
        if (val > vals[0] || (val == vals[0] && (ids[0] < 0 || id < ids[0]))) {
            vals[0] = val;
            ids[0] = id;
        }
        return;
    }
    const uint32_t last = k_cnt - 1u;
    if (val < vals[last] || (val == vals[last] && ids[last] >= 0 && id > ids[last])) return;
    uint32_t pos = last;
    while (pos > 0u) {
        float pv = vals[pos - 1u];
        int32_t pid = ids[pos - 1u];
        if (val > pv || (val == pv && (pid < 0 || id < pid))) {
            vals[pos] = pv;
            ids[pos] = pid;
            pos--;
        } else {
            break;
        }
    }
    vals[pos] = val;
    ids[pos] = id;
}

static inline void cpu_topk_row_ptrs(void *base, uint32_t idx, bool is_topk64, int32_t **out_ids, float **out_vals) {
    if (is_topk64) {
        hexrex_topk64_row_t *r = (hexrex_topk64_row_t *)base + idx;
        *out_ids = r->ids;
        *out_vals = r->vals;
    } else {
        hexrex_topk_row_t *r = (hexrex_topk_row_t *)base + idx;
        *out_ids = r->ids;
        *out_vals = r->vals;
    }
}

typedef struct {
    float max_v;
    double sum_e;
} cpu_lse_acc_t;

static inline void cpu_lse_update(cpu_lse_acc_t *a, float val) {
    if (a->sum_e == 0.0) {
        a->max_v = val;
        a->sum_e = 1.0;
    } else if (val > a->max_v) {
        float diff = a->max_v - val;
        a->sum_e = (diff > -20.0f) ? (a->sum_e * (double)expf(diff) + 1.0) : 1.0;
        a->max_v = val;
    } else if (val > a->max_v - 20.0f) {
        a->sum_e += (double)expf(val - a->max_v);
    }
}

static int cpu_lm_head_topk(const float *x_f32, const void *w_ptr, void *c_out, void *d_out, uint32_t M, uint32_t V,
                            uint32_t K, uint32_t k_top, uint32_t flags) {
    if (!x_f32 || !w_ptr || !c_out || M == 0u || V == 0u || K == 0u) return HEXREX_ERR_INVALID;
    const bool is_topk64 = (flags & HEXREX_FLAG_LM_TOPK64) != 0u;
    const uint32_t max_k = is_topk64 ? HEXREX_LM_TOPK64_MAX : HEXREX_LM_TOPK_MAX;
    if (k_top == 0u) k_top = 1u;
    if (k_top > max_k) k_top = max_k;
    const bool topk_only = (flags & HEXREX_FLAG_LM_TOPK_ONLY) != 0u;
    const bool dual_out = (flags & HEXREX_FLAG_LM_DUAL_OUT) != 0u;
    const bool want_lse = (flags & HEXREX_FLAG_LM_OUT_LSE) != 0u;
    const bool w_f32 = (flags & HEXREX_FLAG_WGT_F32) != 0u;
    const bool w_hx4 = (flags & HEXREX_FLAG_WGT_HX4) != 0u;
    const bool w_hx2 = (flags & HEXREX_FLAG_WGT_HX2) != 0u;
    if ((w_hx4 || w_hx2) && ((V & 31u) != 0u || (K & 31u) != 0u)) return HEXREX_ERR_INVALID;

    if (topk_only) {
        float *lse_out = want_lse ? (float *)d_out : NULL;
        cpu_lse_acc_t stack_lse[64];
        cpu_lse_acc_t *lse_acc = NULL;
        if (lse_out) {
            lse_acc = (M <= 64u) ? stack_lse : (cpu_lse_acc_t *)calloc(M, sizeof(cpu_lse_acc_t));
            if (!lse_acc) return HEXREX_ERR_NOMEM;
            for (uint32_t m = 0u; m < M; ++m) {
                lse_acc[m].max_v = -1e30f;
                lse_acc[m].sum_e = 0.0;
            }
        }
        for (uint32_t m = 0u; m < M; ++m) {
            int32_t *ids;
            float *vals;
            cpu_topk_row_ptrs(c_out, m, is_topk64, &ids, &vals);
            cpu_topk_buf_init(ids, vals, max_k);
        }
        if (w_hx4 || w_hx2) {
            float *row_buf = (float *)malloc((size_t)V * sizeof(float));
            if (!row_buf) {
                if (lse_acc && lse_acc != stack_lse) free(lse_acc);
                return HEXREX_ERR_NOMEM;
            }
            for (uint32_t m = 0u; m < M; ++m) {
                if (w_hx4) {
                    cpu_matmul_hx4_generic(x_f32 + (size_t)m * K, true, (const hx4_v81_tile_t *)w_ptr, row_buf, 1u, V,
                                           K);
                } else {
                    cpu_matmul_hx2_generic(x_f32 + (size_t)m * K, (const hx2_v81_tile_t *)w_ptr, row_buf, 1u, V, K);
                }
                int32_t *ids;
                float *vals;
                cpu_topk_row_ptrs(c_out, m, is_topk64, &ids, &vals);
                for (uint32_t v = 0u; v < V; ++v) {
                    cpu_topk_buf_insert(ids, vals, k_top, (int32_t)v, row_buf[v]);
                    if (lse_acc) cpu_lse_update(&lse_acc[m], row_buf[v]);
                }
            }
            free(row_buf);
        } else if (w_f32) {
            const float *wf = (const float *)w_ptr;
            for (uint32_t v = 0u; v < V; ++v) {
                const float *wrow = wf + (size_t)v * K;
                for (uint32_t m = 0u; m < M; ++m) {
                    float acc = lb_dot_f32(x_f32 + (size_t)m * K, wrow, K);
                    int32_t *ids;
                    float *vals;
                    cpu_topk_row_ptrs(c_out, m, is_topk64, &ids, &vals);
                    cpu_topk_buf_insert(ids, vals, k_top, (int32_t)v, acc);
                    if (lse_acc) cpu_lse_update(&lse_acc[m], acc);
                }
            }
        } else {
            const uint16_t *w16 = (const uint16_t *)w_ptr;
            float stack_w[4096];
            float *w_tmp = (K <= 4096u) ? stack_w : (float *)malloc((size_t)K * sizeof(float));
            if (!w_tmp) {
                if (lse_acc && lse_acc != stack_lse) free(lse_acc);
                return HEXREX_ERR_NOMEM;
            }
            for (uint32_t v = 0u; v < V; ++v) {
                lb_unpack_f16_row(w_tmp, w16 + (size_t)v * K, K);
                for (uint32_t m = 0u; m < M; ++m) {
                    float acc = lb_dot_f32(x_f32 + (size_t)m * K, w_tmp, K);
                    int32_t *ids;
                    float *vals;
                    cpu_topk_row_ptrs(c_out, m, is_topk64, &ids, &vals);
                    cpu_topk_buf_insert(ids, vals, k_top, (int32_t)v, acc);
                    if (lse_acc) cpu_lse_update(&lse_acc[m], acc);
                }
            }
            if (w_tmp != stack_w) free(w_tmp);
        }
        if (lse_out && lse_acc) {
            for (uint32_t m = 0u; m < M; ++m) {
                lse_out[m] =
                    (lse_acc[m].sum_e > 0.0) ? (lse_acc[m].max_v + (float)log(lse_acc[m].sum_e)) : lse_acc[m].max_v;
            }
            if (lse_acc != stack_lse) free(lse_acc);
        }
        return HEXREX_OK;
    }

    float *logits = (float *)c_out;
    if (w_hx4) {
        cpu_matmul_hx4_generic(x_f32, true, (const hx4_v81_tile_t *)w_ptr, logits, M, V, K);
    } else if (w_hx2) {
        cpu_matmul_hx2_generic(x_f32, (const hx2_v81_tile_t *)w_ptr, logits, M, V, K);
    } else if (w_f32) {
        for (uint32_t v = 0u; v < V; ++v) {
            const float *wr = (const float *)w_ptr + (size_t)v * K;
            for (uint32_t m = 0u; m < M; ++m) {
                logits[(size_t)m * V + v] = lb_dot_f32(x_f32 + (size_t)m * K, wr, K);
            }
        }
    } else {
        const uint16_t *w16 = (const uint16_t *)w_ptr;
        float stack_w[4096];
        float *w_tmp = (K <= 4096u) ? stack_w : (float *)malloc((size_t)K * sizeof(float));
        if (!w_tmp) return HEXREX_ERR_NOMEM;
        for (uint32_t v = 0u; v < V; ++v) {
            lb_unpack_f16_row(w_tmp, w16 + (size_t)v * K, K);
            for (uint32_t m = 0u; m < M; ++m) {
                logits[(size_t)m * V + v] = lb_dot_f32(x_f32 + (size_t)m * K, w_tmp, K);
            }
        }
        if (w_tmp != stack_w) free(w_tmp);
    }
    if (dual_out && d_out) {
        for (uint32_t m = 0u; m < M; ++m) {
            int32_t *ids;
            float *vals;
            cpu_topk_row_ptrs(d_out, m, is_topk64, &ids, &vals);
            cpu_topk_buf_init(ids, vals, max_k);
            const float *lr = logits + (size_t)m * V;
            for (uint32_t v = 0u; v < V; ++v) cpu_topk_buf_insert(ids, vals, k_top, (int32_t)v, lr[v]);
        }
    } else if (want_lse && d_out) {
        float *lse_out = (float *)d_out;
        for (uint32_t m = 0u; m < M; ++m) {
            cpu_lse_acc_t acc = {-1e30f, 0.0};
            const float *lr = logits + (size_t)m * V;
            for (uint32_t v = 0u; v < V; ++v) cpu_lse_update(&acc, lr[v]);
            lse_out[m] = (acc.sum_e > 0.0) ? (acc.max_v + (float)log(acc.sum_e)) : acc.max_v;
        }
    }
    return HEXREX_OK;
}

static void cpu_linear_f32(const float *x, const float *w, float *y, uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t m = 0u; m < M; ++m) {
        const float *xr = x + (size_t)m * K;
        float *yr = y + (size_t)m * N;
        for (uint32_t n = 0u; n < N; ++n) {
            const float *wr = w + (size_t)n * K;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) acc += xr[k] * wr[k];
            yr[n] = acc;
        }
    }
}

static void cpu_rmsnorm_rows(float *out_all, const float *in_all, const float *w, uint32_t rows, uint32_t dim,
                             float eps, bool fuse_residual) {
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *in = in_all + (size_t)r * dim;
        float *out = out_all + (size_t)r * dim;
        double ss = 0.0;
        for (uint32_t d = 0u; d < dim; ++d) ss += (double)in[d] * (double)in[d];
        float inv = 1.0f / sqrtf((float)(ss / (double)dim) + eps);
        if (fuse_residual) {
            for (uint32_t d = 0u; d < dim; ++d) out[d] += in[d] * inv * w[d];
        } else {
            for (uint32_t d = 0u; d < dim; ++d) out[d] = in[d] * inv * w[d];
        }
    }
}

static void cpu_shortconv7_rows(float *y_all, const float *bcx_all, const float *w_tap, float *state_6xD, uint32_t rows,
                                uint32_t dim) {
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *B = bcx_all + (size_t)r * (3u * dim);
        const float *C = B + dim;
        const float *X = C + dim;
        float *y = y_all + (size_t)r * dim;
        for (uint32_t d = 0u; d < dim; ++d) {
            float bx = B[d] * X[d];
            float acc = state_6xD[0u * dim + d] * w_tap[0u * dim + d] + state_6xD[1u * dim + d] * w_tap[1u * dim + d] +
                        state_6xD[2u * dim + d] * w_tap[2u * dim + d] + state_6xD[3u * dim + d] * w_tap[3u * dim + d] +
                        state_6xD[4u * dim + d] * w_tap[4u * dim + d] + state_6xD[5u * dim + d] * w_tap[5u * dim + d] +
                        bx * w_tap[6u * dim + d];
            state_6xD[0u * dim + d] = state_6xD[1u * dim + d];
            state_6xD[1u * dim + d] = state_6xD[2u * dim + d];
            state_6xD[2u * dim + d] = state_6xD[3u * dim + d];
            state_6xD[3u * dim + d] = state_6xD[4u * dim + d];
            state_6xD[4u * dim + d] = state_6xD[5u * dim + d];
            state_6xD[5u * dim + d] = bx;
            y[d] = C[d] * acc;
        }
    }
}

static void cpu_shortconv7_tree(float *y_all, const float *bcx_all, const float *w_tap, const float *state_6xD,
                                float *tree_bx, const int32_t *parent_idx, uint32_t rows, uint32_t dim) {
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *B = bcx_all + (size_t)r * (3u * dim);
        const float *X = B + 2u * dim;
        float *bx_dst = tree_bx + (size_t)r * dim;
        for (uint32_t d = 0u; d < dim; ++d) bx_dst[d] = B[d] * X[d];
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *C = bcx_all + (size_t)r * (3u * dim) + dim;
        const float *bx0 = tree_bx + (size_t)r * dim;
        float *y = y_all + (size_t)r * dim;
        const float *taps[6];
        int32_t cur = parent_idx[r];
        int cache_back = 0;
        for (int k = 5; k >= 0; --k) {
            if (cur >= 0) {
                taps[k] = tree_bx + (size_t)cur * dim;
                cur = parent_idx[cur];
            } else {
                int cs_idx = 5 - cache_back;
                taps[k] = (cs_idx >= 0) ? (state_6xD + (size_t)cs_idx * dim) : NULL;
                cache_back++;
            }
        }
        for (uint32_t d = 0u; d < dim; ++d) {
            float acc = bx0[d] * w_tap[6u * dim + d];
            for (int k = 0; k < 6; ++k) {
                if (taps[k]) acc += taps[k][d] * w_tap[(size_t)k * dim + d];
            }
            y[d] = C[d] * acc;
        }
    }
}

static void cpu_dconv2_block(const float *x, const float *kc, const float *base, float *out, uint32_t M, uint32_t D,
                             uint32_t group_sz, bool output_add) {
    const uint32_t ng = D / group_sz;
    const uint32_t kc_stride = 4u * ng;
    const float *b0 = output_add ? (base + 2u * D) : base;
    const float *b1 = output_add ? (base + 3u * D) : (base + D);
    const uint32_t k_off = output_add ? (2u * ng) : 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        const float *k0 = kc + (size_t)m * kc_stride + k_off;
        const float *k1 = k0 + ng;
        const float *x0 = x + (size_t)m * D;
        const float *x1 = (m > 0u) ? (x + (size_t)(m - 1u) * D) : NULL;
        float *dst = out + (size_t)m * D;
        for (uint32_t i = 0u; i < D; ++i) {
            uint32_t g = i / group_sz;
            float val = (b0[i] + k0[g]) * x0[i];
            if (x1) val += (b1[i] + k1[g]) * x1[i];
            if (output_add) {
                dst[i] += val;
            } else {
                dst[i] = val;
            }
        }
    }
}

static void cpu_apply_rope(float *v, const float *inv_freq, uint32_t pos, uint32_t head_dim, bool interleaved) {
    const uint32_t half = head_dim / 2u;
    for (uint32_t i = 0u; i < half; ++i) {
        const float f = inv_freq[i];
        if (f == 0.0f) continue;
        const float ang = (float)pos * f;
        const float c = cosf(ang);
        const float s = sinf(ang);
        if (interleaved) {
            float x0 = v[2u * i + 0u];
            float x1 = v[2u * i + 1u];
            v[2u * i + 0u] = x0 * c - x1 * s;
            v[2u * i + 1u] = x1 * c + x0 * s;
        } else {
            float x0 = v[i];
            float x1 = v[i + half];
            v[i] = x0 * c - x1 * s;
            v[i + half] = x1 * c + x0 * s;
        }
    }
}

static inline const void *resolve_ro_va(const uint8_t *base, uint64_t va) {
    return base ? (const void *)(base + va) : (const void *)(uintptr_t)va;
}

static inline void *resolve_rw_va(uint8_t *base, uint64_t va) {
    return base ? (void *)(base + va) : (void *)(uintptr_t)va;
}

static int cpu_gqa_attn(const hexrex_gqa_desc_t *desc, const uint8_t *w_base, uint8_t *a_base, uint32_t M,
                        uint32_t cur_pos, uint32_t pos0, uint32_t flags) {
    if (!desc || desc->num_heads == 0u || desc->num_kv_heads == 0u || desc->head_dim == 0u || M == 0u) {
        return HEXREX_ERR_INVALID;
    }
    const uint32_t H = desc->num_heads;
    const uint32_t KVH = desc->num_kv_heads;
    const uint32_t D = desc->head_dim;
    const uint32_t gqa = H / KVH;
    if (gqa == 0u) return HEXREX_ERR_INVALID;
    const uint32_t q_dim = H * D;
    const uint32_t kv_dim = KVH * D;
    const bool tree_mode = (flags & HEXREX_FLAG_TREE_VERIFY) != 0u;
    const bool kv_f32 = (flags & HEXREX_FLAG_KV_F32) != 0u;
    const bool interleaved = (flags & HEXREX_FLAG_ROPE_INTERLEAVED) != 0u;
    const bool bidir = (flags & HEXREX_FLAG_ATTN_BIDIR) != 0u;
    const bool kv_only = (flags & HEXREX_FLAG_ATTN_KV_ONLY) != 0u;
    const bool has_gate = (flags & HEXREX_FLAG_ATTN_HAS_GATE) != 0u;

    float *q_all = kv_only ? NULL : (float *)resolve_rw_va(a_base, desc->q_off);
    float *k_all = (float *)resolve_rw_va(a_base, desc->k_off);
    const float *v_all = (const float *)resolve_ro_va(a_base, desc->v_off);
    const float *gate_all = has_gate ? (const float *)resolve_ro_va(a_base, desc->gate_off) : NULL;
    float *out_all = kv_only ? NULL : (float *)resolve_rw_va(a_base, desc->out_off);
    const hexrex_tree_meta_t *tmeta =
        tree_mode ? (const hexrex_tree_meta_t *)resolve_ro_va(a_base, desc->tree_meta_off) : NULL;
    const float *q_norm_w = kv_only ? NULL : (const float *)resolve_ro_va(w_base, desc->q_norm_w_off);
    const float *k_norm_w = (const float *)resolve_ro_va(w_base, desc->k_norm_w_off);
    const float *inv_freq = (const float *)resolve_ro_va(w_base, desc->inv_freq_w_off);

    /* 1. Per-head QK RMSNorm + RoPE + KV cache write */
    for (uint32_t r = 0u; r < M; ++r) {
        const uint32_t pos = tree_mode ? tmeta->pos_ids[r] : (pos0 + r);
        if (!kv_only) {
            float *qr = q_all + (size_t)r * q_dim;
            for (uint32_t h = 0u; h < H; ++h) {
                float *qh = qr + (size_t)h * D;
                cpu_rmsnorm_rows(qh, qh, q_norm_w, 1u, D, desc->norm_eps, false);
                cpu_apply_rope(qh, inv_freq, pos, D, interleaved);
            }
        }
        float *kr = k_all + (size_t)r * kv_dim;
        const float *vr = v_all + (size_t)r * kv_dim;
        for (uint32_t kvh = 0u; kvh < KVH; ++kvh) {
            float *kh = kr + (size_t)kvh * D;
            const float *vh = vr + (size_t)kvh * D;
            cpu_rmsnorm_rows(kh, kh, k_norm_w, 1u, D, desc->norm_eps, false);
            cpu_apply_rope(kh, inv_freq, pos, D, interleaved);
            if (kv_f32) {
                float *kd = (float *)resolve_rw_va(a_base, desc->k_cache_off) + (size_t)pos * kv_dim + (size_t)kvh * D;
                float *vd = (float *)resolve_rw_va(a_base, desc->v_cache_off) + (size_t)pos * kv_dim + (size_t)kvh * D;
                memcpy(kd, kh, (size_t)D * sizeof(float));
                memcpy(vd, vh, (size_t)D * sizeof(float));
            } else {
                uint16_t *k_dst = tree_mode
                                      ? ((uint16_t *)resolve_rw_va(a_base, desc->tree_k_off) + (size_t)r * kv_dim)
                                      : ((uint16_t *)resolve_rw_va(a_base, desc->k_cache_off) + (size_t)pos * kv_dim);
                uint16_t *v_dst = tree_mode
                                      ? ((uint16_t *)resolve_rw_va(a_base, desc->tree_v_off) + (size_t)r * kv_dim)
                                      : ((uint16_t *)resolve_rw_va(a_base, desc->v_cache_off) + (size_t)pos * kv_dim);
                uint16_t *kd = k_dst + (size_t)kvh * D;
                uint16_t *vd = v_dst + (size_t)kvh * D;
                for (uint32_t d = 0u; d < D; ++d) {
                    kd[d] = hexrex_f32_to_fp16(kh[d]);
                    vd[d] = hexrex_f32_to_fp16(vh[d]);
                }
            }
        }
    }
    if (kv_only) return HEXREX_OK;

    /* 2. GQA Attention over committed KV (+ tree ancestors or bidir block) */
    const uint32_t max_keys = cur_pos + M + 64u;
    float stack_scores[4096];
    float *scores = (max_keys <= 4096u) ? stack_scores : (float *)malloc((size_t)max_keys * sizeof(float));
    if (!scores) return HEXREX_ERR_NOMEM;

    const uint16_t *kc16 = kv_f32 ? NULL : (const uint16_t *)resolve_ro_va(a_base, desc->k_cache_off);
    const uint16_t *vc16 = kv_f32 ? NULL : (const uint16_t *)resolve_ro_va(a_base, desc->v_cache_off);
    const float *kc32 = kv_f32 ? (const float *)resolve_ro_va(a_base, desc->k_cache_off) : NULL;
    const float *vc32 = kv_f32 ? (const float *)resolve_ro_va(a_base, desc->v_cache_off) : NULL;
    const uint16_t *tk16 = tree_mode ? (const uint16_t *)resolve_ro_va(a_base, desc->tree_k_off) : NULL;
    const uint16_t *tv16 = tree_mode ? (const uint16_t *)resolve_ro_va(a_base, desc->tree_v_off) : NULL;

    for (uint32_t r = 0u; r < M; ++r) {
        const uint32_t pos_r = tree_mode ? tmeta->pos_ids[r] : (pos0 + r);
        const uint32_t min_pos =
            (desc->sliding_win > 0u && pos_r >= desc->sliding_win) ? (pos_r - (desc->sliding_win - 1u)) : 0u;
        for (uint32_t h = 0u; h < H; ++h) {
            const uint32_t kvh = h / gqa;
            const float *qh = q_all + (size_t)r * q_dim + (size_t)h * D;
            float *oh = out_all + (size_t)r * q_dim + (size_t)h * D;
            const float gate = has_gate ? (1.0f / (1.0f + expf(-gate_all[(size_t)r * H + h]))) : 1.0f;

            float max_s = -1e30f;
            uint32_t n_keys = 0u;

            if (!tree_mode) {
                const uint32_t end_p = bidir ? (pos0 + M) : (pos_r + 1u);
                for (uint32_t p = min_pos; p < end_p; ++p) {
                    float dot = 0.0f;
                    if (kv_f32) {
                        const float *kp = kc32 + (size_t)p * kv_dim + (size_t)kvh * D;
                        for (uint32_t d = 0u; d < D; ++d) dot += qh[d] * kp[d];
                    } else {
                        const uint16_t *kp = kc16 + (size_t)p * kv_dim + (size_t)kvh * D;
                        for (uint32_t d = 0u; d < D; ++d) dot += qh[d] * hexrex_fp16_to_f32(kp[d]);
                    }
                    float s = dot * desc->attn_scale;
                    scores[n_keys++] = s;
                    if (s > max_s) max_s = s;
                }
                double sum_e = 0.0;
                for (uint32_t i = 0u; i < n_keys; ++i) {
                    float e = expf(scores[i] - max_s);
                    scores[i] = e;
                    sum_e += (double)e;
                }
                const float inv_sum = gate / (float)sum_e;
                memset(oh, 0, (size_t)D * sizeof(float));
                for (uint32_t i = 0u; i < n_keys; ++i) {
                    const float w = scores[i] * inv_sum;
                    if (kv_f32) {
                        const float *vp = vc32 + (size_t)(min_pos + i) * kv_dim + (size_t)kvh * D;
                        for (uint32_t d = 0u; d < D; ++d) oh[d] += w * vp[d];
                    } else {
                        const uint16_t *vp = vc16 + (size_t)(min_pos + i) * kv_dim + (size_t)kvh * D;
                        for (uint32_t d = 0u; d < D; ++d) oh[d] += w * hexrex_fp16_to_f32(vp[d]);
                    }
                }
            } else {
                int32_t anc_nodes[64];
                uint32_t num_anc = 0u;
                int32_t cur = (int32_t)r;
                while (cur >= 0 && num_anc < 64u) {
                    if (tmeta->pos_ids[cur] >= min_pos) anc_nodes[num_anc++] = cur;
                    cur = tmeta->parent_idx[cur];
                }
                for (uint32_t a = 0u; a < num_anc / 2u; ++a) {
                    int32_t tmp = anc_nodes[a];
                    anc_nodes[a] = anc_nodes[num_anc - 1u - a];
                    anc_nodes[num_anc - 1u - a] = tmp;
                }
                const uint32_t c_start = (min_pos < cur_pos) ? min_pos : cur_pos;
                const uint32_t c_cnt = cur_pos - c_start;
                for (uint32_t i = 0u; i < c_cnt; ++i) {
                    const uint16_t *kp = kc16 + (size_t)(c_start + i) * kv_dim + (size_t)kvh * D;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < D; ++d) dot += qh[d] * hexrex_fp16_to_f32(kp[d]);
                    float s = dot * desc->attn_scale;
                    scores[n_keys++] = s;
                    if (s > max_s) max_s = s;
                }
                for (uint32_t a = 0u; a < num_anc; ++a) {
                    const uint16_t *kp = tk16 + (size_t)anc_nodes[a] * kv_dim + (size_t)kvh * D;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < D; ++d) dot += qh[d] * hexrex_fp16_to_f32(kp[d]);
                    float s = dot * desc->attn_scale;
                    scores[n_keys++] = s;
                    if (s > max_s) max_s = s;
                }
                double sum_e = 0.0;
                for (uint32_t i = 0u; i < n_keys; ++i) {
                    float e = expf(scores[i] - max_s);
                    scores[i] = e;
                    sum_e += (double)e;
                }
                const float inv_sum = gate / (float)sum_e;
                memset(oh, 0, (size_t)D * sizeof(float));
                for (uint32_t i = 0u; i < c_cnt; ++i) {
                    const float w = scores[i] * inv_sum;
                    const uint16_t *vp = vc16 + (size_t)(c_start + i) * kv_dim + (size_t)kvh * D;
                    for (uint32_t d = 0u; d < D; ++d) oh[d] += w * hexrex_fp16_to_f32(vp[d]);
                }
                for (uint32_t a = 0u; a < num_anc; ++a) {
                    const float w = scores[c_cnt + a] * inv_sum;
                    const uint16_t *vp = tv16 + (size_t)anc_nodes[a] * kv_dim + (size_t)kvh * D;
                    for (uint32_t d = 0u; d < D; ++d) oh[d] += w * hexrex_fp16_to_f32(vp[d]);
                }
            }
        }
    }
    if (scores != stack_scores) free(scores);
    return HEXREX_OK;
}

static int cpu_gdn_step(const hexrex_gdn_desc_t *desc, const uint8_t *w_base, uint8_t *a_base, uint32_t M) {
    if (!desc || desc->key_heads == 0u || desc->val_heads == 0u || desc->head_dim == 0u || desc->head_dim > 256u ||
        desc->conv_k == 0u) {
        return HEXREX_ERR_INVALID;
    }
    const uint32_t D = desc->head_dim;
    const uint32_t key_dim = desc->key_heads * D;
    const uint32_t val_dim = desc->val_heads * D;
    const uint32_t qkv_dim = 2u * key_dim + val_dim;
    const uint32_t gqa = desc->val_heads / desc->key_heads;
    if (gqa == 0u) return HEXREX_ERR_INVALID;

    float *qkv_all = (float *)resolve_rw_va(a_base, desc->qkv_off);
    const float *z_all = (const float *)resolve_ro_va(a_base, desc->z_off);
    const float *ba_all = (const float *)resolve_ro_va(a_base, desc->ba_off);
    float *out_all = (float *)resolve_rw_va(a_base, desc->out_off);
    float *state_s = (float *)resolve_rw_va(a_base, desc->state_s_off);
    float *cstate = (float *)resolve_rw_va(a_base, desc->conv_st_off);
    const float *conv_w = (const float *)resolve_ro_va(w_base, desc->conv_w_off);
    const float *a_log = (const float *)resolve_ro_va(w_base, desc->a_log_w_off);
    const float *dt_bias = (const float *)resolve_ro_va(w_base, desc->dt_bias_w_off);
    const float *norm_w = (const float *)resolve_ro_va(w_base, desc->norm_w_off);

    const uint32_t ck = desc->conv_k;
    const uint32_t cs = ck - 1u;

    for (uint32_t m = 0u; m < M; ++m) {
        float *qkv = qkv_all + (size_t)m * qkv_dim;
        const float *z_row = z_all + (size_t)m * val_dim;
        const float *ba = ba_all + (size_t)m * (2u * desc->val_heads);
        float *out_row = out_all + (size_t)m * val_dim;

        for (uint32_t c = 0u; c < qkv_dim; ++c) {
            const float *wc = conv_w + (size_t)c * ck;
            float raw = qkv[c];
            float acc = raw * wc[cs];
            for (uint32_t t = 0u; t < cs; ++t) acc += cstate[(size_t)t * qkv_dim + c] * wc[t];
            for (uint32_t t = 0u; t + 1u < cs; ++t) {
                cstate[(size_t)t * qkv_dim + c] = cstate[(size_t)(t + 1u) * qkv_dim + c];
            }
            if (cs > 0u) cstate[(size_t)(cs - 1u) * qkv_dim + c] = raw;
            qkv[c] = lb_silu(acc);
        }

        float *q_all = qkv;
        float *k_all = qkv + key_dim;
        float *v_all = qkv + 2u * key_dim;

        for (uint32_t kh = 0u; kh < desc->key_heads; ++kh) {
            float *qh = q_all + (size_t)kh * D;
            float *k_vec = k_all + (size_t)kh * D;
            double sq = 0.0, sk = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                sq += (double)qh[d] * (double)qh[d];
                sk += (double)k_vec[d] * (double)k_vec[d];
            }
            float iq = desc->q_scale / sqrtf((float)sq + 1e-6f);
            float ik = 1.0f / sqrtf((float)sk + 1e-6f);
            for (uint32_t d = 0u; d < D; ++d) {
                qh[d] *= iq;
                k_vec[d] *= ik;
            }
        }

        for (uint32_t vh = 0u; vh < desc->val_heads; ++vh) {
            const uint32_t kh = vh / gqa;
            const float *qh = q_all + (size_t)kh * D;
            const float *k_vec = k_all + (size_t)kh * D;
            const float *v_vec = v_all + (size_t)vh * D;
            const float *z_vec = z_row + (size_t)vh * D;
            float *o_vec = out_row + (size_t)vh * D;

            float beta = 1.0f / (1.0f + expf(-ba[vh]));
            float a_in = ba[desc->val_heads + vh] + dt_bias[vh];
            float softplus = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
            float decay = expf(-expf(a_log[vh]) * softplus);

            float *Sh = state_s + (size_t)vh * D * D;
            float pred[256];
            for (uint32_t j = 0u; j < D; ++j) pred[j] = 0.0f;
            for (uint32_t i = 0u; i < D; ++i) {
                float *row = Sh + (size_t)i * D;
                const float ki = k_vec[i];
                for (uint32_t j = 0u; j < D; ++j) {
                    float sv = row[j] * decay;
                    row[j] = sv;
                    pred[j] += sv * ki;
                }
            }
            float delta[256];
            for (uint32_t j = 0u; j < D; ++j) {
                delta[j] = beta * (v_vec[j] - pred[j]);
                o_vec[j] = 0.0f;
            }
            for (uint32_t i = 0u; i < D; ++i) {
                float *row = Sh + (size_t)i * D;
                const float ki = k_vec[i];
                const float qi = qh[i];
                for (uint32_t j = 0u; j < D; ++j) {
                    float sv = row[j] + ki * delta[j];
                    row[j] = sv;
                    o_vec[j] += sv * qi;
                }
            }
            cpu_rmsnorm_rows(o_vec, o_vec, norm_w, 1u, D, desc->norm_eps, false);
            for (uint32_t j = 0u; j < D; ++j) o_vec[j] *= lb_silu(z_vec[j]);
        }
    }
    return HEXREX_OK;
}

static int cpu_moe_fused_expert(const float *x_in, const void *w_gate, const void *w_up, const void *w_down,
                                float router_weight, float *y_accum, uint32_t H, uint32_t I, uint32_t flags) {
    if (H == 0u || I == 0u) return HEXREX_ERR_INVALID;
    if ((flags & HEXREX_FLAG_WGT_F32) == 0u && ((H & 31u) != 0u || (I & 31u) != 0u)) return HEXREX_ERR_INVALID;
    float stack_h1[2048], stack_h3[2048], stack_y[4096];
    float *h1 = (I <= 2048u) ? stack_h1 : (float *)malloc((size_t)I * sizeof(float));
    float *h3 = (I <= 2048u) ? stack_h3 : (float *)malloc((size_t)I * sizeof(float));
    float *y = (H <= 4096u) ? stack_y : (float *)malloc((size_t)H * sizeof(float));
    if (!h1 || !h3 || !y) {
        if (h1 != stack_h1) free(h1);
        if (h3 != stack_h3) free(h3);
        if (y != stack_y) free(y);
        return HEXREX_ERR_NOMEM;
    }
    memset(h1, 0, (size_t)I * sizeof(float));
    memset(h3, 0, (size_t)I * sizeof(float));
    memset(y, 0, (size_t)H * sizeof(float));

    if ((flags & HEXREX_FLAG_WGT_F32) != 0u) {
        cpu_linear_f32(x_in, (const float *)w_gate, h1, 1u, I, H);
        cpu_linear_f32(x_in, (const float *)w_up, h3, 1u, I, H);
        for (uint32_t i = 0u; i < I; ++i) h1[i] = lb_silu(h1[i]) * h3[i];
        cpu_linear_f32(h1, (const float *)w_down, y, 1u, H, I);
    } else if ((flags & HEXREX_FLAG_WGT_HX2) != 0u) {
        cpu_matmul_hx2_generic(x_in, (const hx2_v81_tile_t *)w_gate, h1, 1u, I, H);
        cpu_matmul_hx2_generic(x_in, (const hx2_v81_tile_t *)w_up, h3, 1u, I, H);
        for (uint32_t i = 0u; i < I; ++i) h1[i] = lb_silu(h1[i]) * h3[i];
        cpu_matmul_hx2_generic(h1, (const hx2_v81_tile_t *)w_down, y, 1u, H, I);
    } else {
        cpu_matmul_hx4_generic(x_in, true, (const hx4_v81_tile_t *)w_gate, h1, 1u, I, H);
        cpu_matmul_hx4_generic(x_in, true, (const hx4_v81_tile_t *)w_up, h3, 1u, I, H);
        for (uint32_t i = 0u; i < I; ++i) h1[i] = lb_silu(h1[i]) * h3[i];
        cpu_matmul_hx4_generic(h1, true, (const hx4_v81_tile_t *)w_down, y, 1u, H, I);
    }

    if ((flags & HEXREX_FLAG_ZERO_ACCUM) != 0u) {
        for (uint32_t d = 0u; d < H; ++d) y_accum[d] = router_weight * y[d];
    } else {
        for (uint32_t d = 0u; d < H; ++d) y_accum[d] += router_weight * y[d];
    }

    if (h1 != stack_h1) free(h1);
    if (h3 != stack_h3) free(h3);
    if (y != stack_y) free(y);
    return HEXREX_OK;
}

static void cpu_gdn_hmx_chunk32(const uint16_t *q_fp16, const uint16_t *k_fp16, const uint16_t *v_fp16,
                                const float *decay_g, const float *beta, float *state_f32, float *out_f32) {
    for (uint32_t t = 0u; t < 32u; ++t) {
        float q[128], k[128], v[128], pred[128], delta[128], out[128];
        for (uint32_t d = 0u; d < 128u; ++d) {
            q[d] = hexrex_fp16_to_f32(q_fp16[t * 128u + d]);
            k[d] = hexrex_fp16_to_f32(k_fp16[t * 128u + d]);
            v[d] = hexrex_fp16_to_f32(v_fp16[t * 128u + d]);
            pred[d] = 0.0f;
            out[d] = 0.0f;
        }
        for (uint32_t dk = 0u; dk < 128u; ++dk) {
            float *srow = state_f32 + dk * 128u;
            for (uint32_t dv = 0u; dv < 128u; ++dv) {
                srow[dv] *= decay_g[t];
                pred[dv] += srow[dv] * k[dk];
            }
        }
        for (uint32_t dv = 0u; dv < 128u; ++dv) delta[dv] = beta[t] * (v[dv] - pred[dv]);
        for (uint32_t dk = 0u; dk < 128u; ++dk) {
            float *srow = state_f32 + dk * 128u;
            for (uint32_t dv = 0u; dv < 128u; ++dv) {
                srow[dv] += k[dk] * delta[dv];
                out[dv] += srow[dv] * q[dk];
            }
        }
        memcpy(out_f32 + t * 128u, out, 128u * sizeof(float));
    }
}

static void cpu_commit_tree(const hexrex_commit_tree_desc_t *desc, uint8_t *a_base, uint32_t num_accept,
                            uint32_t cur_pos) {
    const uint32_t dim = desc->conv_dim;
    for (uint32_t i = 0u; i < desc->num_conv_layers; ++i) {
        float *cstate = (float *)resolve_rw_va(a_base, desc->conv_state_off[i]);
        const float *tbx = (const float *)resolve_ro_va(a_base, desc->tree_bx_off[i]);
        if (num_accept >= 6u) {
            for (uint32_t k = 0u; k < 6u; ++k) {
                uint32_t node = desc->accepted_nodes[num_accept - 6u + k];
                memcpy(cstate + (size_t)k * dim, tbx + (size_t)node * dim, (size_t)dim * sizeof(float));
            }
        } else {
            uint32_t keep = 6u - num_accept;
            memmove(cstate, cstate + (size_t)num_accept * dim, (size_t)keep * dim * sizeof(float));
            for (uint32_t k = 0u; k < num_accept; ++k) {
                uint32_t node = desc->accepted_nodes[k];
                memcpy(cstate + (size_t)(keep + k) * dim, tbx + (size_t)node * dim, (size_t)dim * sizeof(float));
            }
        }
    }
    const size_t kv_bytes = desc->kv_row_bytes;
    for (uint32_t i = 0u; i < desc->num_attn_layers; ++i) {
        uint8_t *kc = (uint8_t *)resolve_rw_va(a_base, desc->k_cache_off[i]);
        uint8_t *vc = (uint8_t *)resolve_rw_va(a_base, desc->v_cache_off[i]);
        const uint8_t *tk = (const uint8_t *)resolve_ro_va(a_base, desc->tree_k_off[i]);
        const uint8_t *tv = (const uint8_t *)resolve_ro_va(a_base, desc->tree_v_off[i]);
        for (uint32_t k = 0u; k < num_accept; ++k) {
            uint32_t node = desc->accepted_nodes[k];
            uint32_t dst_pos = cur_pos + k;
            memcpy(kc + (size_t)dst_pos * kv_bytes, tk + (size_t)node * kv_bytes, kv_bytes);
            memcpy(vc + (size_t)dst_pos * kv_bytes, tv + (size_t)node * kv_bytes, kv_bytes);
        }
    }
}

static void *loopback_worker_fn(void *arg) {
    hexrex_dsp_session_t *sess = (hexrex_dsp_session_t *)arg;
    hexrex_ring_shm_t *shm = sess->ring_shm;
    hexrex_arena_slot_t worker_arenas[HEXREX_MAX_ARENAS];
    memset(worker_arenas, 0, sizeof(worker_arenas));

    atomic_store_explicit(&shm->dsp_ready, 1u, memory_order_release);

    while (atomic_load_explicit(&shm->shutdown, memory_order_acquire) == 0u) {
        hexrex_cmd_t cmd;
        if (!hexrex_ring_sq_pop(shm, &cmd)) {
            struct timespec ts = {0, 10000}; /* 10 us yield on host */
            nanosleep(&ts, NULL);
            continue;
        }
        if (cmd.opcode == HEXREX_OP_SHUTDOWN) break;

        hexrex_cpl_t cpl;
        memset(&cpl, 0, sizeof(cpl));
        cpl.seq = cmd.seq;
        double t0 = hexrex_now_sec();

        if (cmd.opcode == HEXREX_OP_BIND_ARENA) {
            if (cmd.aux0 < HEXREX_MAX_ARENAS) {
                worker_arenas[cmd.aux0] = sess->pending_bind;
                worker_arenas[cmd.aux0].bound = true;
                cpl.status = HEXREX_OK;
            } else {
                cpl.status = HEXREX_ERR_INVALID;
            }
        } else if (cmd.opcode == HEXREX_OP_UNBIND_ARENA) {
            if (cmd.aux0 < HEXREX_MAX_ARENAS) {
                memset(&worker_arenas[cmd.aux0], 0, sizeof(worker_arenas[cmd.aux0]));
                cpl.status = HEXREX_OK;
            } else {
                cpl.status = HEXREX_ERR_INVALID;
            }
        } else {
            const uint32_t a_slot = HEXREX_CMD_ACTS_SLOT(cmd.flags);
            const uint32_t w_slot = HEXREX_CMD_WGT_SLOT(cmd.flags);
            uint8_t *a_base = worker_arenas[a_slot].bound ? worker_arenas[a_slot].acts_base : NULL;
            const uint8_t *w_base = (cmd.flags & HEXREX_FLAG_WEIGHTS_IN_ACTS)
                                        ? a_base
                                        : (worker_arenas[w_slot].bound ? worker_arenas[w_slot].weights_base : NULL);

            switch (cmd.opcode) {
            case HEXREX_OP_NOP:
                cpl.status = HEXREX_OK;
                break;
            case HEXREX_OP_MATMUL_FP16_HMX:
                cpu_matmul_fp16((const uint16_t *)resolve_ro_va(a_base, cmd.a_va),
                                (const uint16_t *)resolve_ro_va(w_base, cmd.b_va),
                                (uint16_t *)resolve_rw_va(a_base, cmd.c_va), cmd.m, cmd.n, cmd.k);
                cpl.status = HEXREX_OK;
                break;
            case HEXREX_OP_MATMUL_W4A8:
                cpl.status = hexrex_w4a8_ref((const float *)resolve_ro_va(a_base, cmd.a_va),
                                             (const hexrex_w4a8_t *)resolve_ro_va(w_base, cmd.b_va),
                                             (float *)resolve_rw_va(a_base, cmd.c_va), cmd.m, cmd.n, cmd.k);
                break;
            case HEXREX_OP_MATMUL_HX4_HMX:
            case HEXREX_OP_GEMV_HX4_HVX:
            case HEXREX_OP_MATMUL_W8A8_HMX:
                cpu_matmul_hx4_generic(resolve_ro_va(a_base, cmd.a_va),
                                       (cmd.opcode == HEXREX_OP_MATMUL_W8A8_HMX) ||
                                           ((cmd.flags & HEXREX_FLAG_ACT_F32) != 0u),
                                       (const hx4_v81_tile_t *)resolve_ro_va(w_base, cmd.b_va),
                                       (float *)resolve_rw_va(a_base, cmd.c_va), cmd.m, cmd.n, cmd.k);
                cpl.status = HEXREX_OK;
                break;
            case HEXREX_OP_RMSNORM_HVX: {
                uint32_t rows = (cmd.m > 0u) ? cmd.m : 1u;
                cpu_rmsnorm_rows((float *)resolve_rw_va(a_base, cmd.c_va),
                                 (const float *)resolve_ro_va(a_base, cmd.a_va),
                                 (const float *)resolve_ro_va(w_base, cmd.b_va), rows, cmd.k, cmd.fparam0,
                                 (cmd.flags & HEXREX_FLAG_FUSE_RESIDUAL) != 0u);
                cpl.status = HEXREX_OK;
                break;
            }
            case HEXREX_OP_SHORTCONV7_HVX: {
                uint32_t rows = (cmd.m > 0u) ? cmd.m : 1u;
                if (cmd.flags & HEXREX_FLAG_RESET_CONV7)
                    memset(resolve_rw_va(a_base, cmd.d_va), 0, (size_t)6u * cmd.k * sizeof(float));
                if ((cmd.flags & HEXREX_FLAG_TREE_VERIFY) != 0u) {
                    const hexrex_tree_meta_t *tm = (const hexrex_tree_meta_t *)resolve_ro_va(a_base, cmd.aux0);
                    cpu_shortconv7_tree(
                        (float *)resolve_rw_va(a_base, cmd.c_va), (const float *)resolve_ro_va(a_base, cmd.a_va),
                        (const float *)resolve_ro_va(w_base, cmd.b_va), (const float *)resolve_ro_va(a_base, cmd.d_va),
                        (float *)resolve_rw_va(a_base, cmd.e_va), tm->parent_idx, rows, cmd.k);
                } else {
                    cpu_shortconv7_rows((float *)resolve_rw_va(a_base, cmd.c_va),
                                        (const float *)resolve_ro_va(a_base, cmd.a_va),
                                        (const float *)resolve_ro_va(w_base, cmd.b_va),
                                        (float *)resolve_rw_va(a_base, cmd.d_va), rows, cmd.k);
                }
                cpl.status = HEXREX_OK;
                break;
            }
            case HEXREX_OP_MOE_VTCM_FUSED:
                cpl.status = cpu_moe_fused_expert((const float *)resolve_ro_va(a_base, cmd.a_va),
                                                  resolve_ro_va(w_base, cmd.b_va), resolve_ro_va(w_base, cmd.d_va),
                                                  resolve_ro_va(w_base, cmd.e_va), cmd.fparam0,
                                                  (float *)resolve_rw_va(a_base, cmd.c_va), cmd.k, cmd.n, cmd.flags);
                break;
            case HEXREX_OP_GDN_HMX_CHUNK:
                cpu_gdn_hmx_chunk32((const uint16_t *)resolve_ro_va(a_base, cmd.a_va),
                                    (const uint16_t *)resolve_ro_va(a_base, cmd.b_va),
                                    (const uint16_t *)resolve_ro_va(a_base, cmd.d_va),
                                    (const float *)resolve_ro_va(a_base, cmd.e_va),
                                    (const float *)resolve_ro_va(a_base, cmd.e_va + 32u * sizeof(float)),
                                    (float *)resolve_rw_va(a_base, cmd.c_va),
                                    (float *)resolve_rw_va(a_base, cmd.c_va + 128u * 128u * sizeof(float)));
                cpl.status = HEXREX_OK;
                break;
            case HEXREX_OP_SWIGLU_HVX: {
                uint32_t total = ((cmd.m > 0u) ? cmd.m : 1u) * cmd.k;
                const float *g = (const float *)resolve_ro_va(a_base, cmd.a_va);
                const float *u = (const float *)resolve_ro_va(a_base, cmd.b_va);
                float *out = (float *)resolve_rw_va(a_base, cmd.c_va);
                for (uint32_t i = 0u; i < total; ++i) out[i] = lb_silu(g[i]) * u[i];
                cpl.status = HEXREX_OK;
                break;
            }
            case HEXREX_OP_RESIDUAL_ADD_HVX: {
                uint32_t total = ((cmd.m > 0u) ? cmd.m : 1u) * cmd.k;
                const float *src = (const float *)resolve_ro_va(a_base, cmd.a_va);
                float *dst = (float *)resolve_rw_va(a_base, cmd.c_va);
                if ((cmd.flags & HEXREX_FLAG_SCALE_ADD) != 0u) {
                    const float sc = cmd.fparam0;
                    for (uint32_t i = 0u; i < total; ++i) dst[i] += sc * src[i];
                } else {
                    for (uint32_t i = 0u; i < total; ++i) dst[i] += src[i];
                }
                cpl.status = HEXREX_OK;
                break;
            }
            case HEXREX_OP_LINEAR_F16_HVX: {
                const float *x = (const float *)resolve_ro_va(a_base, cmd.a_va);
                const uint16_t *w = (const uint16_t *)resolve_ro_va(w_base, cmd.b_va);
                float *y = (float *)resolve_rw_va(a_base, cmd.c_va);
                const uint32_t K = cmd.k;
                if (K == 0u) {
                    cpl.status = HEXREX_OK;
                    break;
                }
                float stack_w[4096] = {0};
                float *w_tmp = (K <= 4096u) ? stack_w : (float *)calloc((size_t)K, sizeof(float));
                if (!w_tmp) {
                    cpl.status = HEXREX_ERR_NOMEM;
                    break;
                }
                for (uint32_t n = 0u; n < cmd.n; ++n) {
                    lb_unpack_f16_row(w_tmp, w + (size_t)n * K, K);
                    for (uint32_t m = 0u; m < cmd.m; ++m) {
                        y[(size_t)m * cmd.n + n] = lb_dot_f32(x + (size_t)m * K, w_tmp, K);
                    }
                }
                if (w_tmp != stack_w) free(w_tmp);
                cpl.status = HEXREX_OK;
                break;
            }
            case HEXREX_OP_LINEAR_F32_HVX:
                cpu_linear_f32((const float *)resolve_ro_va(a_base, cmd.a_va),
                               (const float *)resolve_ro_va(w_base, cmd.b_va), (float *)resolve_rw_va(a_base, cmd.c_va),
                               cmd.m, cmd.n, cmd.k);
                cpl.status = HEXREX_OK;
                break;
            case HEXREX_OP_GQA_ATTN_HVX: {
                const hexrex_gqa_desc_t *desc = (const hexrex_gqa_desc_t *)resolve_ro_va(a_base, cmd.a_va);
                cpl.status = cpu_gqa_attn(desc, w_base, a_base, cmd.m, cmd.aux0, cmd.aux1, cmd.flags);
                break;
            }
            case HEXREX_OP_DCONV2_HVX:
                cpu_dconv2_block(
                    (const float *)resolve_ro_va(a_base, cmd.a_va), (const float *)resolve_ro_va(a_base, cmd.d_va),
                    (const float *)resolve_ro_va(w_base, cmd.b_va), (float *)resolve_rw_va(a_base, cmd.c_va), cmd.m,
                    cmd.k, cmd.aux0 ? cmd.aux0 : 16u, (cmd.flags & HEXREX_FLAG_FUSE_RESIDUAL) != 0u);
                cpl.status = HEXREX_OK;
                break;
            case HEXREX_OP_GDN_STEP_HVX: {
                const hexrex_gdn_desc_t *desc = (const hexrex_gdn_desc_t *)resolve_ro_va(a_base, cmd.a_va);
                cpl.status = cpu_gdn_step(desc, w_base, a_base, (cmd.m > 0u) ? cmd.m : 1u);
                break;
            }
            case HEXREX_OP_COPY_HVX: {
                const uint32_t rows = (cmd.m > 0u) ? cmd.m : 1u;
                const uint32_t row_bytes = cmd.k;
                const uint32_t src_stride = cmd.aux0 ? cmd.aux0 : row_bytes;
                const uint32_t dst_stride = cmd.aux1 ? cmd.aux1 : row_bytes;
                const uint8_t *src = (const uint8_t *)resolve_ro_va(a_base, cmd.a_va);
                uint8_t *dst = (uint8_t *)resolve_rw_va(a_base, cmd.c_va);
                for (uint32_t r = 0u; r < rows; ++r) {
                    memcpy(dst + (size_t)r * dst_stride, src + (size_t)r * src_stride, row_bytes);
                }
                cpl.status = HEXREX_OK;
                break;
            }
            case HEXREX_OP_COMMIT_TREE_HVX: {
                const hexrex_commit_tree_desc_t *desc =
                    (const hexrex_commit_tree_desc_t *)resolve_ro_va(a_base, cmd.a_va);
                cpu_commit_tree(desc, a_base, cmd.m, cmd.aux0);
                cpl.status = HEXREX_OK;
                break;
            }
            case HEXREX_OP_LM_HEAD_TOPK_HVX: {
                void *d_out = (cmd.flags & (HEXREX_FLAG_LM_DUAL_OUT | HEXREX_FLAG_LM_OUT_LSE))
                                  ? resolve_rw_va(a_base, cmd.d_va)
                                  : NULL;
                cpl.status =
                    cpu_lm_head_topk((const float *)resolve_ro_va(a_base, cmd.a_va), resolve_ro_va(w_base, cmd.b_va),
                                     resolve_rw_va(a_base, cmd.c_va), d_out, cmd.m, cmd.n, cmd.k, cmd.aux0, cmd.flags);
                break;
            }
            case HEXREX_OP_MATMUL_HX2_HMX:
                cpu_matmul_hx2_generic((const float *)resolve_ro_va(a_base, cmd.a_va),
                                       (const hx2_v81_tile_t *)resolve_ro_va(w_base, cmd.b_va),
                                       (float *)resolve_rw_va(a_base, cmd.c_va), cmd.m, cmd.n, cmd.k);
                cpl.status = HEXREX_OK;
                break;
            case HEXREX_OP_MHC_HVX: {
                float *streams = (float *)resolve_rw_va(a_base, cmd.a_va);
                const float *coeffs = (const float *)resolve_ro_va(a_base, cmd.b_va);
                float *oy = (float *)resolve_rw_va(a_base, cmd.c_va);
                const uint32_t M = cmd.m, S = cmd.aux1, H = cmd.k;
                if (cmd.aux0 == 0u) {
                    for (uint32_t r = 0u; r < M; ++r) {
                        const float *sr = streams + (size_t)r * S * H;
                        float *u = oy + (size_t)r * H;
                        for (uint32_t d = 0u; d < H; ++d) {
                            float acc = 0.0f;
                            for (uint32_t s = 0u; s < S; ++s) acc += coeffs[s] * sr[(size_t)s * H + d];
                            u[d] = acc;
                        }
                    }
                } else {
                    float *tmp = (float *)resolve_rw_va(a_base, cmd.d_va);
                    const float *h_post = coeffs;
                    const float *h_res = coeffs + S;
                    for (uint32_t r = 0u; r < M; ++r) {
                        float *sr = streams + (size_t)r * S * H;
                        const float *yr = oy + (size_t)r * H;
                        for (uint32_t i = 0u; i < S; ++i) {
                            float *dst = tmp + (size_t)i * H;
                            for (uint32_t d = 0u; d < H; ++d) {
                                float acc = h_post[i] * yr[d];
                                for (uint32_t j = 0u; j < S; ++j) acc += h_res[i * S + j] * sr[(size_t)j * H + d];
                                dst[d] = acc;
                            }
                        }
                        memcpy(sr, tmp, (size_t)S * H * sizeof(float));
                    }
                }
                cpl.status = HEXREX_OK;
                break;
            }
            case HEXREX_OP_ENGRAM_GATE_HVX: {
                const float *nr = (const float *)resolve_ro_va(a_base, cmd.a_va);
                const float *kr = (const float *)resolve_ro_va(a_base, cmd.b_va);
                const float *vr = (const float *)resolve_ro_va(a_base, cmd.d_va);
                float *ur = (float *)resolve_rw_va(a_base, cmd.c_va);
                const uint32_t M = cmd.m, H = cmd.k;
                for (uint32_t r = 0u; r < M; ++r) {
                    float dot = lb_dot_f32(nr + (size_t)r * H, kr + (size_t)r * H, H);
                    float alpha = 1.0f / (1.0f + expf(-(dot * cmd.fparam0)));
                    const float *vrow = vr + (size_t)r * H;
                    float *urow = ur + (size_t)r * H;
                    for (uint32_t d = 0u; d < H; ++d) urow[d] += alpha * vrow[d];
                }
                cpl.status = HEXREX_OK;
                break;
            }
            case HEXREX_OP_MOE_BATCH_HMX: {
                const hexrex_moe_batch_desc_t *desc = (const hexrex_moe_batch_desc_t *)resolve_ro_va(a_base, cmd.a_va);
                const float *x_all = (const float *)resolve_ro_va(a_base, desc->x_all_off);
                float *y_all = (float *)resolve_rw_va(a_base, desc->y_all_off);
                const void *wg = resolve_ro_va(w_base, desc->w_gate_off);
                const void *wu = resolve_ro_va(w_base, desc->w_up_off);
                const void *wd = resolve_ro_va(w_base, desc->w_down_off);
                int brc = HEXREX_OK;
                for (uint32_t r = 0u; r < desc->count && brc == HEXREX_OK; ++r) {
                    uint32_t rf = cmd.flags & ~HEXREX_FLAG_ZERO_ACCUM;
                    if ((desc->zero_mask >> r) & 1u) rf |= HEXREX_FLAG_ZERO_ACCUM;
                    brc = cpu_moe_fused_expert(x_all + (size_t)desc->tok_idx[r] * desc->h_dim, wg, wu, wd,
                                               desc->weights[r], y_all + (size_t)desc->tok_idx[r] * desc->h_dim,
                                               desc->h_dim, desc->i_dim, rf);
                }
                cpl.status = brc;
                break;
            }
            default:
                cpl.status = HEXREX_ERR_UNSUPP;
                break;
            }
        }

        double dt = hexrex_now_sec() - t0;
        cpl.pcycles = (uint64_t)(dt * 2.112e9);
        cpl.vtcm_used = HEXREX_VTCM_BYTES;
        while (!hexrex_ring_cq_push(shm, &cpl)) {
            if (atomic_load_explicit(&shm->shutdown, memory_order_acquire) != 0u) return NULL;
            struct timespec ts = {0, 10000};
            nanosleep(&ts, NULL);
        }
    }
    return NULL;
}

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
static void *cdsp_ring_host_thread(void *arg) {
    hexrex_dsp_session_t *s = (hexrex_dsp_session_t *)arg;
    int rc = hexrex_dsp_run_ring_worker((remote_handle64)s->remote_h, s->ring_fd, (uint32_t)sizeof(hexrex_ring_shm_t),
                                        s->init_weights_fd, s->init_weights_bytes, s->init_acts_fd, s->init_acts_bytes);
    atomic_store_explicit(&s->cdsp_rpc_err, rc, memory_order_release);
    atomic_store_explicit(&s->ring_worker_exited, 1, memory_order_release);
    return NULL;
}

static bool cdsp_mmap_fd(int fd, void *addr, uint64_t bytes) {
    if (fd < 0 || !addr || bytes == 0u) return false;
    int rc = fastrpc_mmap(CDSP_DOMAIN_ID, fd, addr, 0, (size_t)bytes, FASTRPC_MAP_FD);
    if (rc != 0) {
        fprintf(stderr, "[FASTRPC] fastrpc_mmap(fd=%d, %llu B) failed: rc=0x%x\n", fd, (unsigned long long)bytes, rc);
        return false;
    }
    return true;
}

static void cdsp_munmap_fd(int fd, void *addr, uint64_t bytes) {
    if (fd >= 0 && addr && bytes > 0u) {
        (void)fastrpc_munmap(CDSP_DOMAIN_ID, fd, addr, (size_t)bytes);
    }
}
#endif

int hexrex_sess_open(hexrex_dsp_session_t **out_sess, bool force_cpu) {
    if (!out_sess) return HEXREX_ERR_INVALID;
    hexrex_dsp_session_t *s = (hexrex_dsp_session_t *)calloc(1, sizeof(*s));
    if (!s) return HEXREX_ERR_NOMEM;
    const char *profile = getenv("HEXREX_PROFILE");
    s->profile = profile && !strcmp(profile, "1");
    s->ring_fd = -1;
    s->init_weights_fd = -1;
    s->init_acts_fd = -1;
    for (uint32_t i = 0u; i < HEXREX_MAX_ARENAS; ++i) {
        s->arenas[i].weights_fd = -1;
        s->arenas[i].acts_fd = -1;
    }

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (!force_cpu) {
        /* 1. Request Unsigned PD on CDSP (domain 3) BEFORE opening handle64!
         *    Works on unrooted Snapdragon 8 Elite / 8 Elite Gen 5 Samsung devices. */
        struct remote_rpc_control_unsigned_module data;
        data.domain = CDSP_DOMAIN_ID;
        data.enable = 1;
        int rc_ctrl = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&data, sizeof(data));
        if (rc_ctrl != 0) {
            fprintf(stderr, "[FASTRPC] Warning: remote_session_control(UNSIGNED_MODULE) rc=0x%x\n", rc_ctrl);
        }

        const char *uri = hexrex_dsp_URI "&_dom=cdsp";
        remote_handle64 h = 0;
        int rc = hexrex_dsp_open(uri, &h);
        if (rc == 0) {
            s->use_cdsp = true;
            s->remote_h = (uint64_t)h;
            uint32_t words[8] = {0};
            if (hexrex_dsp_query_hw(h, words, 8) == 0) {
                s->hw.dsp_arch = words[0];
                s->hw.max_hw_threads = words[1];
                s->hw.hvx_units = words[2];
                s->hw.vtcm_total_bytes = words[3];
                s->hw.vtcm_avail_bytes = words[4];
                s->hw.hmx_available = words[5];
                s->hw.unsigned_pd = words[6];
                s->hw.turbo_voted = words[7];
            }
            *out_sess = s;
            return HEXREX_OK;
        }
        fprintf(stderr, "[FASTRPC] CDSP open failed (rc=0x%x); falling back to host loopback.\n", rc);
    }
#else
    (void)force_cpu;
#endif

    /* Host POSIX loopback session using the exact same lock-free C11 SPSC ring */
    s->use_cdsp = false;
    s->hw.dsp_arch = 0x00u; /* Host CPU loopback */
    s->hw.max_hw_threads = 4u;
    s->hw.hvx_units = 0u;
    s->hw.vtcm_total_bytes = HEXREX_VTCM_BYTES;
    s->hw.vtcm_avail_bytes = HEXREX_VTCM_BYTES;
    s->hw.hmx_available = 0u;
    s->hw.unsigned_pd = 0u;
    s->hw.turbo_voted = 0u;

    if (posix_memalign((void **)&s->ring_shm, 128, sizeof(hexrex_ring_shm_t)) != 0) {
        free(s);
        return HEXREX_ERR_NOMEM;
    }
    hexrex_ring_init(s->ring_shm);
    if (pthread_create(&s->loopback_tid, NULL, loopback_worker_fn, s) == 0) {
        s->loopback_running = true;
        while (atomic_load_explicit(&s->ring_shm->dsp_ready, memory_order_acquire) == 0u) {}
    }

    *out_sess = s;
    return HEXREX_OK;
}

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
static void cdsp_stop_ring_worker(hexrex_dsp_session_t *sess) {
    if (sess->cdsp_ring_running && sess->ring_shm) {
        atomic_store_explicit(&sess->ring_shm->shutdown, 1u, memory_order_release);
        hexrex_cmd_t stop_cmd;
        memset(&stop_cmd, 0, sizeof(stop_cmd));
        stop_cmd.opcode = HEXREX_OP_SHUTDOWN;
        (void)hexrex_ring_sq_push(sess->ring_shm, &stop_cmd);
        pthread_join(sess->cdsp_ring_tid, NULL);
        sess->cdsp_ring_running = false;
    }
    if (sess->use_cdsp && sess->ring_shm) {
        if (sess->ring_mapped) {
            cdsp_munmap_fd(sess->ring_fd, sess->ring_shm, sizeof(hexrex_ring_shm_t));
            sess->ring_mapped = false;
        }
        hexrex_sess_free_shared(sess, sess->ring_shm, sizeof(hexrex_ring_shm_t));
        sess->ring_shm = NULL;
        sess->ring_fd = -1;
    }
}
#endif

void hexrex_sess_unbind_arena(hexrex_dsp_session_t *sess, uint32_t slot) {
    if (!sess || slot >= HEXREX_MAX_ARENAS) return;
    hexrex_arena_slot_t *a = &sess->arenas[slot];
    if (!a->bound) return;

    if (sess->ring_shm && (sess->loopback_running || sess->cdsp_ring_running)) {
        hexrex_cmd_t cmd;
        hexrex_cpl_t cpl;
        memset(&cmd, 0, sizeof(cmd));
        memset(&cpl, 0, sizeof(cpl));
        cmd.opcode = HEXREX_OP_UNBIND_ARENA;
        cmd.aux0 = slot;
        (void)hexrex_sess_ring_exec(sess, &cmd, &cpl);
    }

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        if (a->weights_mapped) cdsp_munmap_fd(a->weights_fd, (void *)(uintptr_t)a->weights_base, a->weights_bytes);
        if (a->acts_mapped) cdsp_munmap_fd(a->acts_fd, a->acts_base, a->acts_bytes);
    }
#endif

    memset(a, 0, sizeof(*a));
    a->weights_fd = -1;
    a->acts_fd = -1;

    uint32_t mask = atomic_load_explicit(&sess->bound_mask, memory_order_relaxed) & ~(1u << slot);
    atomic_store_explicit(&sess->bound_mask, mask, memory_order_release);

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp && mask == 0u) {
        cdsp_stop_ring_worker(sess);
    }
#endif
}

int hexrex_sess_bind_arena(hexrex_dsp_session_t *sess, uint32_t slot, const void *weights_base, int weights_fd,
                           uint64_t weights_bytes, void *acts_base, int acts_fd, uint64_t acts_bytes) {
    if (!sess || slot >= HEXREX_MAX_ARENAS || (!weights_base && !acts_base)) return HEXREX_ERR_INVALID;
    hexrex_sess_unbind_arena(sess, slot);

    hexrex_arena_slot_t info;
    memset(&info, 0, sizeof(info));
    info.bound = true;
    info.weights_base = (const uint8_t *)weights_base;
    info.acts_base = (uint8_t *)acts_base;
    info.weights_fd = weights_base ? weights_fd : -1;
    info.acts_fd = acts_base ? acts_fd : -1;
    info.weights_bytes = weights_base ? weights_bytes : 0u;
    info.acts_bytes = acts_base ? acts_bytes : 0u;

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        if ((weights_base && weights_fd < 0) || (acts_base && acts_fd < 0)) return HEXREX_ERR_INVALID;
        if (weights_base) {
            hexrex_sess_sync_dmabuf(sess, weights_fd, true);
            if (!cdsp_mmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes)) return HEXREX_ERR_DSP_RPC;
            info.weights_mapped = true;
        }
        if (acts_base) {
            if (!cdsp_mmap_fd(acts_fd, acts_base, acts_bytes)) {
                if (info.weights_mapped) cdsp_munmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes);
                return HEXREX_ERR_DSP_RPC;
            }
            info.acts_mapped = true;
        }

        bool started_now = false;
        if (!sess->cdsp_ring_running) {
            sess->ring_shm =
                (hexrex_ring_shm_t *)hexrex_sess_alloc_uncached(sess, sizeof(hexrex_ring_shm_t), &sess->ring_fd);
            if (!sess->ring_shm || sess->ring_fd < 0) {
                if (info.acts_mapped) cdsp_munmap_fd(acts_fd, acts_base, acts_bytes);
                if (info.weights_mapped) cdsp_munmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes);
                return HEXREX_ERR_NOMEM;
            }
            if (!cdsp_mmap_fd(sess->ring_fd, sess->ring_shm, sizeof(hexrex_ring_shm_t))) {
                hexrex_sess_free_shared(sess, sess->ring_shm, sizeof(hexrex_ring_shm_t));
                sess->ring_shm = NULL;
                sess->ring_fd = -1;
                if (info.acts_mapped) cdsp_munmap_fd(acts_fd, acts_base, acts_bytes);
                if (info.weights_mapped) cdsp_munmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes);
                return HEXREX_ERR_DSP_RPC;
            }
            sess->ring_mapped = true;
            hexrex_ring_init(sess->ring_shm);
            sess->init_weights_fd = (slot == 0u) ? info.weights_fd : -1;
            sess->init_weights_bytes = (slot == 0u) ? info.weights_bytes : 0u;
            sess->init_acts_fd = (slot == 0u) ? info.acts_fd : -1;
            sess->init_acts_bytes = (slot == 0u) ? info.acts_bytes : 0u;
            atomic_store_explicit(&sess->ring_worker_exited, 0, memory_order_release);
            atomic_store_explicit(&sess->cdsp_rpc_err, 0, memory_order_release);
            if (pthread_create(&sess->cdsp_ring_tid, NULL, cdsp_ring_host_thread, sess) != 0) {
                cdsp_stop_ring_worker(sess);
                if (info.acts_mapped) cdsp_munmap_fd(acts_fd, acts_base, acts_bytes);
                if (info.weights_mapped) cdsp_munmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes);
                return HEXREX_ERR_DSP_RPC;
            }
            sess->cdsp_ring_running = true;
            const double t_boot = hexrex_now_sec();
            const double boot_limit = (sess->ring_timeout_ms > 0u) ? ((double)sess->ring_timeout_ms * 1e-3) : 10.0;
            while (atomic_load_explicit(&sess->ring_shm->dsp_ready, memory_order_acquire) == 0u) {
                if (atomic_load_explicit(&sess->ring_worker_exited, memory_order_acquire) != 0 ||
                    (hexrex_now_sec() - t_boot) > boot_limit) {
                    cdsp_stop_ring_worker(sess);
                    if (info.acts_mapped) cdsp_munmap_fd(acts_fd, acts_base, acts_bytes);
                    if (info.weights_mapped) cdsp_munmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes);
                    return HEXREX_ERR_TIMEOUT;
                }
                struct timespec ts = {0, 100000};
                nanosleep(&ts, NULL);
            }
            started_now = true;
        }

        if (!(started_now && slot == 0u)) {
            hexrex_cmd_t cmd;
            hexrex_cpl_t cpl;
            memset(&cmd, 0, sizeof(cmd));
            memset(&cpl, 0, sizeof(cpl));
            cmd.opcode = HEXREX_OP_BIND_ARENA;
            cmd.aux0 = slot;
            cmd.aux1 = (uint32_t)info.weights_fd;
            cmd.m = (uint32_t)info.acts_fd;
            cmd.b_va = info.weights_bytes;
            cmd.c_va = info.acts_bytes;
            int rc = hexrex_sess_ring_exec(sess, &cmd, &cpl);
            if (rc != HEXREX_OK) {
                if (info.acts_mapped) cdsp_munmap_fd(acts_fd, acts_base, acts_bytes);
                if (info.weights_mapped) cdsp_munmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes);
                if (started_now) cdsp_stop_ring_worker(sess);
                return rc;
            }
        }
        sess->arenas[slot] = info;
        uint32_t mask = atomic_load_explicit(&sess->bound_mask, memory_order_relaxed) | (1u << slot);
        atomic_store_explicit(&sess->bound_mask, mask, memory_order_release);
        return HEXREX_OK;
    }
#endif

    sess->pending_bind = info;
    hexrex_cmd_t cmd;
    hexrex_cpl_t cpl;
    memset(&cmd, 0, sizeof(cmd));
    memset(&cpl, 0, sizeof(cpl));
    cmd.opcode = HEXREX_OP_BIND_ARENA;
    cmd.aux0 = slot;
    int rc = hexrex_sess_ring_exec(sess, &cmd, &cpl);
    if (rc != HEXREX_OK) return rc;

    sess->arenas[slot] = info;
    uint32_t mask = atomic_load_explicit(&sess->bound_mask, memory_order_relaxed) | (1u << slot);
    atomic_store_explicit(&sess->bound_mask, mask, memory_order_release);
    return HEXREX_OK;
}

void hexrex_sess_unbind_ring(hexrex_dsp_session_t *sess) {
    if (!sess) return;
    for (uint32_t s = 0u; s < HEXREX_MAX_ARENAS; ++s) {
        hexrex_sess_unbind_arena(sess, s);
    }
}

int hexrex_sess_bind_ring(hexrex_dsp_session_t *sess, const void *weights_base, int weights_fd, uint64_t weights_bytes,
                          void *acts_base, int acts_fd, uint64_t acts_bytes) {
    return hexrex_sess_bind_arena(sess, 0u, weights_base, weights_fd, weights_bytes, acts_base, acts_fd, acts_bytes);
}

void hexrex_sess_close(hexrex_dsp_session_t *sess) {
    if (!sess) return;
    if (sess->profile && sess->use_cdsp) {
        uint64_t total = 0;
        for (unsigned i = 0; i <= HEXREX_OP_FFN_W4A8; ++i) total += sess->op_stats[i].cycles;
        for (unsigned i = 0; i <= HEXREX_OP_FFN_W4A8 && total; ++i) {
            uint64_t cycles = sess->op_stats[i].cycles;
            if (!cycles) continue;
            fprintf(stderr, "[CDSP BATCH] op=%u calls=%llu pcycles=%llu share=%.2f%%\n", i,
                    (unsigned long long)sess->op_stats[i].calls, (unsigned long long)cycles,
                    100. * (double)cycles / (double)total);
        }
    }
    hexrex_sess_unbind_ring(sess);
    if (sess->loopback_running && sess->ring_shm) {
        atomic_store_explicit(&sess->ring_shm->shutdown, 1u, memory_order_release);
        hexrex_cmd_t stop_cmd;
        memset(&stop_cmd, 0, sizeof(stop_cmd));
        stop_cmd.opcode = HEXREX_OP_SHUTDOWN;
        (void)hexrex_ring_sq_push(sess->ring_shm, &stop_cmd);
        pthread_join(sess->loopback_tid, NULL);
        sess->loopback_running = false;
    }
    if (sess->ring_shm) {
        free(sess->ring_shm);
        sess->ring_shm = NULL;
    }
#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp && sess->remote_h) {
        hexrex_dsp_close((remote_handle64)sess->remote_h);
    }
#endif
    free(sess);
}

bool hexrex_sess_is_cdsp(const hexrex_dsp_session_t *sess) {
    return sess ? sess->use_cdsp : false;
}

bool hexrex_sess_has_ffn_w4a8(const hexrex_dsp_session_t *sess) {
    return sess && sess->use_cdsp && sess->ring_shm &&
           atomic_load_explicit(&sess->ring_shm->dsp_ready, memory_order_acquire) &&
           (sess->ring_shm->features & HEXREX_FEATURE_FFN_W4A8) != 0u;
}

bool hexrex_sess_has_ffn_hx4(const hexrex_dsp_session_t *sess) {
    return sess && sess->use_cdsp && sess->ring_shm &&
           atomic_load_explicit(&sess->ring_shm->dsp_ready, memory_order_acquire) &&
           (sess->ring_shm->features & HEXREX_FEATURE_FFN_HX4) != 0u;
}

bool hexrex_sess_is_arena_bound(const hexrex_dsp_session_t *sess, uint32_t slot) {
    if (!sess || slot >= HEXREX_MAX_ARENAS) return false;
    return (atomic_load_explicit(&sess->bound_mask, memory_order_acquire) & (1u << slot)) != 0u;
}

bool hexrex_sess_is_ring_bound(const hexrex_dsp_session_t *sess) {
    return sess ? (atomic_load_explicit(&sess->bound_mask, memory_order_acquire) != 0u) : false;
}

uint64_t hexrex_sess_get_ring_ops(const hexrex_dsp_session_t *sess) {
    return sess ? sess->compute_ops : 0ull;
}

int hexrex_sess_query_hw(hexrex_dsp_session_t *sess, hexrex_hw_info_t *info) {
    if (!sess || !info) return HEXREX_ERR_INVALID;
    *info = sess->hw;
    return HEXREX_OK;
}

static void *alloc_shared_impl(hexrex_dsp_session_t *sess, size_t bytes, bool uncached, int *out_fd) {
    if (!sess || bytes == 0u) return NULL;
    if (sess->dmabuf_allocated + bytes > HEXREX_DMABUF_CEILING) {
        fprintf(stderr, "[HEXREX] Refusing shared alloc of %zu B: exceeds Unsigned PD DMA-BUF ceiling (%.2f GiB)\n",
                bytes, (double)HEXREX_DMABUF_CEILING / (1024.0 * 1024.0 * 1024.0));
        return NULL;
    }
#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        uint32_t flags = uncached ? (uint32_t)RPCMEM_FLAG_UNCACHED : (uint32_t)RPCMEM_FLAG_CACHED;
        void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, flags, bytes);
        if (!p) return NULL;
        if (out_fd) *out_fd = rpcmem_to_fd(p);
        sess->dmabuf_allocated += bytes;
        return p;
    }
#else
    (void)uncached;
#endif
    void *p = NULL;
    if (posix_memalign(&p, 4096, bytes) != 0) return NULL;
    memset(p, 0, bytes);
    if (out_fd) *out_fd = -1;
    sess->dmabuf_allocated += bytes;
    return p;
}

void *hexrex_sess_alloc_shared(hexrex_dsp_session_t *sess, size_t bytes, int *out_fd) {
    return alloc_shared_impl(sess, bytes, false, out_fd);
}

void *hexrex_sess_alloc_uncached(hexrex_dsp_session_t *sess, size_t bytes, int *out_fd) {
    return alloc_shared_impl(sess, bytes, true, out_fd);
}

void hexrex_sess_sync_dmabuf(hexrex_dsp_session_t *sess, int fd, bool to_device) {
    if (!sess || !sess->use_cdsp || fd < 0) return;
#if defined(__linux__)
    struct dma_buf_sync sync;
    sync.flags = to_device ? (DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) : (DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) != 0) {
        if (errno != EINTR) break;
    }
#else
    (void)to_device;
#endif
}

void hexrex_sess_free_shared(hexrex_dsp_session_t *sess, void *ptr, size_t bytes) {
    if (!sess || !ptr) return;
#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        rpcmem_free(ptr);
        if (sess->dmabuf_allocated >= bytes) sess->dmabuf_allocated -= bytes;
        return;
    }
#endif
    free(ptr);
    if (sess->dmabuf_allocated >= bytes) sess->dmabuf_allocated -= bytes;
}

int hexrex_sess_probe_hmx_fp16(hexrex_dsp_session_t *sess, const uint16_t *a_fp16, const uint16_t *b_fp16, uint32_t M,
                               uint32_t N, uint32_t K, uint16_t *c_fp16, uint64_t *out_pcycles) {
    if (!sess) return HEXREX_ERR_INVALID;
#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        uint64 cyc = 0;
        int rc = hexrex_dsp_probe_hmx_matmul_fp16((remote_handle64)sess->remote_h, a_fp16, (int)(M * K), b_fp16,
                                                  (int)(K * N), M, N, K, c_fp16, (int)(M * N), &cyc);
        if (out_pcycles) *out_pcycles = (uint64_t)cyc;
        return (rc == 0) ? HEXREX_OK : HEXREX_ERR_DSP_RPC;
    }
#endif
    hexrex_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode = HEXREX_OP_MATMUL_FP16_HMX;
    cmd.m = M;
    cmd.n = N;
    cmd.k = K;
    cmd.a_va = (uint64_t)(uintptr_t)a_fp16;
    cmd.b_va = (uint64_t)(uintptr_t)b_fp16;
    cmd.c_va = (uint64_t)(uintptr_t)c_fp16;
    hexrex_cpl_t cpl;
    memset(&cpl, 0, sizeof(cpl));
    int rc = hexrex_sess_ring_exec(sess, &cmd, &cpl);
    if (out_pcycles) *out_pcycles = cpl.pcycles;
    return rc;
}

int hexrex_sess_probe_hx4_matmul(hexrex_dsp_session_t *sess, const uint16_t *a_fp16, const hx4_v81_tile_t *w_hx4,
                                 uint32_t M, uint32_t N, uint32_t K, float *c_fp32, uint64_t *out_pcycles) {
    if (!sess) return HEXREX_ERR_INVALID;
#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        uint64 cyc = 0;
        const size_t w_bytes = (size_t)(N >> 5) * (size_t)(K >> 5) * sizeof(hx4_v81_tile_t);
        int rc = hexrex_dsp_probe_hx4_matmul((remote_handle64)sess->remote_h, a_fp16, (int)(M * K),
                                             (const uint8_t *)w_hx4, (int)w_bytes, M, N, K, c_fp32, (int)(M * N), &cyc);
        if (out_pcycles) *out_pcycles = (uint64_t)cyc;
        return (rc == 0) ? HEXREX_OK : HEXREX_ERR_DSP_RPC;
    }
#endif
    hexrex_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode = (M <= 2u) ? HEXREX_OP_GEMV_HX4_HVX : HEXREX_OP_MATMUL_HX4_HMX;
    cmd.m = M;
    cmd.n = N;
    cmd.k = K;
    cmd.a_va = (uint64_t)(uintptr_t)a_fp16;
    cmd.b_va = (uint64_t)(uintptr_t)w_hx4;
    cmd.c_va = (uint64_t)(uintptr_t)c_fp32;
    hexrex_cpl_t cpl;
    memset(&cpl, 0, sizeof(cpl));
    int rc = hexrex_sess_ring_exec(sess, &cmd, &cpl);
    if (out_pcycles) *out_pcycles = cpl.pcycles;
    return rc;
}

static inline bool is_ctrl_opcode(uint16_t op) {
    return op == HEXREX_OP_BIND_ARENA || op == HEXREX_OP_UNBIND_ARENA || op == HEXREX_OP_SHUTDOWN;
}

void hexrex_sess_set_timeout_ms(hexrex_dsp_session_t *sess, uint32_t timeout_ms) {
    if (sess) sess->ring_timeout_ms = timeout_ms;
}

uint32_t hexrex_sess_get_watchdog_timeouts(const hexrex_dsp_session_t *sess) {
    return sess ? sess->watchdog_timeouts : 0u;
}

uint32_t hexrex_sess_get_ssr_recoveries(const hexrex_dsp_session_t *sess) {
    return sess ? sess->ssr_recoveries : 0u;
}

static inline double sess_effective_timeout_sec(const hexrex_dsp_session_t *sess) {
    if (!sess) return 0.0;
    if (sess->ring_timeout_ms > 0u) return (double)sess->ring_timeout_ms * 1e-3;
    return sess->use_cdsp ? 15.0 : 0.0; /* 15s default CDSP watchdog; 0 disables in loopback unless set */
}

static void sync_arena_mask(hexrex_dsp_session_t *sess, uint32_t slot_mask, bool to_device) {
    if (!sess || !sess->use_cdsp || slot_mask == 0u) return;
    for (uint32_t s = 0u; s < HEXREX_MAX_ARENAS; ++s) {
        if ((slot_mask & (1u << s)) != 0u && sess->arenas[s].bound && sess->arenas[s].acts_fd >= 0) {
            hexrex_sess_sync_dmabuf(sess, sess->arenas[s].acts_fd, to_device);
        }
    }
}

int hexrex_sess_recover_ssr(hexrex_dsp_session_t *sess) {
    if (!sess) return HEXREX_ERR_INVALID;
    hexrex_arena_slot_t saved[HEXREX_MAX_ARENAS];
    memcpy(saved, sess->arenas, sizeof(saved));

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        int last_err = atomic_load_explicit(&sess->cdsp_rpc_err, memory_order_acquire);
        fprintf(stderr, "[FASTRPC] CDSP SSR recovery triggered (rpc_err=0x%x); re-opening Unsigned PD...\n",
                (unsigned)last_err);

        /* Tear down dead ring worker + old SMMU mappings + stale CDSP handle */
        cdsp_stop_ring_worker(sess);
        for (uint32_t s = 0u; s < HEXREX_MAX_ARENAS; ++s) {
            if (sess->arenas[s].bound) {
                if (sess->arenas[s].weights_mapped) {
                    cdsp_munmap_fd(sess->arenas[s].weights_fd, (void *)(uintptr_t)sess->arenas[s].weights_base,
                                   sess->arenas[s].weights_bytes);
                }
                if (sess->arenas[s].acts_mapped) {
                    cdsp_munmap_fd(sess->arenas[s].acts_fd, sess->arenas[s].acts_base, sess->arenas[s].acts_bytes);
                }
                memset(&sess->arenas[s], 0, sizeof(sess->arenas[s]));
                sess->arenas[s].weights_fd = -1;
                sess->arenas[s].acts_fd = -1;
            }
        }
        atomic_store_explicit(&sess->bound_mask, 0u, memory_order_release);
        if (sess->remote_h) {
            (void)hexrex_dsp_close((remote_handle64)sess->remote_h);
            sess->remote_h = 0u;
        }

        /* Re-request Unsigned PD + reopen CDSP session handle */
        struct remote_rpc_control_unsigned_module data;
        data.domain = CDSP_DOMAIN_ID;
        data.enable = 1;
        (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&data, sizeof(data));

        remote_handle64 h = 0;
        int rc = hexrex_dsp_open(hexrex_dsp_URI "&_dom=cdsp", &h);
        if (rc != 0) {
            fprintf(stderr, "[FASTRPC] CDSP SSR reopen failed: rc=0x%x\n", (unsigned)rc);
            return HEXREX_ERR_DSP_RPC;
        }
        sess->remote_h = (uint64_t)h;
        atomic_store_explicit(&sess->ring_worker_exited, 0, memory_order_release);
        atomic_store_explicit(&sess->cdsp_rpc_err, 0, memory_order_release);

        /* Re-mmap & re-bind every previously active arena slot */
        for (uint32_t s = 0u; s < HEXREX_MAX_ARENAS; ++s) {
            if (!saved[s].bound) continue;
            int brc =
                hexrex_sess_bind_arena(sess, s, saved[s].weights_base, saved[s].weights_fd, saved[s].weights_bytes,
                                       saved[s].acts_base, saved[s].acts_fd, saved[s].acts_bytes);
            if (brc != HEXREX_OK) return brc;
        }
        sess->ssr_recoveries++;
        fprintf(stderr, "[FASTRPC] CDSP SSR recovery #%u complete.\n", sess->ssr_recoveries);
        return HEXREX_OK;
    }
#endif

    /* Host loopback SSR simulation: restart worker thread & rebind all saved arena slots */
    if (sess->loopback_running && sess->ring_shm) {
        atomic_store_explicit(&sess->ring_shm->shutdown, 1u, memory_order_release);
        hexrex_cmd_t stop_cmd;
        memset(&stop_cmd, 0, sizeof(stop_cmd));
        stop_cmd.opcode = HEXREX_OP_SHUTDOWN;
        (void)hexrex_ring_sq_push(sess->ring_shm, &stop_cmd);
        pthread_join(sess->loopback_tid, NULL);
        sess->loopback_running = false;
    }
    for (uint32_t s = 0u; s < HEXREX_MAX_ARENAS; ++s) {
        memset(&sess->arenas[s], 0, sizeof(sess->arenas[s]));
        sess->arenas[s].weights_fd = -1;
        sess->arenas[s].acts_fd = -1;
    }
    atomic_store_explicit(&sess->bound_mask, 0u, memory_order_release);
    if (!sess->ring_shm) return HEXREX_ERR_INVALID;
    hexrex_ring_init(sess->ring_shm);
    if (pthread_create(&sess->loopback_tid, NULL, loopback_worker_fn, sess) != 0) {
        return HEXREX_ERR_DSP_RPC;
    }
    sess->loopback_running = true;
    while (atomic_load_explicit(&sess->ring_shm->dsp_ready, memory_order_acquire) == 0u) {}
    for (uint32_t s = 0u; s < HEXREX_MAX_ARENAS; ++s) {
        if (!saved[s].bound) continue;
        int brc = hexrex_sess_bind_arena(sess, s, saved[s].weights_base, saved[s].weights_fd, saved[s].weights_bytes,
                                         saved[s].acts_base, saved[s].acts_fd, saved[s].acts_bytes);
        if (brc != HEXREX_OK) return brc;
    }
    sess->ssr_recoveries++;
    return HEXREX_OK;
}

int hexrex_sess_ring_exec(hexrex_dsp_session_t *sess, const hexrex_cmd_t *cmd_in, hexrex_cpl_t *cpl_out) {
    if (!sess || !sess->ring_shm || !cmd_in || !cpl_out) return HEXREX_ERR_INVALID;
    hexrex_cmd_t cmd = *cmd_in;
    cmd.seq = ++sess->next_seq;
    const bool ctrl = is_ctrl_opcode((uint16_t)cmd.opcode);
    const uint32_t a_slot = HEXREX_CMD_ACTS_SLOT(cmd.flags);
    if (!ctrl) {
        sess->compute_ops++;
        if (!(cmd.flags & HEXREX_FLAG_SKIP_CACHE_INVAL)) {
            sync_arena_mask(sess, 1u << a_slot, true);
        }
    }

    const double timeout_s = sess_effective_timeout_sec(sess);
    const double t0 = (timeout_s > 0.0) ? hexrex_now_sec() : 0.0;
    uint32_t spins = 0u;

    while (!hexrex_ring_sq_push(sess->ring_shm, &cmd)) {
        if (sess->use_cdsp && atomic_load_explicit(&sess->ring_worker_exited, memory_order_acquire) != 0) {
            (void)hexrex_sess_recover_ssr(sess);
            return HEXREX_ERR_DSP_RPC;
        }
        if (timeout_s > 0.0 && (++spins & 4095u) == 0u && (hexrex_now_sec() - t0) > timeout_s) {
            sess->watchdog_timeouts++;
            fprintf(stderr, "[FASTRPC] Ring watchdog timeout pushing op=%u after %.2fs\n", cmd.opcode, timeout_s);
            (void)hexrex_sess_recover_ssr(sess);
            return HEXREX_ERR_TIMEOUT;
        }
        if (!sess->use_cdsp) sched_yield();
    }
    while (!hexrex_ring_cq_pop(sess->ring_shm, cpl_out)) {
        if (sess->use_cdsp && atomic_load_explicit(&sess->ring_worker_exited, memory_order_acquire) != 0) {
            (void)hexrex_sess_recover_ssr(sess);
            return HEXREX_ERR_DSP_RPC;
        }
        if (timeout_s > 0.0 && (++spins & 4095u) == 0u && (hexrex_now_sec() - t0) > timeout_s) {
            sess->watchdog_timeouts++;
            fprintf(stderr, "[FASTRPC] Ring watchdog timeout awaiting op=%u after %.2fs\n", cmd.opcode, timeout_s);
            (void)hexrex_sess_recover_ssr(sess);
            return HEXREX_ERR_TIMEOUT;
        }
        if (!sess->use_cdsp) sched_yield();
    }
    if (!ctrl && !(cmd.flags & HEXREX_FLAG_SKIP_CACHE_FLUSH)) {
        sync_arena_mask(sess, 1u << a_slot, false);
    }
    return cpl_out->status;
}

int hexrex_sess_ring_exec_batch(hexrex_dsp_session_t *sess, const hexrex_cmd_t *cmds, hexrex_cpl_t *cpls,
                                uint32_t count) {
    if (!sess || !sess->ring_shm || !cmds || count == 0u) return HEXREX_ERR_INVALID;

    /* Host-side DMA-BUF cache sync for all touched arenas across the batch (1 ioctl per arena!) */
    uint32_t in_mask = 0u, out_mask = 0u;
    if (sess->use_cdsp) {
        for (uint32_t i = 0u; i < count; ++i) {
            if (is_ctrl_opcode((uint16_t)cmds[i].opcode)) continue;
            uint32_t bit = 1u << HEXREX_CMD_ACTS_SLOT(cmds[i].flags);
            if (!(cmds[i].flags & HEXREX_FLAG_SKIP_CACHE_INVAL)) in_mask |= bit;
            if (!(cmds[i].flags & HEXREX_FLAG_SKIP_CACHE_FLUSH)) out_mask |= bit;
        }
        sync_arena_mask(sess, in_mask, true);
    }

    const double timeout_s = sess_effective_timeout_sec(sess);
    double last_prog_t = (timeout_s > 0.0) ? hexrex_now_sec() : 0.0;
    uint32_t idle_spins = 0u;

    uint32_t sent = 0u, recvd = 0u;
    int first_err = HEXREX_OK;
    while (recvd < count) {
        if (sess->use_cdsp && atomic_load_explicit(&sess->ring_worker_exited, memory_order_acquire) != 0) {
            (void)hexrex_sess_recover_ssr(sess);
            return HEXREX_ERR_DSP_RPC;
        }
        bool progressed = false;
        while (sent < count && (sent - recvd) < (HEXREX_RING_CAPACITY - 2u)) {
            hexrex_cmd_t cmd = cmds[sent];
            cmd.seq = ++sess->next_seq;
            if (!hexrex_ring_sq_push(sess->ring_shm, &cmd)) {
                sess->next_seq--;
                break;
            }
            if (!is_ctrl_opcode((uint16_t)cmd.opcode)) sess->compute_ops++;
            sent++;
            progressed = true;
        }
        hexrex_cpl_t cpl;
        while (hexrex_ring_cq_pop(sess->ring_shm, &cpl)) {
            if (sess->profile && recvd < count && cmds[recvd].opcode <= HEXREX_OP_FFN_W4A8) {
                unsigned op = cmds[recvd].opcode;
                sess->op_stats[op].calls++;
                sess->op_stats[op].cycles += cpl.pcycles;
            }
            if (cpls && recvd < count) cpls[recvd] = cpl;
            if (cpl.status != HEXREX_OK && first_err == HEXREX_OK) first_err = cpl.status;
            recvd++;
            progressed = true;
        }
        if (progressed) {
            idle_spins = 0u;
            if (timeout_s > 0.0) last_prog_t = hexrex_now_sec();
        } else {
            /* The CDSP can finish a long queue autonomously. Avoid keeping an
             * Oryon core at full utilization through the whole forward pass.
             * Poll normally near the tail. Count sleeping time in the watchdog. */
            bool queued = sess->use_cdsp && sent - recvd >= 16u;
            if (queued) {
                struct timespec delay = {0, 150000};
                nanosleep(&delay, NULL);
            }
            if (timeout_s > 0.0 && (queued || (++idle_spins & 4095u) == 0u) &&
                (hexrex_now_sec() - last_prog_t) > timeout_s) {
                sess->watchdog_timeouts++;
                fprintf(stderr, "[FASTRPC] Ring batch watchdog timeout (%u/%u done) after %.2fs\n", recvd, count,
                        timeout_s);
                (void)hexrex_sess_recover_ssr(sess);
                return HEXREX_ERR_TIMEOUT;
            }
            if (!sess->use_cdsp) sched_yield();
        }
    }
    if (out_mask != 0u) {
        sync_arena_mask(sess, out_mask, false);
    }
    return first_err;
}

/* ============================================================================
 * Telemetry: Peak RSS (VmHWM), Current RSS (VmRSS), Thermal Zone, Monotonic Time
 * ============================================================================ */
static uint64_t read_proc_status_kb(const char *key) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    size_t klen = strlen(key);
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) == 0) {
            const char *p = line + klen;
            while (*p == ' ' || *p == '\t' || *p == ':') p++;
            kb = strtoull(p, NULL, 10);
            break;
        }
    }
    fclose(f);
    return kb * 1024ull;
}

uint64_t hexrex_get_peak_rss_bytes(void) {
    return read_proc_status_kb("VmHWM");
}
uint64_t hexrex_get_curr_rss_bytes(void) {
    return read_proc_status_kb("VmRSS");
}

double hexrex_get_soc_temp_c(void) {
    /* Scan Linux/Android thermal zones for highest SoC/NPU/CPU temperature */
    double max_c = -1.0;
    char path[128];
    for (int z = 0; z < 32; ++z) {
        snprintf(path, sizeof(path), "/sys/class/thermal/thermal_zone%d/temp", z);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        long val = 0;
        if (fscanf(f, "%ld", &val) == 1 && val > 1000 && val < 150000) {
            double c = (double)val / 1000.0;
            if (c > max_c) max_c = c;
        }
        fclose(f);
    }
    return max_c;
}

double hexrex_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
