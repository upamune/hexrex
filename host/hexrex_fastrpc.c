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
#include <dlfcn.h>

#include "../include/hexrex_types.h"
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

    /* Lock-free C11 SPSC ring shared memory (loopback or DMA-BUF) */
    hexrex_ring_shm_t *ring_shm;
    int ring_fd;
    bool ring_mapped;
    pthread_t loopback_tid;
    bool loopback_running;
    uint32_t next_seq;
    uint64_t compute_ops;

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

static void cpu_matmul_hx4_generic(const void *a_ptr, bool act_f32, const hx4_v81_tile_t *w, float *c, uint32_t M,
                                   uint32_t N, uint32_t K) {
    const uint32_t n_ntiles = N >> 5;
    const uint32_t n_ktiles = K >> 5;
    for (uint32_t m = 0; m < M; ++m) {
        float *crow = c + (size_t)m * N;
        for (uint32_t nt = 0; nt < n_ntiles; ++nt) {
            float acc[32];
            memset(acc, 0, sizeof(acc));
            const hx4_v81_tile_t *trow = w + (size_t)nt * n_ktiles;
            for (uint32_t kt = 0; kt < n_ktiles; ++kt) {
                const hx4_v81_tile_t *t = &trow[kt];
                const uint32_t k0 = kt << 5;
                float a_k[32];
                if (act_f32) {
                    const float *arow = (const float *)a_ptr + (size_t)m * K + k0;
                    memcpy(a_k, arow, sizeof(a_k));
                } else {
                    const uint16_t *arow = (const uint16_t *)a_ptr + (size_t)m * K + k0;
                    for (uint32_t j = 0; j < 32u; ++j) a_k[j] = hexrex_fp16_to_f32(arow[j]);
                }
                for (uint32_t n = 0; n < 32u; ++n) {
                    float sc = hexrex_fp16_to_f32(t->scales[n]);
                    float sum = 0.0f;
                    for (uint32_t kp = 0; kp < 16u; ++kp) {
                        uint8_t byte = t->qs[kp * 32u + n];
                        float q0 = (float)((int)(byte & 0x0Fu) - 8);
                        float q1 = (float)((int)(byte >> 4) - 8);
                        sum += q0 * a_k[2u * kp + 0u] + q1 * a_k[2u * kp + 1u];
                    }
                    acc[n] += sum * sc;
                }
            }
            memcpy(crow + (nt << 5), acc, sizeof(acc));
        }
    }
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
            case HEXREX_OP_MATMUL_HX4_HMX:
            case HEXREX_OP_GEMV_HX4_HVX:
                cpu_matmul_hx4_generic(resolve_ro_va(a_base, cmd.a_va), (cmd.flags & HEXREX_FLAG_ACT_F32) != 0u,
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
                for (uint32_t m = 0u; m < cmd.m; ++m) {
                    const float *xr = x + (size_t)m * cmd.k;
                    float *yr = y + (size_t)m * cmd.n;
                    for (uint32_t n = 0u; n < cmd.n; ++n) {
                        const uint16_t *wr = w + (size_t)n * cmd.k;
                        float acc = 0.0f;
                        for (uint32_t k = 0u; k < cmd.k; ++k) acc += xr[k] * hexrex_fp16_to_f32(wr[k]);
                        yr[n] = acc;
                    }
                }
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
    (void)hexrex_dsp_run_ring_worker((remote_handle64)s->remote_h, s->ring_fd, (uint32_t)sizeof(hexrex_ring_shm_t),
                                     s->init_weights_fd, s->init_weights_bytes, s->init_acts_fd, s->init_acts_bytes);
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
    if (!sess || slot >= HEXREX_MAX_ARENAS || !weights_base || !acts_base) return HEXREX_ERR_INVALID;
    hexrex_sess_unbind_arena(sess, slot);

    hexrex_arena_slot_t info;
    memset(&info, 0, sizeof(info));
    info.bound = true;
    info.weights_base = (const uint8_t *)weights_base;
    info.acts_base = (uint8_t *)acts_base;
    info.weights_fd = weights_fd;
    info.acts_fd = acts_fd;
    info.weights_bytes = weights_bytes;
    info.acts_bytes = acts_bytes;

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        if (weights_fd < 0 || acts_fd < 0) return HEXREX_ERR_INVALID;
        if (!cdsp_mmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes)) return HEXREX_ERR_DSP_RPC;
        info.weights_mapped = true;
        if (!cdsp_mmap_fd(acts_fd, acts_base, acts_bytes)) {
            cdsp_munmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes);
            return HEXREX_ERR_DSP_RPC;
        }
        info.acts_mapped = true;

        bool started_now = false;
        if (!sess->cdsp_ring_running) {
            sess->ring_shm =
                (hexrex_ring_shm_t *)hexrex_sess_alloc_shared(sess, sizeof(hexrex_ring_shm_t), &sess->ring_fd);
            if (!sess->ring_shm || sess->ring_fd < 0) {
                cdsp_munmap_fd(acts_fd, acts_base, acts_bytes);
                cdsp_munmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes);
                return HEXREX_ERR_NOMEM;
            }
            if (!cdsp_mmap_fd(sess->ring_fd, sess->ring_shm, sizeof(hexrex_ring_shm_t))) {
                hexrex_sess_free_shared(sess, sess->ring_shm, sizeof(hexrex_ring_shm_t));
                sess->ring_shm = NULL;
                sess->ring_fd = -1;
                cdsp_munmap_fd(acts_fd, acts_base, acts_bytes);
                cdsp_munmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes);
                return HEXREX_ERR_DSP_RPC;
            }
            sess->ring_mapped = true;
            hexrex_ring_init(sess->ring_shm);
            sess->init_weights_fd = (slot == 0u) ? weights_fd : -1;
            sess->init_weights_bytes = (slot == 0u) ? weights_bytes : 0u;
            sess->init_acts_fd = (slot == 0u) ? acts_fd : -1;
            sess->init_acts_bytes = (slot == 0u) ? acts_bytes : 0u;
            if (pthread_create(&sess->cdsp_ring_tid, NULL, cdsp_ring_host_thread, sess) != 0) {
                cdsp_stop_ring_worker(sess);
                cdsp_munmap_fd(acts_fd, acts_base, acts_bytes);
                cdsp_munmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes);
                return HEXREX_ERR_DSP_RPC;
            }
            sess->cdsp_ring_running = true;
            while (atomic_load_explicit(&sess->ring_shm->dsp_ready, memory_order_acquire) == 0u) {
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
            cmd.aux1 = (uint32_t)weights_fd;
            cmd.m = (uint32_t)acts_fd;
            cmd.b_va = weights_bytes;
            cmd.c_va = acts_bytes;
            int rc = hexrex_sess_ring_exec(sess, &cmd, &cpl);
            if (rc != HEXREX_OK) {
                cdsp_munmap_fd(acts_fd, acts_base, acts_bytes);
                cdsp_munmap_fd(weights_fd, (void *)(uintptr_t)weights_base, weights_bytes);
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

void *hexrex_sess_alloc_shared(hexrex_dsp_session_t *sess, size_t bytes, int *out_fd) {
    if (!sess || bytes == 0) return NULL;
    if (sess->dmabuf_allocated + bytes > HEXREX_DMABUF_CEILING) {
        fprintf(stderr, "[HEXREX] Refusing shared alloc of %zu B: exceeds Unsigned PD DMA-BUF ceiling (%.2f GiB)\n",
                bytes, (double)HEXREX_DMABUF_CEILING / (1024.0 * 1024.0 * 1024.0));
        return NULL;
    }
#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        void *p = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)bytes);
        if (!p) return NULL;
        if (out_fd) *out_fd = rpcmem_to_fd(p);
        sess->dmabuf_allocated += bytes;
        return p;
    }
#endif
    void *p = NULL;
    if (posix_memalign(&p, 4096, bytes) != 0) return NULL;
    memset(p, 0, bytes);
    if (out_fd) *out_fd = -1;
    sess->dmabuf_allocated += bytes;
    return p;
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

int hexrex_sess_ring_exec(hexrex_dsp_session_t *sess, const hexrex_cmd_t *cmd_in, hexrex_cpl_t *cpl_out) {
    if (!sess || !sess->ring_shm || !cmd_in || !cpl_out) return HEXREX_ERR_INVALID;
    hexrex_cmd_t cmd = *cmd_in;
    cmd.seq = ++sess->next_seq;
    if (!is_ctrl_opcode(cmd.opcode)) sess->compute_ops++;
    while (!hexrex_ring_sq_push(sess->ring_shm, &cmd)) {}
    while (!hexrex_ring_cq_pop(sess->ring_shm, cpl_out)) {}
    return cpl_out->status;
}

int hexrex_sess_ring_exec_batch(hexrex_dsp_session_t *sess, const hexrex_cmd_t *cmds, hexrex_cpl_t *cpls,
                                uint32_t count) {
    if (!sess || !sess->ring_shm || !cmds || count == 0u) return HEXREX_ERR_INVALID;
    uint32_t sent = 0u, recvd = 0u;
    int first_err = HEXREX_OK;
    while (recvd < count) {
        while (sent < count && (sent - recvd) < (HEXREX_RING_CAPACITY - 2u)) {
            hexrex_cmd_t cmd = cmds[sent];
            cmd.seq = ++sess->next_seq;
            if (!hexrex_ring_sq_push(sess->ring_shm, &cmd)) {
                sess->next_seq--;
                break;
            }
            if (!is_ctrl_opcode(cmd.opcode)) sess->compute_ops++;
            sent++;
        }
        hexrex_cpl_t cpl;
        while (hexrex_ring_cq_pop(sess->ring_shm, &cpl)) {
            if (cpls && recvd < count) cpls[recvd] = cpl;
            if (cpl.status != HEXREX_OK && first_err == HEXREX_OK) first_err = cpl.status;
            recvd++;
        }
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
