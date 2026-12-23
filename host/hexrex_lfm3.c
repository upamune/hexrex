/*
 * hexrex_lfm3.c — Specialized Bare-Metal LiquidAI/LFM3-1.7B Inference Engine
 *
 * Implements exact LFM3-1.7B forward pass:
 *   - 13 width-7 gated short convolutions + 5 sliding (W=256) GQA + 6 full GQA (partial RoPE 0.5)
 *   - Sandwich RMSNorm + per-head sigmoid attention gating + tied embeddings
 *   - Native DFlash2 tree verification & O(1) Conv-7/KV cache path commit
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "../include/hexrex_lfm3.h"

static inline uint64_t lfm3_align128(uint64_t v) {
    return (v + 127ull) & ~127ull;
}

static inline void *lfm3_arena_ptr(void *base, uint64_t off) {
    return (uint8_t *)base + off;
}

static inline uint64_t lfm3_w_off(const lfm3_model_t *m, const void *ptr) {
    return (uint64_t)((const uint8_t *)ptr - (const uint8_t *)m->hxr.map_base);
}

static inline bool tensor_is_ring_linear(const hxr_tensor_t *t) {
    return t && t->desc && (t->desc->dtype == HXR_DTYPE_HX4_V81 || t->desc->dtype == HXR_DTYPE_F16);
}

static inline hexrex_cmd_t make_linear_cmd(uint32_t M, uint64_t a_off, const hxr_tensor_t *w, uint64_t c_off,
                                           uint32_t flags) {
    hexrex_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    if (w->desc->dtype == HXR_DTYPE_F16) {
        cmd.opcode = HEXREX_OP_LINEAR_F16_HVX;
    } else {
        cmd.opcode = (M <= 2u) ? HEXREX_OP_GEMV_HX4_HVX : HEXREX_OP_MATMUL_HX4_HMX;
    }
    cmd.flags = flags | HEXREX_FLAG_ACT_F32;
    cmd.m = M;
    cmd.n = w->desc->shape[0];
    cmd.k = w->desc->shape[1];
    cmd.a_va = a_off;
    cmd.b_va = w->desc->offset;
    cmd.c_va = c_off;
    return cmd;
}

static inline hexrex_cmd_t make_rmsnorm_cmd(uint32_t M, uint32_t dim, uint64_t in_off, uint64_t w_off, uint64_t out_off,
                                            float eps, uint32_t flags) {
    hexrex_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode = HEXREX_OP_RMSNORM_HVX;
    cmd.flags = flags;
    cmd.m = M;
    cmd.n = dim;
    cmd.k = dim;
    cmd.a_va = in_off;
    cmd.b_va = w_off;
    cmd.c_va = out_off;
    cmd.fparam0 = eps;
    return cmd;
}

static int find_f32_ptr(const hxr_file_t *hf, const char *name, const float **out) {
    hxr_tensor_t t;
    if (hxr_find_tensor(hf, name, &t) != HEXREX_OK) return HEXREX_ERR_FORMAT;
    if (t.desc->dtype != HXR_DTYPE_F32 || !t.data) return HEXREX_ERR_FORMAT;
    *out = (const float *)t.data;
    return HEXREX_OK;
}

int lfm3_model_load(lfm3_model_t *m, const char *hxr_path, hexrex_dsp_session_t *dsp) {
    if (!m || !hxr_path) return HEXREX_ERR_INVALID;
    memset(m, 0, sizeof(*m));
    m->dsp = dsp;

    const size_t conv_tail_bytes = (size_t)LFM3_NUM_LAYERS * LFM3_CONV_WIDTH * LFM3_HIDDEN * sizeof(float);
    int rc = hxr_open_shared(&m->hxr, hxr_path, dsp, conv_tail_bytes);
    if (rc != HEXREX_OK) return rc;
    if (m->hxr.hdr.arch != HXR_ARCH_LFM3_1_7B) {
        hxr_close(&m->hxr);
        return HEXREX_ERR_FORMAT;
    }

    if (hxr_find_tensor(&m->hxr, "model.embed_tokens.weight", &m->embed_tokens) != HEXREX_OK ||
        find_f32_ptr(&m->hxr, "model.embedding_norm.weight", &m->embedding_norm) != HEXREX_OK) {
        hxr_close(&m->hxr);
        return HEXREX_ERR_FORMAT;
    }

    char name[128];
    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        lfm3_layer_w_t *lw = &m->layers[l];
        lw->type = m->hxr.hdr.layer_types[l];

        snprintf(name, sizeof(name), "model.layers.%u.operator_norm.weight", l);
        if (find_f32_ptr(&m->hxr, name, &lw->operator_norm) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.post_operator_norm.weight", l);
        if (find_f32_ptr(&m->hxr, name, &lw->post_operator_norm) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.ffn_norm.weight", l);
        if (find_f32_ptr(&m->hxr, name, &lw->ffn_norm) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.post_ffn_norm.weight", l);
        if (find_f32_ptr(&m->hxr, name, &lw->post_ffn_norm) != HEXREX_OK) goto fail;

        snprintf(name, sizeof(name), "model.layers.%u.feed_forward.w1.weight", l);
        if (hxr_find_tensor(&m->hxr, name, &lw->w1) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.feed_forward.w2.weight", l);
        if (hxr_find_tensor(&m->hxr, name, &lw->w2) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.feed_forward.w3.weight", l);
        if (hxr_find_tensor(&m->hxr, name, &lw->w3) != HEXREX_OK) goto fail;

        if (lw->type == 0u) {
            snprintf(name, sizeof(name), "model.layers.%u.conv.in_proj.weight", l);
            if (hxr_find_tensor(&m->hxr, name, &lw->conv_in_proj) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.conv.out_proj.weight", l);
            if (hxr_find_tensor(&m->hxr, name, &lw->conv_out_proj) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.conv.conv.weight", l);
            if (find_f32_ptr(&m->hxr, name, &lw->conv_weight) != HEXREX_OK) goto fail;
        } else {
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.q_proj.weight", l);
            if (hxr_find_tensor(&m->hxr, name, &lw->q_proj) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.k_proj.weight", l);
            if (hxr_find_tensor(&m->hxr, name, &lw->k_proj) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.v_proj.weight", l);
            if (hxr_find_tensor(&m->hxr, name, &lw->v_proj) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.o_proj.weight", l);
            if (hxr_find_tensor(&m->hxr, name, &lw->o_proj) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.gate_proj.weight", l);
            if (hxr_find_tensor(&m->hxr, name, &lw->gate_proj) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.q_norm.weight", l);
            if (find_f32_ptr(&m->hxr, name, &lw->q_norm) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.k_norm.weight", l);
            if (find_f32_ptr(&m->hxr, name, &lw->k_norm) != HEXREX_OK) goto fail;
        }
    }

    /* Pre-transpose [2048, 7] -> [7, 2048] conv weights into DMA-BUF tail for HVX SHORTCONV7 */
    if (m->hxr.dmabuf_sess != NULL && m->hxr.tail_offset > 0u) {
        const size_t per_layer_bytes = (size_t)LFM3_CONV_WIDTH * LFM3_HIDDEN * sizeof(float);
        uint32_t conv_idx = 0u;
        bool ok = true;
        for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
            if (m->layers[l].type != 0u) continue;
            const uint64_t off = (uint64_t)m->hxr.tail_offset + (uint64_t)conv_idx * (uint64_t)per_layer_bytes;
            if (off + (uint64_t)per_layer_bytes > (uint64_t)m->hxr.dmabuf_size) {
                ok = false;
                break;
            }
            float *dst = (float *)lfm3_arena_ptr(m->hxr.map_base, off);
            const float *src = m->layers[l].conv_weight;
            for (uint32_t tap = 0u; tap < LFM3_CONV_WIDTH; ++tap) {
                for (uint32_t d = 0u; d < LFM3_HIDDEN; ++d) {
                    dst[(size_t)tap * LFM3_HIDDEN + d] = src[(size_t)d * LFM3_CONV_WIDTH + tap];
                }
            }
            m->conv_w_tap_off[l] = off;
            conv_idx++;
        }
        m->weights_ring_ready = ok;
    }

    /* Precompute exact LFM3 RoPE inverse frequencies (verified vs modeling_lfm3.py:105-111):
     * - full_attention:    theta=1e6, partial_rotary_factor=0.5 -> first 32 angles over FULL dim=128, tail 32 = 0.0
     * - sliding_attention: theta=1e4, partial_rotary_factor=1.0 -> all 64 angles over dim=128 */
    const double dim = (double)LFM3_HEAD_DIM;
    const double theta_full = (double)(m->hxr.hdr.rope_theta_full > 0.0f ? m->hxr.hdr.rope_theta_full : 1000000.0f);
    const double theta_slid = (double)(m->hxr.hdr.rope_theta_sliding > 0.0f ? m->hxr.hdr.rope_theta_sliding : 10000.0f);
    const uint32_t rot_full =
        (uint32_t)((m->hxr.hdr.partial_rotary_full > 0.0f ? m->hxr.hdr.partial_rotary_full : 0.5f) * LFM3_HEAD_DIM) /
        2u;

    for (uint32_t i = 0; i < LFM3_HEAD_DIM / 2u; ++i) {
        if (i < rot_full) {
            m->inv_freq_full[i] = (float)(1.0 / pow(theta_full, (double)(2u * i) / dim));
        } else {
            m->inv_freq_full[i] = 0.0f;
        }
        m->inv_freq_sliding[i] = (float)(1.0 / pow(theta_slid, (double)(2u * i) / dim));
    }
    return HEXREX_OK;

fail:
    fprintf(stderr, "[LFM3] Missing or invalid tensor: %s\n", name);
    hxr_close(&m->hxr);
    return HEXREX_ERR_FORMAT;
}

void lfm3_model_free(lfm3_model_t *m) {
    if (!m) return;
    hxr_close(&m->hxr);
    memset(m, 0, sizeof(*m));
}

int lfm3_state_alloc(lfm3_state_t *st, const lfm3_model_t *m, uint32_t max_seq, uint32_t max_batch) {
    if (!st || !m || max_seq == 0 || max_batch == 0) return HEXREX_ERR_INVALID;
    memset(st, 0, sizeof(*st));
    st->max_seq = max_seq;
    st->max_batch = max_batch;
    st->acts_fd = -1;

    /* Layout ONE contiguous 128B-aligned shared activation arena for zero-copy CDSP SPSC ring */
    uint64_t cur = 0u;
    st->off_h = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_HIDDEN * sizeof(float));
    st->off_norm = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_HIDDEN * sizeof(float));
    st->off_op = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_HIDDEN * sizeof(float));
    st->off_bcx = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * 3u * LFM3_HIDDEN * sizeof(float));
    st->off_q = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_HIDDEN * sizeof(float));
    st->off_k = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_KV_HEADS * LFM3_HEAD_DIM * sizeof(float));
    st->off_v = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_KV_HEADS * LFM3_HEAD_DIM * sizeof(float));
    st->off_ffn1 = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_INTER * sizeof(float));
    st->off_ffn3 = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_INTER * sizeof(float));
    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        if (m->layers[l].type == 0u) {
            st->off_conv_state[l] = cur;
            cur = lfm3_align128(cur + (uint64_t)LFM3_CONV_STATE * LFM3_HIDDEN * sizeof(float));
        }
    }
    st->acts_bytes = (size_t)cur;

    if (m->dsp && m->weights_ring_ready) {
        st->acts_arena = (uint8_t *)hexrex_sess_alloc_shared(m->dsp, st->acts_bytes, &st->acts_fd);
        if (st->acts_arena) st->acts_sess = m->dsp;
    }
    if (!st->acts_arena) {
        if (posix_memalign((void **)&st->acts_arena, 128u, st->acts_bytes) != 0) goto oom;
        memset(st->acts_arena, 0, st->acts_bytes);
    }

    st->buf_h = (float *)lfm3_arena_ptr(st->acts_arena, st->off_h);
    st->buf_norm = (float *)lfm3_arena_ptr(st->acts_arena, st->off_norm);
    st->buf_op = (float *)lfm3_arena_ptr(st->acts_arena, st->off_op);
    st->buf_bcx = (float *)lfm3_arena_ptr(st->acts_arena, st->off_bcx);
    st->buf_q = (float *)lfm3_arena_ptr(st->acts_arena, st->off_q);
    st->buf_k = (float *)lfm3_arena_ptr(st->acts_arena, st->off_k);
    st->buf_v = (float *)lfm3_arena_ptr(st->acts_arena, st->off_v);
    st->buf_ffn1 = (float *)lfm3_arena_ptr(st->acts_arena, st->off_ffn1);
    st->buf_ffn3 = (float *)lfm3_arena_ptr(st->acts_arena, st->off_ffn3);

    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        if (m->layers[l].type == 0u) {
            st->conv_state[l] = (float *)lfm3_arena_ptr(st->acts_arena, st->off_conv_state[l]);
            st->tree_bx[l] = (float *)calloc((size_t)max_batch * LFM3_HIDDEN, sizeof(float));
            if (!st->tree_bx[l]) goto oom;
        } else {
            const size_t kv_elems = (size_t)max_seq * LFM3_KV_HEADS * LFM3_HEAD_DIM;
            st->k_cache[l] = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
            st->v_cache[l] = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
            st->tree_k[l] = (uint16_t *)calloc((size_t)max_batch * LFM3_KV_HEADS * LFM3_HEAD_DIM, sizeof(uint16_t));
            st->tree_v[l] = (uint16_t *)calloc((size_t)max_batch * LFM3_KV_HEADS * LFM3_HEAD_DIM, sizeof(uint16_t));
            if (!st->k_cache[l] || !st->v_cache[l] || !st->tree_k[l] || !st->tree_v[l]) goto oom;
        }
    }

    st->tap_hidden = (float *)calloc((size_t)max_batch * LFM3_NUM_TAPS * LFM3_HIDDEN, sizeof(float));
    st->buf_gate = (float *)calloc((size_t)max_batch * LFM3_HEADS, sizeof(float));
    st->buf_logits = (float *)calloc((size_t)max_batch * LFM3_VOCAB, sizeof(float));
    if (!st->tap_hidden || !st->buf_gate || !st->buf_logits) {
        goto oom;
    }

    /* Bind persistent SPSC ring worker over DMA-BUF weights + activation arenas */
    if (st->acts_sess && m->weights_ring_ready) {
        if (hexrex_sess_bind_ring(m->dsp, m->hxr.map_base, m->hxr.dmabuf_fd, (uint64_t)m->hxr.dmabuf_size,
                                  st->acts_arena, st->acts_fd, (uint64_t)st->acts_bytes) == HEXREX_OK) {
            st->dsp_ring_active = true;
        }
    }
    return HEXREX_OK;

oom:
    lfm3_state_free(st);
    return HEXREX_ERR_NOMEM;
}

void lfm3_state_reset(lfm3_state_t *st) {
    if (!st) return;
    st->cur_pos = 0;
    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        if (st->conv_state[l]) {
            memset(st->conv_state[l], 0, (size_t)LFM3_CONV_STATE * LFM3_HIDDEN * sizeof(float));
        }
    }
}

void lfm3_state_free(lfm3_state_t *st) {
    if (!st) return;
    if (st->dsp_ring_active && st->acts_sess) {
        hexrex_sess_unbind_ring(st->acts_sess);
    }
    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        free(st->k_cache[l]);
        free(st->v_cache[l]);
        free(st->tree_bx[l]);
        free(st->tree_k[l]);
        free(st->tree_v[l]);
    }
    free(st->tap_hidden);
    free(st->buf_gate);
    free(st->buf_logits);
    if (st->acts_arena) {
        if (st->acts_sess) {
            hexrex_sess_free_shared(st->acts_sess, st->acts_arena, st->acts_bytes);
        } else {
            free(st->acts_arena);
        }
    }
    memset(st, 0, sizeof(*st));
}

static inline void precompute_rope_cs(float *cos_out, float *sin_out, const float *inv_freq, uint32_t pos,
                                      uint32_t half_dim) {
    const float p = (float)pos;
    for (uint32_t i = 0; i < half_dim; ++i) {
        const float f = inv_freq[i];
        if (f == 0.0f) {
            cos_out[i] = 1.0f;
            sin_out[i] = 0.0f;
        } else {
            const float ang = p * f;
            cos_out[i] = cosf(ang);
            sin_out[i] = sinf(ang);
        }
    }
}

static inline void apply_rope_neox_precomp(float *restrict vec, const float *restrict c, const float *restrict s,
                                           uint32_t half_dim) {
    for (uint32_t i = 0; i < half_dim; ++i) {
        const float x0 = vec[i];
        const float x1 = vec[i + half_dim];
        vec[i] = x0 * c[i] - x1 * s[i];
        vec[i + half_dim] = x1 * c[i] + x0 * s[i];
    }
}

typedef struct {
    const lfm3_state_t *st;
    const lfm3_layer_w_t *lw;
    const uint32_t *pos_ids;
    const int32_t *parent_idx;
    uint32_t l;
    uint32_t M;
    bool tree_mode;
    float attn_scale;
} lfm3_attn_job_t;

static void lfm3_attn_worker(uint32_t idx_start, uint32_t idx_end, void *arg) {
    const lfm3_attn_job_t *j = (const lfm3_attn_job_t *)arg;
    const lfm3_state_t *st = j->st;
    const lfm3_layer_w_t *lw = j->lw;
    const uint32_t l = j->l;
    const uint32_t kv_dim = LFM3_KV_HEADS * LFM3_HEAD_DIM;
    const float attn_scale = j->attn_scale;
    const uint32_t max_keys = st->cur_pos + j->M;

    float stack_scores[4096];
    float *scores = (max_keys <= 4096u) ? stack_scores : (float *)malloc((size_t)max_keys * sizeof(float));
    if (!scores) return;

    for (uint32_t idx = idx_start; idx < idx_end; ++idx) {
        const uint32_t r = idx / LFM3_HEADS;
        const uint32_t h = idx % LFM3_HEADS;
        const uint32_t pos_r = j->pos_ids[r];
        const uint32_t min_pos = (lw->type == 2u && pos_r >= LFM3_SLIDING_WIN) ? (pos_r - (LFM3_SLIDING_WIN - 1u)) : 0u;
        const uint32_t kvh = h >> 2;
        const float *qh = st->buf_q + (size_t)r * LFM3_HIDDEN + h * LFM3_HEAD_DIM;
        float *oh = st->buf_norm + (size_t)r * LFM3_HIDDEN + h * LFM3_HEAD_DIM;
        const float gate = 1.0f / (1.0f + expf(-st->buf_gate[(size_t)r * LFM3_HEADS + h]));

        float max_s = -1e30f;
        uint32_t n_keys = 0u;

        if (!j->tree_mode) {
            const uint32_t end_p = pos_r + 1u;
            for (uint32_t p = min_pos; p < end_p; ++p) {
                const uint16_t *kp = st->k_cache[l] + (size_t)p * kv_dim + kvh * LFM3_HEAD_DIM;
                float s = hexrex_dot_f32_f16(qh, kp, LFM3_HEAD_DIM) * attn_scale;
                scores[n_keys++] = s;
                if (s > max_s) max_s = s;
            }
            double sum_e = 0.0;
            for (uint32_t i = 0; i < n_keys; ++i) {
                float e = expf(scores[i] - max_s);
                scores[i] = e;
                sum_e += (double)e;
            }
            const float inv_sum = gate / (float)sum_e;
            memset(oh, 0, LFM3_HEAD_DIM * sizeof(float));
            for (uint32_t i = 0; i < n_keys; ++i) {
                const float w = scores[i] * inv_sum;
                const uint16_t *vp = st->v_cache[l] + (size_t)(min_pos + i) * kv_dim + kvh * LFM3_HEAD_DIM;
                hexrex_axpy_f32_f16(oh, w, vp, LFM3_HEAD_DIM);
            }
        } else {
            int32_t anc_nodes[64];
            uint32_t num_anc = 0u;
            int32_t cur = (int32_t)r;
            while (cur >= 0 && num_anc < 64u) {
                if (j->pos_ids[cur] >= min_pos) anc_nodes[num_anc++] = cur;
                cur = j->parent_idx[cur];
            }
            for (uint32_t a = 0; a < num_anc / 2u; ++a) {
                int32_t tmp = anc_nodes[a];
                anc_nodes[a] = anc_nodes[num_anc - 1u - a];
                anc_nodes[num_anc - 1u - a] = tmp;
            }
            const uint32_t c_start = (min_pos < st->cur_pos) ? min_pos : st->cur_pos;
            const uint32_t c_cnt = st->cur_pos - c_start;
            for (uint32_t i = 0; i < c_cnt; ++i) {
                const uint16_t *kp = st->k_cache[l] + (size_t)(c_start + i) * kv_dim + kvh * LFM3_HEAD_DIM;
                float s = hexrex_dot_f32_f16(qh, kp, LFM3_HEAD_DIM) * attn_scale;
                scores[n_keys++] = s;
                if (s > max_s) max_s = s;
            }
            for (uint32_t a = 0; a < num_anc; ++a) {
                const uint16_t *kp = st->tree_k[l] + (size_t)anc_nodes[a] * kv_dim + kvh * LFM3_HEAD_DIM;
                float s = hexrex_dot_f32_f16(qh, kp, LFM3_HEAD_DIM) * attn_scale;
                scores[n_keys++] = s;
                if (s > max_s) max_s = s;
            }
            double sum_e = 0.0;
            for (uint32_t i = 0; i < n_keys; ++i) {
                float e = expf(scores[i] - max_s);
                scores[i] = e;
                sum_e += (double)e;
            }
            const float inv_sum = gate / (float)sum_e;
            memset(oh, 0, LFM3_HEAD_DIM * sizeof(float));
            for (uint32_t i = 0; i < c_cnt; ++i) {
                const float w = scores[i] * inv_sum;
                const uint16_t *vp = st->v_cache[l] + (size_t)(c_start + i) * kv_dim + kvh * LFM3_HEAD_DIM;
                hexrex_axpy_f32_f16(oh, w, vp, LFM3_HEAD_DIM);
            }
            for (uint32_t a = 0; a < num_anc; ++a) {
                const float w = scores[c_cnt + a] * inv_sum;
                const uint16_t *vp = st->tree_v[l] + (size_t)anc_nodes[a] * kv_dim + kvh * LFM3_HEAD_DIM;
                hexrex_axpy_f32_f16(oh, w, vp, LFM3_HEAD_DIM);
            }
        }
    }
    if (scores != stack_scores) free(scores);
}

typedef struct {
    float *ffn1;
    const float *ffn3;
    uint32_t inter;
} lfm3_swiglu_job_t;

static void lfm3_swiglu_worker(uint32_t r_start, uint32_t r_end, void *arg) {
    const lfm3_swiglu_job_t *j = (const lfm3_swiglu_job_t *)arg;
    for (uint32_t r = r_start; r < r_end; ++r) {
        float *restrict f1 = j->ffn1 + (size_t)r * j->inter;
        const float *restrict f3 = j->ffn3 + (size_t)r * j->inter;
        for (uint32_t i = 0; i < j->inter; ++i) {
            f1[i] = hexrex_silu_f32(f1[i]) * f3[i];
        }
    }
}

static int tap_slot_for_layer(uint32_t l) {
    for (int t = 0; t < (int)LFM3_NUM_TAPS; ++t) {
        if (LFM3_TAP_LAYERS[t] == l) return t;
    }
    return -1;
}

static int lfm3_ring_conv_full_layer(const lfm3_model_t *m, const lfm3_state_t *st, const lfm3_layer_w_t *lw,
                                     uint32_t l, uint32_t M, float eps, bool dsp_h_hot, bool need_host_read) {
    const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;
    hexrex_cmd_t cmds[11];
    cmds[0] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_h, lfm3_w_off(m, lw->operator_norm), st->off_norm, eps,
                               (dsp_h_hot ? HEXREX_FLAG_SKIP_CACHE_INVAL : 0u) | HEXREX_FLAG_SKIP_CACHE_FLUSH);
    cmds[1] = make_linear_cmd(M, st->off_norm, &lw->conv_in_proj, st->off_bcx, mid);

    memset(&cmds[2], 0, sizeof(cmds[2]));
    cmds[2].opcode = HEXREX_OP_SHORTCONV7_HVX;
    cmds[2].flags = mid;
    cmds[2].m = M;
    cmds[2].n = LFM3_HIDDEN;
    cmds[2].k = LFM3_HIDDEN;
    cmds[2].a_va = st->off_bcx;
    cmds[2].b_va = m->conv_w_tap_off[l];
    cmds[2].c_va = st->off_norm;
    cmds[2].d_va = st->off_conv_state[l];

    cmds[3] = make_linear_cmd(M, st->off_norm, &lw->conv_out_proj, st->off_op, mid);
    cmds[4] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_op, lfm3_w_off(m, lw->post_operator_norm), st->off_h, eps,
                               HEXREX_FLAG_FUSE_RESIDUAL | mid);
    cmds[5] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_h, lfm3_w_off(m, lw->ffn_norm), st->off_norm, eps, mid);
    cmds[6] = make_linear_cmd(M, st->off_norm, &lw->w1, st->off_ffn1, mid);
    cmds[7] = make_linear_cmd(M, st->off_norm, &lw->w3, st->off_ffn3, mid);

    memset(&cmds[8], 0, sizeof(cmds[8]));
    cmds[8].opcode = HEXREX_OP_SWIGLU_HVX;
    cmds[8].flags = mid;
    cmds[8].m = M;
    cmds[8].n = LFM3_INTER;
    cmds[8].k = LFM3_INTER;
    cmds[8].a_va = st->off_ffn1;
    cmds[8].b_va = st->off_ffn3;
    cmds[8].c_va = st->off_ffn1;

    cmds[9] = make_linear_cmd(M, st->off_ffn1, &lw->w2, st->off_op, mid);
    cmds[10] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_op, lfm3_w_off(m, lw->post_ffn_norm), st->off_h, eps,
                                HEXREX_FLAG_FUSE_RESIDUAL | HEXREX_FLAG_SKIP_CACHE_INVAL |
                                    (need_host_read ? 0u : HEXREX_FLAG_SKIP_CACHE_FLUSH));
    return hexrex_sess_ring_exec_batch(m->dsp, cmds, NULL, 11u);
}

static int lfm3_ring_postop_ffn_batch(const lfm3_model_t *m, const lfm3_state_t *st, const lfm3_layer_w_t *lw,
                                      const hxr_tensor_t *out_proj, uint32_t M, float eps, bool need_host_read) {
    const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;
    hexrex_cmd_t cmds[8];
    cmds[0] = make_linear_cmd(M, st->off_norm, out_proj, st->off_op, HEXREX_FLAG_SKIP_CACHE_FLUSH);
    cmds[1] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_op, lfm3_w_off(m, lw->post_operator_norm), st->off_h, eps,
                               HEXREX_FLAG_FUSE_RESIDUAL | mid);
    cmds[2] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_h, lfm3_w_off(m, lw->ffn_norm), st->off_norm, eps, mid);
    cmds[3] = make_linear_cmd(M, st->off_norm, &lw->w1, st->off_ffn1, mid);
    cmds[4] = make_linear_cmd(M, st->off_norm, &lw->w3, st->off_ffn3, mid);

    memset(&cmds[5], 0, sizeof(cmds[5]));
    cmds[5].opcode = HEXREX_OP_SWIGLU_HVX;
    cmds[5].flags = mid;
    cmds[5].m = M;
    cmds[5].n = LFM3_INTER;
    cmds[5].k = LFM3_INTER;
    cmds[5].a_va = st->off_ffn1;
    cmds[5].b_va = st->off_ffn3;
    cmds[5].c_va = st->off_ffn1;

    cmds[6] = make_linear_cmd(M, st->off_ffn1, &lw->w2, st->off_op, mid);
    cmds[7] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_op, lfm3_w_off(m, lw->post_ffn_norm), st->off_h, eps,
                               HEXREX_FLAG_FUSE_RESIDUAL | HEXREX_FLAG_SKIP_CACHE_INVAL |
                                   (need_host_read ? 0u : HEXREX_FLAG_SKIP_CACHE_FLUSH));
    return hexrex_sess_ring_exec_batch(m->dsp, cmds, NULL, 8u);
}

static bool lfm3_layer_is_ring_ready(const lfm3_layer_w_t *lw) {
    if (!tensor_is_ring_linear(&lw->w1) || !tensor_is_ring_linear(&lw->w2) || !tensor_is_ring_linear(&lw->w3)) {
        return false;
    }
    if (lw->type == 0u) {
        return tensor_is_ring_linear(&lw->conv_in_proj) && tensor_is_ring_linear(&lw->conv_out_proj);
    }
    return tensor_is_ring_linear(&lw->q_proj) && tensor_is_ring_linear(&lw->k_proj) &&
           tensor_is_ring_linear(&lw->v_proj) && tensor_is_ring_linear(&lw->o_proj);
}

/* Unified core forward kernel for both sequential (tree_mode=false) and DFlash2 tree (tree_mode=true) */
static int lfm3_forward_core(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens,
                             const uint32_t *pos_ids,     /* length M */
                             const int32_t *parent_idx,  /* NULL for sequential; length M for tree mode */
                             uint32_t M, bool tree_mode, bool compute_all_logits, bool capture_taps,
                             float *out_logits) {
    if (!m || !st || !tokens || M == 0 || M > st->max_batch) return HEXREX_ERR_INVALID;
    if (!tree_mode && st->cur_pos + M > st->max_seq) return HEXREX_ERR_INVALID;

    const float eps = m->hxr.hdr.norm_eps;
    const float attn_scale = 1.0f / sqrtf((float)LFM3_HEAD_DIM);
    const uint32_t kv_dim = LFM3_KV_HEADS * LFM3_HEAD_DIM; /* 512 */

    /* 1. Token embeddings */
    for (uint32_t r = 0; r < M; ++r) {
        if (hexrex_embed_lookup(&m->embed_tokens, (uint32_t)tokens[r], st->buf_h + (size_t)r * LFM3_HIDDEN) !=
            HEXREX_OK) {
            return HEXREX_ERR_INVALID;
        }
    }

    /* 2. 24-layer LFM3 Tri-Hybrid Backbone */
    bool dsp_h_hot = false;
    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        const lfm3_layer_w_t *lw = &m->layers[l];
        const bool ring_layer = st->dsp_ring_active && lfm3_layer_is_ring_ready(lw);
        const bool is_tap = capture_taps && (tap_slot_for_layer(l) >= 0);
        const bool next_is_conv_seq = !tree_mode && (l + 1u < LFM3_NUM_LAYERS) && (m->layers[l + 1u].type == 0u) &&
                                      st->dsp_ring_active && lfm3_layer_is_ring_ready(&m->layers[l + 1u]);
        const bool need_host_read = (l + 1u == LFM3_NUM_LAYERS) || is_tap || !next_is_conv_seq;

        if (ring_layer && lw->type == 0u && !tree_mode) {
            /* Full 11-op fused Conv + SwiGLU layer on Hexagon v81 CDSP (1 ring batch, 0 FastRPC RPCs!) */
            int rc = lfm3_ring_conv_full_layer(m, st, lw, l, M, eps, dsp_h_hot, need_host_read);
            if (rc != HEXREX_OK) return rc;
            dsp_h_hot = !need_host_read;
            goto layer_capture_taps;
        }

        if (ring_layer && lw->type == 0u && tree_mode) {
            /* Tree-mode Conv: 2-op DSP pre-op + host tree ShortConv-7 + 8-op DSP post-op+FFN */
            hexrex_cmd_t pre[2];
            pre[0] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_h, lfm3_w_off(m, lw->operator_norm), st->off_norm, eps,
                                      (dsp_h_hot ? HEXREX_FLAG_SKIP_CACHE_INVAL : 0u) | HEXREX_FLAG_SKIP_CACHE_FLUSH);
            pre[1] = make_linear_cmd(M, st->off_norm, &lw->conv_in_proj, st->off_bcx, HEXREX_FLAG_SKIP_CACHE_INVAL);
            int rc = hexrex_sess_ring_exec_batch(m->dsp, pre, NULL, 2u);
            if (rc != HEXREX_OK) return rc;

            const float *cstate = st->conv_state[l];
            float *tbx = st->tree_bx[l];
            for (uint32_t r = 0; r < M; ++r) {
                const float *bcx = st->buf_bcx + (size_t)r * (3u * LFM3_HIDDEN);
                const float *B = bcx;
                const float *X = bcx + 2u * LFM3_HIDDEN;
                float *bx_dst = tbx + (size_t)r * LFM3_HIDDEN;
                for (uint32_t d = 0; d < LFM3_HIDDEN; ++d) bx_dst[d] = B[d] * X[d];
            }
            for (uint32_t r = 0; r < M; ++r) {
                const float *bcx = st->buf_bcx + (size_t)r * (3u * LFM3_HIDDEN);
                const float *C = bcx + LFM3_HIDDEN;
                const float *bx0 = tbx + (size_t)r * LFM3_HIDDEN;
                float *y_pre = st->buf_norm + (size_t)r * LFM3_HIDDEN;
                const float *taps[6];
                int32_t cur = parent_idx[r];
                int cache_back = 0;
                for (int k = 5; k >= 0; --k) {
                    if (cur >= 0) {
                        taps[k] = tbx + (size_t)cur * LFM3_HIDDEN;
                        cur = parent_idx[cur];
                    } else {
                        int cs_idx = 5 - cache_back;
                        taps[k] = (cs_idx >= 0) ? (cstate + (size_t)cs_idx * LFM3_HIDDEN) : NULL;
                        cache_back++;
                    }
                }
                for (uint32_t d = 0; d < LFM3_HIDDEN; ++d) {
                    const float *w = lw->conv_weight + (size_t)d * 7u;
                    float acc = (taps[0] ? taps[0][d] * w[0] : 0.0f) + (taps[1] ? taps[1][d] * w[1] : 0.0f) +
                                (taps[2] ? taps[2][d] * w[2] : 0.0f) + (taps[3] ? taps[3][d] * w[3] : 0.0f) +
                                (taps[4] ? taps[4][d] * w[4] : 0.0f) + (taps[5] ? taps[5][d] * w[5] : 0.0f) +
                                bx0[d] * w[6];
                    y_pre[d] = C[d] * acc;
                }
            }
            rc = lfm3_ring_postop_ffn_batch(m, st, lw, &lw->conv_out_proj, M, eps, true);
            if (rc != HEXREX_OK) return rc;
            dsp_h_hot = false;
            goto layer_capture_taps;
        }

        if (ring_layer && lw->type != 0u) {
            /* Attention layer: 4-op DSP pre-op + host gate/RoPE/GQA + 8-op DSP post-op+FFN */
            const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;
            hexrex_cmd_t pre[4];
            pre[0] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_h, lfm3_w_off(m, lw->operator_norm), st->off_norm, eps,
                                      (dsp_h_hot ? HEXREX_FLAG_SKIP_CACHE_INVAL : 0u) | HEXREX_FLAG_SKIP_CACHE_FLUSH);
            pre[1] = make_linear_cmd(M, st->off_norm, &lw->q_proj, st->off_q, mid);
            pre[2] = make_linear_cmd(M, st->off_norm, &lw->k_proj, st->off_k, mid);
            pre[3] = make_linear_cmd(M, st->off_norm, &lw->v_proj, st->off_v, HEXREX_FLAG_SKIP_CACHE_INVAL);
            int rc = hexrex_sess_ring_exec_batch(m->dsp, pre, NULL, 4u);
            if (rc != HEXREX_OK) return rc;

            hexrex_linear_f32(NULL, st->buf_norm, &lw->gate_proj, st->buf_gate, M);
            const float *inv_freq = (lw->type == 1u) ? m->inv_freq_full : m->inv_freq_sliding;
            for (uint32_t r = 0; r < M; ++r) {
                const uint32_t pos = pos_ids[r];
                float rope_c[LFM3_HEAD_DIM / 2u], rope_s[LFM3_HEAD_DIM / 2u];
                precompute_rope_cs(rope_c, rope_s, inv_freq, pos, LFM3_HEAD_DIM / 2u);

                float *qr = st->buf_q + (size_t)r * LFM3_HIDDEN;
                float *kr = st->buf_k + (size_t)r * kv_dim;
                const float *vr = st->buf_v + (size_t)r * kv_dim;

                for (uint32_t h = 0; h < LFM3_HEADS; ++h) {
                    float *qh = qr + h * LFM3_HEAD_DIM;
                    hexrex_rmsnorm_f32(qh, qh, lw->q_norm, LFM3_HEAD_DIM, eps);
                    apply_rope_neox_precomp(qh, rope_c, rope_s, LFM3_HEAD_DIM / 2u);
                }

                uint16_t *k_dst =
                    tree_mode ? (st->tree_k[l] + (size_t)r * kv_dim) : (st->k_cache[l] + (size_t)pos * kv_dim);
                uint16_t *v_dst =
                    tree_mode ? (st->tree_v[l] + (size_t)r * kv_dim) : (st->v_cache[l] + (size_t)pos * kv_dim);

                for (uint32_t kvh = 0; kvh < LFM3_KV_HEADS; ++kvh) {
                    float *kh = kr + kvh * LFM3_HEAD_DIM;
                    hexrex_rmsnorm_f32(kh, kh, lw->k_norm, LFM3_HEAD_DIM, eps);
                    apply_rope_neox_precomp(kh, rope_c, rope_s, LFM3_HEAD_DIM / 2u);
                    uint16_t *kd = k_dst + kvh * LFM3_HEAD_DIM;
                    uint16_t *vd = v_dst + kvh * LFM3_HEAD_DIM;
                    const float *vh = vr + kvh * LFM3_HEAD_DIM;
                    for (uint32_t d = 0; d < LFM3_HEAD_DIM; ++d) {
                        kd[d] = hexrex_f32_to_fp16(kh[d]);
                        vd[d] = hexrex_f32_to_fp16(vh[d]);
                    }
                }
            }

            lfm3_attn_job_t ajob = {st, lw, pos_ids, parent_idx, l, M, tree_mode, attn_scale};
            const uint32_t total_heads = M * LFM3_HEADS;
            if ((uint64_t)total_heads * (st->cur_pos + M) >= 512u) {
                hexrex_parallel_for(total_heads, lfm3_attn_worker, &ajob);
            } else {
                lfm3_attn_worker(0u, total_heads, &ajob);
            }

            rc = lfm3_ring_postop_ffn_batch(m, st, lw, &lw->o_proj, M, eps, need_host_read);
            if (rc != HEXREX_OK) return rc;
            dsp_h_hot = !need_host_read;
            goto layer_capture_taps;
        }

        /* Standard Host CPU path (when CDSP ring is inactive or weights are non-HX4) */
        dsp_h_hot = false;

        /* Pre-operator RMSNorm */
        for (uint32_t r = 0; r < M; ++r) {
            hexrex_rmsnorm_f32(st->buf_norm + (size_t)r * LFM3_HIDDEN, st->buf_h + (size_t)r * LFM3_HIDDEN,
                               lw->operator_norm, LFM3_HIDDEN, eps);
        }

        if (lw->type == 0u) {
            /* ---- Lfm3ShortConv (width 7) ---- */
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->conv_in_proj, st->buf_bcx, M);

            if (!tree_mode) {
                float *cstate = st->conv_state[l]; /* [6][2048] */
                for (uint32_t r = 0; r < M; ++r) {
                    const float *bcx = st->buf_bcx + (size_t)r * (3u * LFM3_HIDDEN);
                    const float *B = bcx;
                    const float *C = bcx + LFM3_HIDDEN;
                    const float *X = bcx + 2u * LFM3_HIDDEN;
                    float *y_pre = st->buf_norm + (size_t)r * LFM3_HIDDEN; /* reuse buf_norm */
                    float bx_cur[LFM3_HIDDEN];

                    for (uint32_t d = 0; d < LFM3_HIDDEN; ++d) {
                        float bx = B[d] * X[d];
                        bx_cur[d] = bx;
                        const float *w = lw->conv_weight + (size_t)d * 7u;
                        float acc = cstate[0u * LFM3_HIDDEN + d] * w[0] + cstate[1u * LFM3_HIDDEN + d] * w[1] +
                                    cstate[2u * LFM3_HIDDEN + d] * w[2] + cstate[3u * LFM3_HIDDEN + d] * w[3] +
                                    cstate[4u * LFM3_HIDDEN + d] * w[4] + cstate[5u * LFM3_HIDDEN + d] * w[5] +
                                    bx * w[6];
                        y_pre[d] = C[d] * acc;
                    }
                    memmove(cstate, cstate + LFM3_HIDDEN, 5u * LFM3_HIDDEN * sizeof(float));
                    memcpy(cstate + 5u * LFM3_HIDDEN, bx_cur, LFM3_HIDDEN * sizeof(float));
                }
            } else {
                /* Tree-aware width-7 causal conv (does NOT mutate committed conv_state!) */
                const float *cstate = st->conv_state[l];
                float *tbx = st->tree_bx[l];
                for (uint32_t r = 0; r < M; ++r) {
                    const float *bcx = st->buf_bcx + (size_t)r * (3u * LFM3_HIDDEN);
                    const float *B = bcx;
                    const float *X = bcx + 2u * LFM3_HIDDEN;
                    float *bx_dst = tbx + (size_t)r * LFM3_HIDDEN;
                    for (uint32_t d = 0; d < LFM3_HIDDEN; ++d) bx_dst[d] = B[d] * X[d];
                }
                for (uint32_t r = 0; r < M; ++r) {
                    const float *bcx = st->buf_bcx + (size_t)r * (3u * LFM3_HIDDEN);
                    const float *C = bcx + LFM3_HIDDEN;
                    const float *bx0 = tbx + (size_t)r * LFM3_HIDDEN;
                    float *y_pre = st->buf_norm + (size_t)r * LFM3_HIDDEN;

                    /* Walk 6 ancestor taps back through tree -> committed conv_state */
                    const float *taps[6];
                    int32_t cur = parent_idx[r];
                    int cache_back = 0;
                    for (int k = 5; k >= 0; --k) {
                        if (cur >= 0) {
                            taps[k] = tbx + (size_t)cur * LFM3_HIDDEN;
                            cur = parent_idx[cur];
                        } else {
                            int cs_idx = 5 - cache_back;
                            taps[k] = (cs_idx >= 0) ? (cstate + (size_t)cs_idx * LFM3_HIDDEN) : NULL;
                            cache_back++;
                        }
                    }

                    for (uint32_t d = 0; d < LFM3_HIDDEN; ++d) {
                        const float *w = lw->conv_weight + (size_t)d * 7u;
                        float acc = (taps[0] ? taps[0][d] * w[0] : 0.0f) + (taps[1] ? taps[1][d] * w[1] : 0.0f) +
                                    (taps[2] ? taps[2][d] * w[2] : 0.0f) + (taps[3] ? taps[3][d] * w[3] : 0.0f) +
                                    (taps[4] ? taps[4][d] * w[4] : 0.0f) + (taps[5] ? taps[5][d] * w[5] : 0.0f) +
                                    bx0[d] * w[6];
                        y_pre[d] = C[d] * acc;
                    }
                }
            }

            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->conv_out_proj, st->buf_op, M);
        } else {
            /* ---- Lfm3Attention (full_attention or sliding_attention W=256) ---- */
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->q_proj, st->buf_q, M);
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->k_proj, st->buf_k, M);
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->v_proj, st->buf_v, M);
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->gate_proj, st->buf_gate, M);

            const float *inv_freq = (lw->type == 1u) ? m->inv_freq_full : m->inv_freq_sliding;

            /* Per-head Q/K RMSNorm + Precomputed-trig FP32 RoPE + KV Cache/Tree Store */
            for (uint32_t r = 0; r < M; ++r) {
                const uint32_t pos = pos_ids[r];
                float rope_c[LFM3_HEAD_DIM / 2u], rope_s[LFM3_HEAD_DIM / 2u];
                precompute_rope_cs(rope_c, rope_s, inv_freq, pos, LFM3_HEAD_DIM / 2u);

                float *qr = st->buf_q + (size_t)r * LFM3_HIDDEN;
                float *kr = st->buf_k + (size_t)r * kv_dim;
                const float *vr = st->buf_v + (size_t)r * kv_dim;

                for (uint32_t h = 0; h < LFM3_HEADS; ++h) {
                    float *qh = qr + h * LFM3_HEAD_DIM;
                    hexrex_rmsnorm_f32(qh, qh, lw->q_norm, LFM3_HEAD_DIM, eps);
                    apply_rope_neox_precomp(qh, rope_c, rope_s, LFM3_HEAD_DIM / 2u);
                }

                uint16_t *k_dst =
                    tree_mode ? (st->tree_k[l] + (size_t)r * kv_dim) : (st->k_cache[l] + (size_t)pos * kv_dim);
                uint16_t *v_dst =
                    tree_mode ? (st->tree_v[l] + (size_t)r * kv_dim) : (st->v_cache[l] + (size_t)pos * kv_dim);

                for (uint32_t kvh = 0; kvh < LFM3_KV_HEADS; ++kvh) {
                    float *kh = kr + kvh * LFM3_HEAD_DIM;
                    hexrex_rmsnorm_f32(kh, kh, lw->k_norm, LFM3_HEAD_DIM, eps);
                    apply_rope_neox_precomp(kh, rope_c, rope_s, LFM3_HEAD_DIM / 2u);
                    uint16_t *kd = k_dst + kvh * LFM3_HEAD_DIM;
                    uint16_t *vd = v_dst + kvh * LFM3_HEAD_DIM;
                    const float *vh = vr + kvh * LFM3_HEAD_DIM;
                    for (uint32_t d = 0; d < LFM3_HEAD_DIM; ++d) {
                        kd[d] = hexrex_f32_to_fp16(kh[d]);
                        vd[d] = hexrex_f32_to_fp16(vh[d]);
                    }
                }
            }

            /* Parallel SIMD GQA Attention (4 query heads per KV head) + per-head sigmoid gate */
            lfm3_attn_job_t ajob = {st, lw, pos_ids, parent_idx, l, M, tree_mode, attn_scale};
            const uint32_t total_heads = M * LFM3_HEADS;
            if ((uint64_t)total_heads * (st->cur_pos + M) >= 512u) {
                hexrex_parallel_for(total_heads, lfm3_attn_worker, &ajob);
            } else {
                lfm3_attn_worker(0u, total_heads, &ajob);
            }

            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->o_proj, st->buf_op, M);
        }

        /* Sandwich post_operator_norm + residual */
        for (uint32_t r = 0; r < M; ++r) {
            float *op = st->buf_op + (size_t)r * LFM3_HIDDEN;
            float *h = st->buf_h + (size_t)r * LFM3_HIDDEN;
            hexrex_rmsnorm_f32(op, op, lw->post_operator_norm, LFM3_HIDDEN, eps);
            for (uint32_t d = 0; d < LFM3_HIDDEN; ++d) h[d] += op[d];
        }

        /* FFN SwiGLU + sandwich post_ffn_norm + residual */
        for (uint32_t r = 0; r < M; ++r) {
            hexrex_rmsnorm_f32(st->buf_norm + (size_t)r * LFM3_HIDDEN, st->buf_h + (size_t)r * LFM3_HIDDEN,
                               lw->ffn_norm, LFM3_HIDDEN, eps);
        }
        hexrex_linear_f32(m->dsp, st->buf_norm, &lw->w1, st->buf_ffn1, M);
        hexrex_linear_f32(m->dsp, st->buf_norm, &lw->w3, st->buf_ffn3, M);
        if (M >= 4u) {
            lfm3_swiglu_job_t sjob = {st->buf_ffn1, st->buf_ffn3, LFM3_INTER};
            hexrex_parallel_for(M, lfm3_swiglu_worker, &sjob);
        } else {
            for (size_t i = 0; i < (size_t)M * LFM3_INTER; ++i) {
                st->buf_ffn1[i] = hexrex_silu_f32(st->buf_ffn1[i]) * st->buf_ffn3[i];
            }
        }
        hexrex_linear_f32(m->dsp, st->buf_ffn1, &lw->w2, st->buf_op, M);
        for (uint32_t r = 0; r < M; ++r) {
            float *op = st->buf_op + (size_t)r * LFM3_HIDDEN;
            float *h = st->buf_h + (size_t)r * LFM3_HIDDEN;
            hexrex_rmsnorm_f32(op, op, lw->post_ffn_norm, LFM3_HIDDEN, eps);
            for (uint32_t d = 0; d < LFM3_HIDDEN; ++d) h[d] += op[d];
        }

    layer_capture_taps:
        /* Capture DFlash2 post-layer tap hidden states at layers {2, 6, 10, 18, 22} */
        if (capture_taps) {
            int tslot = tap_slot_for_layer(l);
            if (tslot >= 0) {
                for (uint32_t r = 0; r < M; ++r) {
                    memcpy(st->tap_hidden + ((size_t)r * LFM3_NUM_TAPS + (size_t)tslot) * LFM3_HIDDEN,
                           st->buf_h + (size_t)r * LFM3_HIDDEN, LFM3_HIDDEN * sizeof(float));
                }
            }
        }
    }

    if (!tree_mode) {
        st->cur_pos += M;
    }

    /* 3. Final embedding_norm + Tied LM Head */
    if (out_logits) {
        if (compute_all_logits) {
            for (uint32_t r = 0; r < M; ++r) {
                hexrex_rmsnorm_f32(st->buf_norm + (size_t)r * LFM3_HIDDEN, st->buf_h + (size_t)r * LFM3_HIDDEN,
                                   m->embedding_norm, LFM3_HIDDEN, eps);
            }
            hexrex_linear_f32(m->dsp, st->buf_norm, &m->embed_tokens, out_logits, M);
        } else {
            hexrex_rmsnorm_f32(st->buf_norm, st->buf_h + (size_t)(M - 1u) * LFM3_HIDDEN, m->embedding_norm, LFM3_HIDDEN,
                               eps);
            hexrex_linear_f32(m->dsp, st->buf_norm, &m->embed_tokens, out_logits, 1u);
        }
    }
    return HEXREX_OK;
}

int lfm3_forward_seq(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens, uint32_t M,
                     bool compute_all_logits, bool capture_taps, float *out_logits) {
    if (!m || !st || !tokens || M == 0) return HEXREX_ERR_INVALID;
    /* Chunk long prompts across st->max_batch automatically */
    uint32_t pos = 0;
    while (pos < M) {
        uint32_t chunk = M - pos;
        if (chunk > st->max_batch) chunk = st->max_batch;
        uint32_t pos_ids[64];
        if (chunk > 64u) chunk = 64u;
        for (uint32_t i = 0; i < chunk; ++i) pos_ids[i] = st->cur_pos + i;
        bool is_last_chunk = (pos + chunk == M);
        float *chunk_logits = NULL;
        if (out_logits) {
            if (compute_all_logits)
                chunk_logits = out_logits + (size_t)pos * LFM3_VOCAB;
            else if (is_last_chunk)
                chunk_logits = out_logits;
        }
        int rc = lfm3_forward_core(m, st, tokens + pos, pos_ids, NULL, chunk, false, compute_all_logits, capture_taps,
                                   chunk_logits);
        if (rc != HEXREX_OK) return rc;
        pos += chunk;
    }
    return HEXREX_OK;
}

int lfm3_forward_tree(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens, const uint32_t *pos_ids,
                      const int32_t *parent_idx, uint32_t M, float *out_logits) {
    return lfm3_forward_core(m, st, tokens, pos_ids, parent_idx, M, true, true, true, out_logits);
}

int lfm3_commit_tree_path(const lfm3_model_t *m, lfm3_state_t *st, const uint32_t *accepted_nodes,
                          uint32_t num_accept) {
    if (!m || !st || !accepted_nodes || num_accept == 0) return HEXREX_ERR_INVALID;
    if (st->cur_pos + num_accept > st->max_seq) return HEXREX_ERR_INVALID;

    const uint32_t kv_dim = LFM3_KV_HEADS * LFM3_HEAD_DIM;
    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        if (m->layers[l].type == 0u) {
            float *cstate = st->conv_state[l];
            const float *tbx = st->tree_bx[l];
            for (uint32_t a = 0; a < num_accept; ++a) {
                uint32_t node = accepted_nodes[a];
                memmove(cstate, cstate + LFM3_HIDDEN, 5u * LFM3_HIDDEN * sizeof(float));
                memcpy(cstate + 5u * LFM3_HIDDEN, tbx + (size_t)node * LFM3_HIDDEN, LFM3_HIDDEN * sizeof(float));
            }
        } else {
            for (uint32_t a = 0; a < num_accept; ++a) {
                uint32_t node = accepted_nodes[a];
                uint32_t dst_pos = st->cur_pos + a;
                memcpy(st->k_cache[l] + (size_t)dst_pos * kv_dim, st->tree_k[l] + (size_t)node * kv_dim,
                       kv_dim * sizeof(uint16_t));
                memcpy(st->v_cache[l] + (size_t)dst_pos * kv_dim, st->tree_v[l] + (size_t)node * kv_dim,
                       kv_dim * sizeof(uint16_t));
            }
        }
    }
    st->cur_pos += num_accept;
    return HEXREX_OK;
}

int32_t lfm3_argmax(const float *logits, uint32_t vocab_size) {
    int32_t best = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = (int32_t)i;
        }
    }
    return best;
}

int lfm3_lm_head(const lfm3_model_t *m, const float *h_norm_mk, float *out_logits_mv, uint32_t M) {
    return hexrex_linear_f32(m->dsp, h_norm_mk, &m->embed_tokens, out_logits_mv, M);
}
