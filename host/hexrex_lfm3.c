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
#include <errno.h>
#include <unistd.h>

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
    return t && t->desc &&
           (t->desc->dtype == HXR_DTYPE_W4A8_V81 || t->desc->dtype == HXR_DTYPE_HX4_V81 ||
            t->desc->dtype == HXR_DTYPE_HX2_V81 || t->desc->dtype == HXR_DTYPE_F16 || t->desc->dtype == HXR_DTYPE_F32);
}

static inline uint32_t lfm3_lm_wgt_flag(const hxr_tensor_t *t) {
    if (!t || !t->desc) return 0u;
    if (t->desc->dtype == HXR_DTYPE_F32) return HEXREX_FLAG_WGT_F32;
    if (t->desc->dtype == HXR_DTYPE_HX4_V81) return HEXREX_FLAG_WGT_HX4;
    if (t->desc->dtype == HXR_DTYPE_HX2_V81) return HEXREX_FLAG_WGT_HX2;
    return 0u;
}

static inline hexrex_cmd_t make_linear_cmd(uint32_t M, uint64_t a_off, const hxr_tensor_t *w, uint64_t c_off,
                                           uint32_t flags) {
    hexrex_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    if (w->desc->dtype == HXR_DTYPE_F32) {
        cmd.opcode = HEXREX_OP_LINEAR_F32_HVX;
    } else if (w->desc->dtype == HXR_DTYPE_W4A8_V81) {
        cmd.opcode = HEXREX_OP_MATMUL_W4A8;
    } else if (w->desc->dtype == HXR_DTYPE_F16) {
        cmd.opcode = HEXREX_OP_LINEAR_F16_HVX;
    } else if (w->desc->dtype == HXR_DTYPE_HX2_V81) {
        cmd.opcode = HEXREX_OP_MATMUL_HX2_HMX;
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

static bool lfm3_layer_is_ring_ready(const lfm3_layer_w_t *lw) {
    if (!tensor_is_ring_linear(&lw->w1) || !tensor_is_ring_linear(&lw->w2) || !tensor_is_ring_linear(&lw->w3)) {
        return false;
    }
    if (lw->type == 0u) {
        return tensor_is_ring_linear(&lw->conv_in_proj) && tensor_is_ring_linear(&lw->conv_out_proj);
    }
    return tensor_is_ring_linear(&lw->q_proj) && tensor_is_ring_linear(&lw->k_proj) &&
           tensor_is_ring_linear(&lw->v_proj) && tensor_is_ring_linear(&lw->o_proj) &&
           tensor_is_ring_linear(&lw->gate_proj);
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

    const size_t tail_bytes = (size_t)LFM3_NUM_LAYERS * LFM3_CONV_WIDTH * LFM3_HIDDEN * sizeof(float) + 1024u;
    int rc = hxr_open_shared(&m->hxr, hxr_path, dsp, tail_bytes);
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

        if (m->hxr.hdr.version == HXR_VERSION_W4A8 &&
            (lw->w1.desc->shape[0] != LFM3_INTER || lw->w1.desc->shape[1] != LFM3_HIDDEN ||
             lw->w3.desc->shape[0] != LFM3_INTER || lw->w3.desc->shape[1] != LFM3_HIDDEN ||
             lw->w2.desc->shape[0] != LFM3_HIDDEN || lw->w2.desc->shape[1] != LFM3_INTER))
            goto fail;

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

    /* Pre-transpose [2048, 7] -> [7, 2048] conv weights + RoPE inv_freq into DMA-BUF tail */
    if (m->hxr.dmabuf_sess != NULL && m->hxr.tail_offset > 0u) {
        const size_t per_layer_bytes = (size_t)LFM3_CONV_WIDTH * LFM3_HIDDEN * sizeof(float);
        uint64_t cur = (uint64_t)m->hxr.tail_offset;
        bool ok = true;
        for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
            if (m->layers[l].type != 0u) continue;
            if (cur + (uint64_t)per_layer_bytes > (uint64_t)m->hxr.dmabuf_size) {
                ok = false;
                break;
            }
            float *dst = (float *)lfm3_arena_ptr(m->hxr.map_base, cur);
            const float *src = m->layers[l].conv_weight;
            for (uint32_t tap = 0u; tap < LFM3_CONV_WIDTH; ++tap) {
                for (uint32_t d = 0u; d < LFM3_HIDDEN; ++d) {
                    dst[(size_t)tap * LFM3_HIDDEN + d] = src[(size_t)d * LFM3_CONV_WIDTH + tap];
                }
            }
            m->conv_w_tap_off[l] = cur;
            cur = lfm3_align128(cur + (uint64_t)per_layer_bytes);
        }
        const size_t freq_bytes = (LFM3_HEAD_DIM / 2u) * sizeof(float);
        if (ok && cur + 2u * lfm3_align128((uint64_t)freq_bytes) <= (uint64_t)m->hxr.dmabuf_size) {
            m->inv_freq_full_off = cur;
            memcpy(lfm3_arena_ptr(m->hxr.map_base, cur), m->inv_freq_full, freq_bytes);
            cur = lfm3_align128(cur + (uint64_t)freq_bytes);
            m->inv_freq_sliding_off = cur;
            memcpy(lfm3_arena_ptr(m->hxr.map_base, cur), m->inv_freq_sliding, freq_bytes);
        } else {
            ok = false;
        }
        m->weights_ring_ready = ok;
    }

    if (m->weights_ring_ready) {
        bool all_ok = tensor_is_ring_linear(&m->embed_tokens);
        for (uint32_t l = 0u; l < LFM3_NUM_LAYERS && all_ok; ++l) {
            if (!lfm3_layer_is_ring_ready(&m->layers[l])) {
                all_ok = false;
                break;
            }
        }
        m->all_layers_ring_ready = all_ok;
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
    st->max_seq = st->resident_seq = max_seq;
    st->max_batch = max_batch;
    st->acts_fd = -1;

    const uint64_t kv_dim = (uint64_t)LFM3_KV_HEADS * LFM3_HEAD_DIM;

    /* Layout ONE contiguous 128B-aligned shared activation+KV+tree+LM-head arena for zero-copy CDSP ring.
     * Keep tree_meta + buf_h contiguous at offset 0 so surgical DCACHE invalidation is 1 tiny sweep! */
    uint64_t cur = 0u;
    st->off_tree_meta = cur;
    cur = lfm3_align128(cur + sizeof(hexrex_tree_meta_t));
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
    cur = lfm3_align128(cur + (uint64_t)max_batch * kv_dim * sizeof(float));
    st->off_v = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * kv_dim * sizeof(float));
    st->off_gate = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_HEADS * sizeof(float));
    st->off_ffn1 = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_INTER * sizeof(float));
    st->off_ffn3 = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_INTER * sizeof(float));
    st->off_tap_hidden = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_NUM_TAPS * LFM3_HIDDEN * sizeof(float));
    st->off_commit_desc = cur;
    cur = lfm3_align128(cur + sizeof(hexrex_commit_tree_desc_t));
    st->off_topk = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * sizeof(hexrex_topk_row_t));
    st->off_topk64 = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * sizeof(hexrex_topk64_row_t));
    st->off_logits = cur;
    cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_VOCAB * sizeof(float));

    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        if (m->layers[l].type == 0u) {
            st->off_conv_state[l] = cur;
            cur = lfm3_align128(cur + (uint64_t)LFM3_CONV_STATE * LFM3_HIDDEN * sizeof(float));
            st->off_tree_bx[l] = cur;
            cur = lfm3_align128(cur + (uint64_t)max_batch * LFM3_HIDDEN * sizeof(float));
        } else {
            st->off_gqa_desc[l] = cur;
            cur = lfm3_align128(cur + sizeof(hexrex_gqa_desc_t));
            st->off_tree_k[l] = cur;
            cur = lfm3_align128(cur + (uint64_t)max_batch * kv_dim * sizeof(uint16_t));
            st->off_tree_v[l] = cur;
            cur = lfm3_align128(cur + (uint64_t)max_batch * kv_dim * sizeof(uint16_t));
        }
    }
    /* Group the 11 K/V pairs so their space can also hold a single
     * 262144-row pair without binding another DMA-BUF. */
    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        if (m->layers[l].type == 0u) continue;
        st->off_k_cache[l] = cur;
        cur = lfm3_align128(cur + (uint64_t)max_seq * kv_dim * sizeof(uint16_t));
        st->off_v_cache[l] = cur;
        cur = lfm3_align128(cur + (uint64_t)max_seq * kv_dim * sizeof(uint16_t));
    }
    st->acts_bytes = (size_t)cur;

    if (m->dsp && m->weights_ring_ready) {
        st->acts_arena = (uint8_t *)hexrex_sess_alloc_shared(m->dsp, st->acts_bytes, &st->acts_fd);
        if (st->acts_arena) {
            memset(st->acts_arena, 0, st->acts_bytes);
            st->acts_sess = m->dsp;
        }
    }
    if (!st->acts_arena) {
        if (posix_memalign((void **)&st->acts_arena, 128u, st->acts_bytes) != 0) goto oom;
        memset(st->acts_arena, 0, st->acts_bytes);
    }

    st->tree_meta = (hexrex_tree_meta_t *)lfm3_arena_ptr(st->acts_arena, st->off_tree_meta);
    st->commit_desc = (hexrex_commit_tree_desc_t *)lfm3_arena_ptr(st->acts_arena, st->off_commit_desc);
    st->buf_h = (float *)lfm3_arena_ptr(st->acts_arena, st->off_h);
    st->buf_norm = (float *)lfm3_arena_ptr(st->acts_arena, st->off_norm);
    st->buf_op = (float *)lfm3_arena_ptr(st->acts_arena, st->off_op);
    st->buf_bcx = (float *)lfm3_arena_ptr(st->acts_arena, st->off_bcx);
    st->buf_q = (float *)lfm3_arena_ptr(st->acts_arena, st->off_q);
    st->buf_k = (float *)lfm3_arena_ptr(st->acts_arena, st->off_k);
    st->buf_v = (float *)lfm3_arena_ptr(st->acts_arena, st->off_v);
    st->buf_gate = (float *)lfm3_arena_ptr(st->acts_arena, st->off_gate);
    st->buf_ffn1 = (float *)lfm3_arena_ptr(st->acts_arena, st->off_ffn1);
    st->buf_ffn3 = (float *)lfm3_arena_ptr(st->acts_arena, st->off_ffn3);
    st->tap_hidden = (float *)lfm3_arena_ptr(st->acts_arena, st->off_tap_hidden);
    st->buf_topk = (hexrex_topk_row_t *)lfm3_arena_ptr(st->acts_arena, st->off_topk);
    st->buf_topk64 = (hexrex_topk64_row_t *)lfm3_arena_ptr(st->acts_arena, st->off_topk64);
    st->buf_logits = (float *)lfm3_arena_ptr(st->acts_arena, st->off_logits);

    uint32_t c_idx = 0u, a_idx = 0u;
    const float eps = m->hxr.hdr.norm_eps;
    const float attn_scale = 1.0f / sqrtf((float)LFM3_HEAD_DIM);
    st->commit_desc->conv_dim = LFM3_HIDDEN;
    st->commit_desc->kv_row_bytes = (uint32_t)(kv_dim * sizeof(uint16_t));

    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        if (m->layers[l].type == 0u) {
            st->conv_state[l] = (float *)lfm3_arena_ptr(st->acts_arena, st->off_conv_state[l]);
            st->tree_bx[l] = (float *)lfm3_arena_ptr(st->acts_arena, st->off_tree_bx[l]);
            st->commit_desc->conv_state_off[c_idx] = st->off_conv_state[l];
            st->commit_desc->tree_bx_off[c_idx] = st->off_tree_bx[l];
            c_idx++;
        } else {
            st->k_cache[l] = (uint16_t *)lfm3_arena_ptr(st->acts_arena, st->off_k_cache[l]);
            st->v_cache[l] = (uint16_t *)lfm3_arena_ptr(st->acts_arena, st->off_v_cache[l]);
            st->tree_k[l] = (uint16_t *)lfm3_arena_ptr(st->acts_arena, st->off_tree_k[l]);
            st->tree_v[l] = (uint16_t *)lfm3_arena_ptr(st->acts_arena, st->off_tree_v[l]);
            st->commit_desc->k_cache_off[a_idx] = st->off_k_cache[l];
            st->commit_desc->v_cache_off[a_idx] = st->off_v_cache[l];
            st->commit_desc->tree_k_off[a_idx] = st->off_tree_k[l];
            st->commit_desc->tree_v_off[a_idx] = st->off_tree_v[l];
            a_idx++;

            {
                hexrex_gqa_desc_t *gd = (hexrex_gqa_desc_t *)lfm3_arena_ptr(st->acts_arena, st->off_gqa_desc[l]);
                memset(gd, 0, sizeof(*gd));
                gd->sliding_win = (m->layers[l].type == 2u) ? LFM3_SLIDING_WIN : 0u;
                if (!m->weights_ring_ready) continue;
                gd->q_off = st->off_q;
                gd->k_off = st->off_k;
                gd->v_off = st->off_v;
                gd->gate_off = st->off_gate;
                gd->out_off = st->off_norm;
                gd->k_cache_off = st->off_k_cache[l];
                gd->v_cache_off = st->off_v_cache[l];
                gd->tree_k_off = st->off_tree_k[l];
                gd->tree_v_off = st->off_tree_v[l];
                gd->tree_meta_off = st->off_tree_meta;
                gd->q_norm_w_off = lfm3_w_off(m, m->layers[l].q_norm);
                gd->k_norm_w_off = lfm3_w_off(m, m->layers[l].k_norm);
                gd->inv_freq_w_off = (m->layers[l].type == 1u) ? m->inv_freq_full_off : m->inv_freq_sliding_off;
                gd->num_heads = LFM3_HEADS;
                gd->num_kv_heads = LFM3_KV_HEADS;
                gd->head_dim = LFM3_HEAD_DIM;
                gd->norm_eps = eps;
                gd->attn_scale = attn_scale;
            }
        }
    }
    st->commit_desc->num_conv_layers = c_idx;
    st->commit_desc->num_attn_layers = a_idx;

    /* Bind persistent SPSC ring worker Slot 0 over DMA-BUF weights + activation arenas */
    if (st->acts_sess && m->weights_ring_ready) {
        if (hexrex_sess_bind_arena(m->dsp, 0u, m->hxr.map_base, m->hxr.dmabuf_fd, (uint64_t)m->hxr.dmabuf_size,
                                   st->acts_arena, st->acts_fd, (uint64_t)st->acts_bytes) == HEXREX_OK) {
            st->dsp_ring_active = true;
            st->needs_full_inval = true;
        }
    }
    return HEXREX_OK;

oom:
    lfm3_state_free(st);
    return HEXREX_ERR_NOMEM;
}

#define KV_ROW_BYTES (LFM3_KV_HEADS * LFM3_HEAD_DIM * sizeof(uint16_t))

/* Stop using separate K/V pairs only when a request outgrows resident memory.
 * Both layouts use absolute positions on the DSP, including RoPE and sliding
 * attention. Only the backing file wraps sliding rows. No KV requantization. */
static void kv_layout(lfm3_state_t *st, uint32_t limit, bool paged) {
    uint64_t base = 0;
    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        if (!st->off_k_cache[l]) continue;
        if (!base) base = st->off_k_cache[l];
        uint64_t k = paged ? base : st->off_k_cache[l];
        uint64_t v = paged ? base + limit * KV_ROW_BYTES : st->off_v_cache[l];
        st->k_cache[l] = lfm3_arena_ptr(st->acts_arena, k);
        st->v_cache[l] = lfm3_arena_ptr(st->acts_arena, v);
        hexrex_gqa_desc_t *gd = lfm3_arena_ptr(st->acts_arena, st->off_gqa_desc[l]);
        gd->k_cache_off = k;
        gd->v_cache_off = v;
    }
    st->max_seq = limit;
    st->paged = paged;
    st->needs_full_inval = true;
}

static int kv_io(lfm3_state_t *st, uint32_t l, bool sliding, uint32_t start, uint32_t end, bool save) {
    if (sliding && end - start > LFM3_SLIDING_WIN) start = end - LFM3_SLIDING_WIN;
    for (uint32_t side = 0; side < 2; ++side) {
        uint8_t *data = (uint8_t *)(side ? st->v_cache[l] : st->k_cache[l]);
        off_t base = (off_t)(2 * l + side) * LFM3_CONTEXT * KV_ROW_BYTES;
        for (uint32_t row = start; row < end;) {
            uint32_t slot = sliding ? row % LFM3_SLIDING_WIN : row;
            uint32_t count = end - row;
            if (sliding && count > LFM3_SLIDING_WIN - slot) count = LFM3_SLIDING_WIN - slot;
            size_t remaining = count * KV_ROW_BYTES;
            off_t offset = base + slot * KV_ROW_BYTES;
            uint8_t *ptr = data + row * KV_ROW_BYTES;
            while (remaining) {
                ssize_t n =
                    save ? pwrite(st->kv_file, ptr, remaining, offset) : pread(st->kv_file, ptr, remaining, offset);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) return HEXREX_ERR_IO;
                remaining -= (size_t)n;
                offset += n;
                ptr += n;
            }
            row += count;
        }
    }
    return HEXREX_OK;
}

int lfm3_state_page_kv(lfm3_state_t *st, uint32_t limit) {
    if (!st || !st->acts_arena || st->paged || limit <= st->resident_seq || limit > LFM3_CONTEXT)
        return HEXREX_ERR_INVALID;
    uint32_t first = 0;
    while (first < LFM3_NUM_LAYERS && !st->off_k_cache[first]) ++first;
    if (first == LFM3_NUM_LAYERS || st->off_k_cache[first] + 2 * limit * KV_ROW_BYTES > st->acts_bytes)
        return HEXREX_ERR_NOMEM;
    if (st->cur_pos && st->dsp_ring_active) {
        /* Publish dirty KV and conv lines before reusing the resident arena. */
        hexrex_cmd_t flush = {.opcode = HEXREX_OP_NOP, .flags = HEXREX_FLAG_SKIP_CACHE_INVAL};
        int rc = hexrex_sess_ring_exec_batch(st->acts_sess, &flush, NULL, 1u);
        if (rc != HEXREX_OK) return rc;
    }
#ifdef __ANDROID__
    char tmp[] = "/data/local/tmp/hexrex-kv-XXXXXX";
#else
    char tmp[] = "/tmp/hexrex-kv-XXXXXX";
#endif
    st->kv_file = mkstemp(tmp);
    if (st->kv_file < 0) return HEXREX_ERR_IO;
    if (unlink(tmp) != 0) {
        close(st->kv_file);
        return HEXREX_ERR_IO;
    }
    for (uint32_t l = first; l < LFM3_NUM_LAYERS && st->cur_pos; ++l) {
        if (!st->off_k_cache[l]) continue;
        hexrex_gqa_desc_t *gd = lfm3_arena_ptr(st->acts_arena, st->off_gqa_desc[l]);
        if (kv_io(st, l, gd->sliding_win != 0, 0, st->cur_pos, true) != HEXREX_OK) {
            close(st->kv_file);
            return HEXREX_ERR_IO;
        }
    }
    kv_layout(st, limit, true);
    return HEXREX_OK;
}

void lfm3_state_reset(lfm3_state_t *st) {
    if (!st) return;
    if (st->paged) {
        close(st->kv_file);
        kv_layout(st, st->resident_seq, false);
    }
    st->cur_pos = 0;
    st->needs_full_inval = true;
    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        if (st->conv_state[l]) {
            memset(st->conv_state[l], 0, (size_t)LFM3_CONV_STATE * LFM3_HIDDEN * sizeof(float));
        }
    }
}

void lfm3_state_free(lfm3_state_t *st) {
    if (!st) return;
    if (st->paged) close(st->kv_file);
    if (st->dsp_ring_active && st->acts_sess) {
        hexrex_sess_unbind_arena(st->acts_sess, 0u);
    }
    if (st->acts_arena) {
        if (st->acts_sess) {
            hexrex_sess_free_shared(st->acts_sess, st->acts_arena, st->acts_bytes);
        } else {
            free(st->acts_arena);
        }
    }
    memset(st, 0, sizeof(*st));
}

int lfm3_prefix_snap_init(lfm3_prefix_snap_t *snap, uint32_t max_tokens, bool store_logits) {
    if (!snap || max_tokens == 0u) return HEXREX_ERR_INVALID;
    memset(snap, 0, sizeof(*snap));
    snap->max_tokens = max_tokens;
    snap->tokens = (int32_t *)calloc(max_tokens, sizeof(int32_t));
    snap->conv_snap = (float *)calloc((size_t)LFM3_NUM_CONV_LAYERS * LFM3_CONV_STATE * LFM3_HIDDEN, sizeof(float));
    if (store_logits) snap->last_logits = (float *)calloc(LFM3_VOCAB, sizeof(float));
    if (!snap->tokens || !snap->conv_snap || (store_logits && !snap->last_logits)) {
        lfm3_prefix_snap_free(snap);
        return HEXREX_ERR_NOMEM;
    }
    return HEXREX_OK;
}

void lfm3_prefix_snap_free(lfm3_prefix_snap_t *snap) {
    if (!snap) return;
    free(snap->tokens);
    free(snap->conv_snap);
    free(snap->last_logits);
    memset(snap, 0, sizeof(*snap));
}

int lfm3_state_save_snap(const lfm3_model_t *m, const lfm3_state_t *st, const int32_t *tokens, uint32_t n_tokens,
                         const float *last_logits, lfm3_prefix_snap_t *snap) {
    if (!m || !st || st->paged || !tokens || !snap || !snap->tokens || !snap->conv_snap) return HEXREX_ERR_INVALID;
    if (n_tokens == 0u || n_tokens > snap->max_tokens || n_tokens != st->cur_pos) return HEXREX_ERR_INVALID;
    /* Ensure DSP conv_state is flushed to host DMA-BUF before copying if ring-active! */
    if (st->dsp_ring_active && m->dsp) {
        hexrex_cmd_t flush_cmd;
        memset(&flush_cmd, 0, sizeof(flush_cmd));
        flush_cmd.opcode = HEXREX_OP_NOP;
        flush_cmd.flags = HEXREX_FLAG_SKIP_CACHE_INVAL;
        flush_cmd.c_va = 0u;
        flush_cmd.sync_out_bytes = 0u; /* Full acts_arena DCACHE flush */
        (void)hexrex_sess_ring_exec_batch(m->dsp, &flush_cmd, NULL, 1u);
    }
    memcpy(snap->tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    uint32_t c_idx = 0u;
    const size_t layer_elems = (size_t)LFM3_CONV_STATE * LFM3_HIDDEN;
    for (uint32_t l = 0u; l < LFM3_NUM_LAYERS && c_idx < LFM3_NUM_CONV_LAYERS; ++l) {
        if (m->layers[l].type == 0u && st->conv_state[l]) {
            memcpy(snap->conv_snap + (size_t)c_idx * layer_elems, st->conv_state[l], layer_elems * sizeof(float));
            c_idx++;
        }
    }
    snap->cur_pos = n_tokens;
    snap->has_last_logits = false;
    if (last_logits && snap->last_logits) {
        memcpy(snap->last_logits, last_logits, LFM3_VOCAB * sizeof(float));
        snap->has_last_logits = true;
    }
    snap->valid = true;
    return HEXREX_OK;
}

int lfm3_state_restore_snap(const lfm3_model_t *m, lfm3_state_t *st, const lfm3_prefix_snap_t *snap) {
    if (!m || !st || st->paged || !snap || !snap->valid || snap->cur_pos > st->max_seq) return HEXREX_ERR_INVALID;
    uint32_t c_idx = 0u;
    const size_t layer_elems = (size_t)LFM3_CONV_STATE * LFM3_HIDDEN;
    for (uint32_t l = 0u; l < LFM3_NUM_LAYERS && c_idx < LFM3_NUM_CONV_LAYERS; ++l) {
        if (m->layers[l].type == 0u && st->conv_state[l]) {
            memcpy(st->conv_state[l], snap->conv_snap + (size_t)c_idx * layer_elems, layer_elems * sizeof(float));
            c_idx++;
        }
    }
    st->cur_pos = snap->cur_pos;
    st->needs_full_inval = true; /* Invalidate DSP DCACHE so restored conv_state is visible! */
    return HEXREX_OK;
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

static void sum_squares(float *s, const float *x, uint32_t rows, uint32_t k) {
    for (uint32_t r = 0; r < rows; r++, x += k)
        for (uint32_t c = 0; c < k; c++) s[c] += x[c] * x[c];
}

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

static int lfm3_ring_forward_all_layers(const lfm3_model_t *m, lfm3_state_t *st, const uint32_t *pos_ids,
                                        const int32_t *parent_idx, uint32_t M, bool tree_mode, bool compute_all_logits,
                                        bool capture_taps, bool need_lm_head, bool topk_only, bool topk64,
                                        uint32_t topk_k) {
    /* All 24 layers + optional 5 tap copies + optional final norm + NPU lm_head <= 324 ops */
    hexrex_cmd_t cmds[328];
    uint32_t nc = 0u;
    const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;
    const float eps = m->hxr.hdr.norm_eps;

    if (tree_mode) {
        memcpy(st->tree_meta->pos_ids, pos_ids, (size_t)M * sizeof(uint32_t));
        memcpy(st->tree_meta->parent_idx, parent_idx, (size_t)M * sizeof(int32_t));
    }

    /* Entry DCACHE invalidate: full arena once after alloc/reset, or surgical prefix for buf_h (+ tree_meta) */
    bool first_inval_done = false;
    if (st->needs_full_inval) {
        memset(&cmds[nc], 0, sizeof(cmds[nc]));
        cmds[nc].opcode = HEXREX_OP_NOP;
        cmds[nc].flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
        cmds[nc].a_va = 0u;
        cmds[nc].sync_in_bytes = 0u; /* Full acts_arena invalidate (syncs static descriptors + zeroed state) */
        nc++;
        st->needs_full_inval = false;
        first_inval_done = true;
    } else if (tree_mode) {
        memset(&cmds[nc], 0, sizeof(cmds[nc]));
        cmds[nc].opcode = HEXREX_OP_NOP;
        cmds[nc].flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
        cmds[nc].a_va = st->off_tree_meta;
        cmds[nc].sync_in_bytes =
            (uint32_t)((st->off_h - st->off_tree_meta) + (uint64_t)M * LFM3_HIDDEN * sizeof(float));
        nc++;
        first_inval_done = true;
    }

    for (uint32_t l = 0u; l < LFM3_NUM_LAYERS; ++l) {
        const lfm3_layer_w_t *lw = &m->layers[l];
        uint32_t f0 = first_inval_done ? mid : HEXREX_FLAG_SKIP_CACHE_FLUSH;
        cmds[nc] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_h, lfm3_w_off(m, lw->operator_norm), st->off_norm, eps, f0);
        if (!first_inval_done) {
            cmds[nc].sync_in_bytes = M * LFM3_HIDDEN * (uint32_t)sizeof(float);
            first_inval_done = true;
        }
        nc++;

        if (lw->type == 0u) {
            cmds[nc++] = make_linear_cmd(M, st->off_norm, &lw->conv_in_proj, st->off_bcx, mid);
            memset(&cmds[nc], 0, sizeof(cmds[nc]));
            cmds[nc].opcode = HEXREX_OP_SHORTCONV7_HVX;
            cmds[nc].flags = mid | (tree_mode ? HEXREX_FLAG_TREE_VERIFY : 0u);
            /* The last commit may still own dirty history lines on CDSP.
             * Clear them on the device that consumes them at position zero. */
            if (st->cur_pos == 0u) cmds[nc].flags |= HEXREX_FLAG_RESET_CONV7;
            cmds[nc].m = M;
            cmds[nc].n = LFM3_HIDDEN;
            cmds[nc].k = LFM3_HIDDEN;
            cmds[nc].a_va = st->off_bcx;
            cmds[nc].b_va = m->conv_w_tap_off[l];
            cmds[nc].c_va = st->off_norm;
            cmds[nc].d_va = st->off_conv_state[l];
            if (tree_mode) {
                cmds[nc].e_va = st->off_tree_bx[l];
                cmds[nc].aux0 = (uint32_t)st->off_tree_meta;
            }
            nc++;
            cmds[nc++] = make_linear_cmd(M, st->off_norm, &lw->conv_out_proj, st->off_op, mid);
        } else {
            cmds[nc++] = make_linear_cmd(M, st->off_norm, &lw->q_proj, st->off_q, mid);
            cmds[nc++] = make_linear_cmd(M, st->off_norm, &lw->k_proj, st->off_k, mid);
            cmds[nc++] = make_linear_cmd(M, st->off_norm, &lw->v_proj, st->off_v, mid);
            cmds[nc++] = make_linear_cmd(M, st->off_norm, &lw->gate_proj, st->off_gate, mid);

            memset(&cmds[nc], 0, sizeof(cmds[nc]));
            if (st->paged && st->cur_pos) {
                const uint32_t pos = st->cur_pos;
                uint32_t begin = lw->type == 2u && pos > LFM3_SLIDING_WIN ? pos - LFM3_SLIDING_WIN : 0u;
                int rc = kv_io(st, l, lw->type == 2u, begin, pos, false);
                if (rc != HEXREX_OK) return rc;
                for (uint32_t side = 0; side < 2; ++side) {
                    uint16_t *buf = side ? st->v_cache[l] : st->k_cache[l];
                    cmds[nc++] = (hexrex_cmd_t){.opcode = HEXREX_OP_NOP,
                                                .flags = HEXREX_FLAG_SKIP_CACHE_FLUSH,
                                                .a_va = (uint8_t *)buf - st->acts_arena + begin * KV_ROW_BYTES,
                                                .sync_in_bytes = (uint32_t)((pos - begin) * KV_ROW_BYTES)};
                }
                memset(&cmds[nc], 0, sizeof(cmds[nc]));
            }
            cmds[nc].opcode = HEXREX_OP_GQA_ATTN_HVX;
            cmds[nc].flags = mid | HEXREX_FLAG_ATTN_HAS_GATE | (tree_mode ? HEXREX_FLAG_TREE_VERIFY : 0u);
            cmds[nc].m = M;
            cmds[nc].aux0 = st->cur_pos;
            cmds[nc].aux1 = pos_ids[0];
            cmds[nc].a_va = st->off_gqa_desc[l];
            nc++;

            if (st->paged) {
                for (uint32_t side = 0; side < 2; ++side) {
                    uint16_t *buf = side ? st->v_cache[l] : st->k_cache[l];
                    cmds[nc++] = (hexrex_cmd_t){.opcode = HEXREX_OP_NOP,
                                                .flags = HEXREX_FLAG_SKIP_CACHE_INVAL,
                                                .c_va = (uint8_t *)buf - st->acts_arena + st->cur_pos * KV_ROW_BYTES,
                                                .sync_out_bytes = (uint32_t)(M * KV_ROW_BYTES)};
                }
                int rc = hexrex_sess_ring_exec_batch(m->dsp, cmds, NULL, nc);
                if (rc != HEXREX_OK) return rc;
                nc = 0;
                rc = kv_io(st, l, lw->type == 2u, st->cur_pos, st->cur_pos + M, true);
                if (rc != HEXREX_OK) return rc;
            }
            cmds[nc++] = make_linear_cmd(M, st->off_norm, &lw->o_proj, st->off_op, mid);
        }

        cmds[nc++] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_op, lfm3_w_off(m, lw->post_operator_norm), st->off_h, eps,
                                      HEXREX_FLAG_FUSE_RESIDUAL | mid);
        cmds[nc++] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_h, lfm3_w_off(m, lw->ffn_norm), st->off_norm, eps, mid);
        if (M <= 34 && lw->w1.desc->dtype == HXR_DTYPE_W4A8_V81 && lw->w2.desc->dtype == HXR_DTYPE_W4A8_V81 &&
            lw->w3.desc->dtype == HXR_DTYPE_W4A8_V81 && hexrex_sess_has_ffn_w4a8(m->dsp)) {
            cmds[nc++] = (hexrex_cmd_t){.opcode = HEXREX_OP_FFN_W4A8,
                                        .flags = mid | HEXREX_FLAG_ACT_F32,
                                        .m = M,
                                        .n = LFM3_INTER,
                                        .k = LFM3_HIDDEN,
                                        .a_va = st->off_norm,
                                        .b_va = lw->w1.desc->offset,
                                        .c_va = st->off_op,
                                        .d_va = lw->w3.desc->offset,
                                        .e_va = lw->w2.desc->offset};
        } else if (hexrex_ffn_hx4_cmd(&cmds[nc], m->dsp, M, LFM3_INTER, &lw->w1, &lw->w3, &lw->w2, st->off_norm,
                                      st->off_op, mid)) {
            nc++;
        } else {
            cmds[nc++] = make_linear_cmd(M, st->off_norm, &lw->w1, st->off_ffn1, mid);
            cmds[nc++] = make_linear_cmd(M, st->off_norm, &lw->w3, st->off_ffn3, mid);

            memset(&cmds[nc], 0, sizeof(cmds[nc]));
            cmds[nc].opcode = HEXREX_OP_SWIGLU_HVX;
            cmds[nc].flags = mid;
            cmds[nc].m = M;
            cmds[nc].n = LFM3_INTER;
            cmds[nc].k = LFM3_INTER;
            cmds[nc].a_va = st->off_ffn1;
            cmds[nc].b_va = st->off_ffn3;
            cmds[nc].c_va = st->off_ffn1;
            nc++;

            cmds[nc++] = make_linear_cmd(M, st->off_ffn1, &lw->w2, st->off_op, mid);
        }
        cmds[nc] = make_rmsnorm_cmd(M, LFM3_HIDDEN, st->off_op, lfm3_w_off(m, lw->post_ffn_norm), st->off_h, eps,
                                    HEXREX_FLAG_FUSE_RESIDUAL | mid);
        /* ARM writes the next embeddings into this same residual buffer.
         * DMA weight reads no longer evict dirty DSP lines reliably. */
        if (l + 1u == LFM3_NUM_LAYERS) {
            cmds[nc].flags &= ~HEXREX_FLAG_SKIP_CACHE_FLUSH;
            cmds[nc].sync_out_bytes = M * LFM3_HIDDEN * (uint32_t)sizeof(float);
        }
        nc++;

        if (capture_taps) {
            int tslot = tap_slot_for_layer(l);
            if (tslot >= 0) {
                const uint32_t row_b = LFM3_HIDDEN * (uint32_t)sizeof(float);
                memset(&cmds[nc], 0, sizeof(cmds[nc]));
                cmds[nc].opcode = HEXREX_OP_COPY_HVX;
                cmds[nc].flags = mid;
                cmds[nc].m = M;
                cmds[nc].k = row_b;
                cmds[nc].aux0 = row_b;
                cmds[nc].aux1 = LFM3_NUM_TAPS * row_b;
                cmds[nc].a_va = st->off_h;
                cmds[nc].c_va = st->off_tap_hidden + (uint64_t)(uint32_t)tslot * row_b;
                nc++;
            }
        }
    }

    if (capture_taps) {
        memset(&cmds[nc], 0, sizeof(cmds[nc]));
        cmds[nc].opcode = HEXREX_OP_NOP;
        cmds[nc].flags = HEXREX_FLAG_SKIP_CACHE_INVAL;
        cmds[nc].c_va = st->off_tap_hidden;
        cmds[nc].sync_out_bytes = M * LFM3_NUM_TAPS * LFM3_HIDDEN * (uint32_t)sizeof(float);
        nc++;
    }

    if (need_lm_head) {
        const uint32_t out_rows = compute_all_logits ? M : 1u;
        const uint64_t src_off = compute_all_logits ? st->off_h : (st->off_h + (uint64_t)(M - 1u) * LFM3_HIDDEN * 4u);
        /* Final RMSNorm stays NPU-resident (no flush), immediately consumed by NPU LM Head! */
        cmds[nc++] =
            make_rmsnorm_cmd(out_rows, LFM3_HIDDEN, src_off, lfm3_w_off(m, m->embedding_norm), st->off_norm, eps, mid);

        memset(&cmds[nc], 0, sizeof(cmds[nc]));
        cmds[nc].opcode = HEXREX_OP_LM_HEAD_TOPK_HVX;
        cmds[nc].m = out_rows;
        cmds[nc].n = LFM3_VOCAB;
        cmds[nc].k = LFM3_HIDDEN;
        cmds[nc].a_va = st->off_norm;
        cmds[nc].b_va = m->embed_tokens.desc->offset;
        cmds[nc].aux0 = (topk_k > 0u) ? topk_k : 1u;
        if (topk_only && topk64) {
            cmds[nc].flags = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_LM_TOPK_ONLY | HEXREX_FLAG_LM_TOPK64 |
                             lfm3_lm_wgt_flag(&m->embed_tokens);
            cmds[nc].c_va = st->off_topk64;
            cmds[nc].sync_out_bytes = out_rows * (uint32_t)sizeof(hexrex_topk64_row_t);
        } else if (topk_only) {
            cmds[nc].flags =
                HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_LM_TOPK_ONLY | lfm3_lm_wgt_flag(&m->embed_tokens);
            cmds[nc].c_va = st->off_topk;
            cmds[nc].sync_out_bytes = out_rows * (uint32_t)sizeof(hexrex_topk_row_t);
        } else {
            cmds[nc].flags = HEXREX_FLAG_SKIP_CACHE_INVAL | lfm3_lm_wgt_flag(&m->embed_tokens);
            cmds[nc].c_va = st->off_logits;
            cmds[nc].sync_out_bytes = out_rows * LFM3_VOCAB * (uint32_t)sizeof(float);
        }
        nc++;
    }

    return hexrex_sess_ring_exec_batch(m->dsp, cmds, NULL, nc);
}

static void lfm3_extract_topk_generic(const float *logits, uint32_t rows, uint32_t vocab, uint32_t k_top,
                                      uint32_t max_k, int32_t *ids_base, float *vals_base, size_t row_stride_bytes) {
    if (k_top == 0u) k_top = 1u;
    if (k_top > max_k) k_top = max_k;
    const size_t stride_elems = row_stride_bytes / sizeof(float);
    for (uint32_t r = 0u; r < rows; ++r) {
        int32_t *dst_ids = ids_base + (size_t)r * stride_elems;
        float *dst_vals = vals_base + (size_t)r * stride_elems;
        for (uint32_t i = 0u; i < max_k; ++i) {
            dst_ids[i] = -1;
            dst_vals[i] = -1e30f;
        }
        const float *lr = logits + (size_t)r * vocab;
        for (uint32_t v = 0u; v < vocab; ++v) {
            float val = lr[v];
            uint32_t last = k_top - 1u;
            if (val < dst_vals[last] || (val == dst_vals[last] && dst_ids[last] >= 0 && (int32_t)v > dst_ids[last]))
                continue;
            uint32_t pos = last;
            while (pos > 0u) {
                float pv = dst_vals[pos - 1u];
                int32_t pid = dst_ids[pos - 1u];
                if (val > pv || (val == pv && (pid < 0 || (int32_t)v < pid))) {
                    dst_vals[pos] = pv;
                    dst_ids[pos] = pid;
                    pos--;
                } else {
                    break;
                }
            }
            dst_vals[pos] = val;
            dst_ids[pos] = (int32_t)v;
        }
    }
}

static void lfm3_extract_topk_rows(const float *logits, uint32_t rows, uint32_t vocab, uint32_t k_top,
                                   hexrex_topk_row_t *out_topk) {
    lfm3_extract_topk_generic(logits, rows, vocab, k_top, HEXREX_LM_TOPK_MAX, out_topk[0].ids, out_topk[0].vals,
                              sizeof(hexrex_topk_row_t));
}

static void lfm3_extract_topk64_rows(const float *logits, uint32_t rows, uint32_t vocab, uint32_t k_top,
                                     hexrex_topk64_row_t *out_topk64) {
    lfm3_extract_topk_generic(logits, rows, vocab, k_top, HEXREX_LM_TOPK64_MAX, out_topk64[0].ids, out_topk64[0].vals,
                              sizeof(hexrex_topk64_row_t));
}

/* Unified core forward kernel for both sequential (tree_mode=false) and DFlash2 tree (tree_mode=true) */
static int lfm3_forward_core(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens,
                             const uint32_t *pos_ids,    /* length M */
                             const int32_t *parent_idx, /* NULL for sequential; length M for tree mode */
                             uint32_t M, bool tree_mode, bool compute_all_logits, bool capture_taps, float *out_logits,
                             hexrex_topk_row_t *out_topk, hexrex_topk64_row_t *out_topk64, uint32_t k_top) {
    if (!m || !st || !tokens || M == 0 || M > st->max_batch) return HEXREX_ERR_INVALID;
    if (tree_mode && st->paged) return HEXREX_ERR_INVALID;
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

    /* 2A. Fast Path: 100% 24-layer + NPU LM-head uninterrupted SPSC ring pipeline (0 CPU matrix fallback!) */
    if (st->dsp_ring_active && m->all_layers_ring_ready) {
        const bool need_lm = (out_logits != NULL || out_topk != NULL || out_topk64 != NULL);
        const bool topk64 = (out_logits == NULL && out_topk == NULL && out_topk64 != NULL);
        const bool topk_only = (out_logits == NULL && (out_topk != NULL || out_topk64 != NULL));
        int rc = lfm3_ring_forward_all_layers(m, st, pos_ids, parent_idx, M, tree_mode, compute_all_logits,
                                              capture_taps, need_lm, topk_only, topk64, k_top);
        if (rc != HEXREX_OK) return rc;
        if (!tree_mode) st->cur_pos += M;
        const uint32_t out_rows = compute_all_logits ? M : 1u;
        if (out_logits && out_logits != st->buf_logits) {
            memcpy(out_logits, st->buf_logits, (size_t)out_rows * LFM3_VOCAB * sizeof(float));
        }
        if (out_topk) {
            if (topk_only && !topk64) {
                memcpy(out_topk, st->buf_topk, (size_t)out_rows * sizeof(hexrex_topk_row_t));
            } else {
                lfm3_extract_topk_rows(st->buf_logits, out_rows, LFM3_VOCAB, k_top, out_topk);
            }
        }
        if (out_topk64) {
            if (topk64) {
                memcpy(out_topk64, st->buf_topk64, (size_t)out_rows * sizeof(hexrex_topk64_row_t));
            } else {
                lfm3_extract_topk64_rows(st->buf_logits, out_rows, LFM3_VOCAB, k_top, out_topk64);
            }
        }
        return HEXREX_OK;
    }

    /* 2B. Standard Host CPU path (when --cpu or non-ring weights) */
    for (uint32_t l = 0; l < LFM3_NUM_LAYERS; ++l) {
        const lfm3_layer_w_t *lw = &m->layers[l];

        /* Pre-operator RMSNorm */
        for (uint32_t r = 0; r < M; ++r) {
            hexrex_rmsnorm_f32(st->buf_norm + (size_t)r * LFM3_HIDDEN, st->buf_h + (size_t)r * LFM3_HIDDEN,
                               lw->operator_norm, LFM3_HIDDEN, eps);
        }

        lfm3_calibration_t *cal = st->calibration ? st->calibration + l : NULL;
        if (cal) sum_squares(cal->op_in, st->buf_norm, M, LFM3_HIDDEN);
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

                    /* Walk 6 ancestor taps back through tree -> committed conv_state (zero-row sentinel
                     * keeps all 6 pointers non-NULL for identical GCC/Clang FMA auto-vectorization!) */
                    static const float z_row[LFM3_HIDDEN] = {0.0f};
                    const float *taps[6];
                    int32_t cur = parent_idx[r];
                    int cache_back = 0;
                    for (int k = 5; k >= 0; --k) {
                        if (cur >= 0) {
                            taps[k] = tbx + (size_t)cur * LFM3_HIDDEN;
                            cur = parent_idx[cur];
                        } else {
                            int cs_idx = 5 - cache_back;
                            taps[k] = (cs_idx >= 0) ? (cstate + (size_t)cs_idx * LFM3_HIDDEN) : z_row;
                            cache_back++;
                        }
                    }

                    const float *t0 = taps[0], *t1 = taps[1], *t2 = taps[2];
                    const float *t3 = taps[3], *t4 = taps[4], *t5 = taps[5];
                    for (uint32_t d = 0; d < LFM3_HIDDEN; ++d) {
                        const float *w = lw->conv_weight + (size_t)d * 7u;
                        float acc = t0[d] * w[0] + t1[d] * w[1] + t2[d] * w[2] + t3[d] * w[3] + t4[d] * w[4] +
                                    t5[d] * w[5] + bx0[d] * w[6];
                        y_pre[d] = C[d] * acc;
                    }
                }
            }

            if (cal) sum_squares(cal->op_out, st->buf_norm, M, LFM3_HIDDEN);
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->conv_out_proj, st->buf_op, M);
        } else {
            /* ---- Lfm3Attention (full_attention or sliding_attention W=256) ---- */
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->q_proj, st->buf_q, M);
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->k_proj, st->buf_k, M);
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->v_proj, st->buf_v, M);
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->gate_proj, st->buf_gate, M);

            const float *inv_freq = (lw->type == 1u) ? m->inv_freq_full : m->inv_freq_sliding;

            if (st->paged && kv_io(st, l, lw->type == 2u, 0, st->cur_pos, false) != HEXREX_OK) return HEXREX_ERR_IO;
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

            if (st->paged && kv_io(st, l, lw->type == 2u, st->cur_pos, st->cur_pos + M, true) != HEXREX_OK)
                return HEXREX_ERR_IO;
            /* Parallel SIMD GQA Attention (4 query heads per KV head) + per-head sigmoid gate */
            lfm3_attn_job_t ajob = {st, lw, pos_ids, parent_idx, l, M, tree_mode, attn_scale};
            const uint32_t total_heads = M * LFM3_HEADS;
            if ((uint64_t)total_heads * (st->cur_pos + M) >= 512u) {
                hexrex_parallel_for(total_heads, lfm3_attn_worker, &ajob);
            } else {
                lfm3_attn_worker(0u, total_heads, &ajob);
            }

            if (cal) sum_squares(cal->op_out, st->buf_norm, M, LFM3_HIDDEN);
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
        if (cal) sum_squares(cal->ffn_in, st->buf_norm, M, LFM3_HIDDEN);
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
        if (cal) sum_squares(cal->ffn_down, st->buf_ffn1, M, LFM3_INTER);
        hexrex_linear_f32(m->dsp, st->buf_ffn1, &lw->w2, st->buf_op, M);
        for (uint32_t r = 0; r < M; ++r) {
            float *op = st->buf_op + (size_t)r * LFM3_HIDDEN;
            float *h = st->buf_h + (size_t)r * LFM3_HIDDEN;
            hexrex_rmsnorm_f32(op, op, lw->post_ffn_norm, LFM3_HIDDEN, eps);
            for (uint32_t d = 0; d < LFM3_HIDDEN; ++d) h[d] += op[d];
        }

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
    if (out_logits || out_topk || out_topk64) {
        const uint32_t out_rows = compute_all_logits ? M : 1u;
        float *dst_logits = out_logits ? out_logits : st->buf_logits;
        if (compute_all_logits) {
            for (uint32_t r = 0; r < M; ++r) {
                hexrex_rmsnorm_f32(st->buf_norm + (size_t)r * LFM3_HIDDEN, st->buf_h + (size_t)r * LFM3_HIDDEN,
                                   m->embedding_norm, LFM3_HIDDEN, eps);
            }
            hexrex_linear_f32(m->dsp, st->buf_norm, &m->embed_tokens, dst_logits, M);
        } else {
            hexrex_rmsnorm_f32(st->buf_norm, st->buf_h + (size_t)(M - 1u) * LFM3_HIDDEN, m->embedding_norm, LFM3_HIDDEN,
                               eps);
            hexrex_linear_f32(m->dsp, st->buf_norm, &m->embed_tokens, dst_logits, 1u);
        }
        if (out_topk) {
            lfm3_extract_topk_rows(dst_logits, out_rows, LFM3_VOCAB, k_top, out_topk);
        }
        if (out_topk64) {
            lfm3_extract_topk64_rows(dst_logits, out_rows, LFM3_VOCAB, k_top, out_topk64);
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
                                   chunk_logits, NULL, NULL, 1u);
        if (rc != HEXREX_OK) return rc;
        pos += chunk;
    }
    return HEXREX_OK;
}

int lfm3_forward_seq_topk(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens, uint32_t M, bool capture_taps,
                          uint32_t k_top, hexrex_topk_row_t *out_topk) {
    if (!m || !st || !tokens || M == 0 || !out_topk) return HEXREX_ERR_INVALID;
    uint32_t pos = 0u;
    while (pos < M) {
        uint32_t chunk = M - pos;
        if (chunk > st->max_batch) chunk = st->max_batch;
        if (chunk > 64u) chunk = 64u;
        uint32_t pos_ids[64];
        for (uint32_t i = 0u; i < chunk; ++i) pos_ids[i] = st->cur_pos + i;
        bool is_last_chunk = (pos + chunk == M);
        int rc = lfm3_forward_core(m, st, tokens + pos, pos_ids, NULL, chunk, false, false, capture_taps, NULL,
                                   is_last_chunk ? out_topk : NULL, NULL, k_top);
        if (rc != HEXREX_OK) return rc;
        pos += chunk;
    }
    return HEXREX_OK;
}

int lfm3_forward_tree(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens, const uint32_t *pos_ids,
                      const int32_t *parent_idx, uint32_t M, float *out_logits) {
    return lfm3_forward_core(m, st, tokens, pos_ids, parent_idx, M, true, true, true, out_logits, NULL, NULL, 1u);
}

int lfm3_forward_tree_topk(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens, const uint32_t *pos_ids,
                           const int32_t *parent_idx, uint32_t M, uint32_t k_top, hexrex_topk_row_t *out_topk) {
    return lfm3_forward_core(m, st, tokens, pos_ids, parent_idx, M, true, true, true, NULL, out_topk, NULL, k_top);
}

int lfm3_forward_tree_topk64(const lfm3_model_t *m, lfm3_state_t *st, const int32_t *tokens, const uint32_t *pos_ids,
                             const int32_t *parent_idx, uint32_t M, uint32_t k_top, hexrex_topk64_row_t *out_topk64) {
    return lfm3_forward_core(m, st, tokens, pos_ids, parent_idx, M, true, true, true, NULL, NULL, out_topk64, k_top);
}

int lfm3_commit_tree_path(const lfm3_model_t *m, lfm3_state_t *st, const uint32_t *accepted_nodes,
                          uint32_t num_accept) {
    if (!m || !st || st->paged || !accepted_nodes || num_accept == 0 || num_accept > 64u) return HEXREX_ERR_INVALID;
    if (st->cur_pos + num_accept > st->max_seq) return HEXREX_ERR_INVALID;

    if (st->dsp_ring_active && m->all_layers_ring_ready) {
        memcpy(st->commit_desc->accepted_nodes, accepted_nodes, (size_t)num_accept * sizeof(uint32_t));
        hexrex_cmd_t cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.opcode = HEXREX_OP_COMMIT_TREE_HVX;
        cmd.flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
        cmd.m = num_accept;
        cmd.aux0 = st->cur_pos;
        cmd.a_va = st->off_commit_desc;
        cmd.sync_in_bytes = (uint32_t)sizeof(hexrex_commit_tree_desc_t);
        int rc = hexrex_sess_ring_exec_batch(m->dsp, &cmd, NULL, 1u);
        if (rc != HEXREX_OK) return rc;
        st->cur_pos += num_accept;
        return HEXREX_OK;
    }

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

void hexrex_sampler_init(hexrex_sampler_cfg_t *cfg, float temperature, uint32_t top_k, float top_p, float min_p,
                         float repeat_penalty, uint64_t seed) {
    if (!cfg) return;
    cfg->temperature = temperature;
    cfg->top_k = top_k;
    cfg->top_p = (top_p > 0.0f && top_p <= 1.0f) ? top_p : 1.0f;
    cfg->min_p = (min_p > 0.0f && min_p < 1.0f) ? min_p : 0.0f;
    cfg->repeat_penalty = (repeat_penalty > 1.0f) ? repeat_penalty : 1.0f;
    cfg->presence_penalty = 0.0f;
    cfg->frequency_penalty = 0.0f;
    cfg->rng_state = seed ? seed : 0x9E3779B97F4A7C15ull;
}

double hexrex_rng_uniform(uint64_t *rng_state) {
    uint64_t z = (*rng_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0); /* exact [0, 1) */
}

typedef struct {
    uint32_t id;
    float prob;
} samp_cand_t;

static int cmp_cand_desc(const void *a, const void *b) {
    const samp_cand_t *ca = (const samp_cand_t *)a;
    const samp_cand_t *cb = (const samp_cand_t *)b;
    if (ca->prob > cb->prob) return -1;
    if (ca->prob < cb->prob) return 1;
    return (ca->id < cb->id) ? -1 : ((ca->id > cb->id) ? 1 : 0);
}

void hexrex_logits_to_probs(const float *logits, uint32_t vocab_size, const hexrex_sampler_cfg_t *cfg,
                            const int32_t *history, uint32_t hist_len, float *out_probs) {
    if (!logits || !out_probs || vocab_size == 0u) return;
    const float temp = (cfg && cfg->temperature > 0.0f) ? cfg->temperature : 0.0f;
    const float rep = (cfg && cfg->repeat_penalty > 1.0f) ? cfg->repeat_penalty : 1.0f;
    const float pres = cfg ? cfg->presence_penalty : 0.0f;
    const float freq = cfg ? cfg->frequency_penalty : 0.0f;
    const uint32_t top_k = cfg ? cfg->top_k : 0u;
    const float top_p = (cfg && cfg->top_p > 0.0f && cfg->top_p < 1.0f) ? cfg->top_p : 1.0f;
    const float min_p = (cfg && cfg->min_p > 0.0f && cfg->min_p < 1.0f) ? cfg->min_p : 0.0f;

    /* Copy logits and apply repeat / presence / frequency penalties to history tokens */
    memcpy(out_probs, logits, (size_t)vocab_size * sizeof(float));
    if ((rep > 1.0f || pres != 0.0f || freq != 0.0f) && history && hist_len > 0u) {
        uint32_t *counts = (uint32_t *)calloc(vocab_size, sizeof(uint32_t));
        if (counts) {
            for (uint32_t i = 0u; i < hist_len; ++i) {
                int32_t tid = history[i];
                if (tid >= 0 && (uint32_t)tid < vocab_size) {
                    counts[tid]++;
                }
            }
            for (uint32_t i = 0u; i < hist_len; ++i) {
                int32_t tid = history[i];
                if (tid >= 0 && (uint32_t)tid < vocab_size && counts[tid] > 0u) {
                    uint32_t c = counts[tid];
                    counts[tid] = 0u; /* apply once per unique history token */
                    float v = out_probs[tid];
                    if (rep > 1.0f) v = (v > 0.0f) ? (v / rep) : (v * rep);
                    if (pres != 0.0f) v -= pres;
                    if (freq != 0.0f) v -= freq * (float)c;
                    out_probs[tid] = v;
                }
            }
            free(counts);
        }
    }

    /* Greedy degenerate distribution (one-hot at argmax) */
    if (temp <= 0.0f) {
        int32_t best = lfm3_argmax(out_probs, vocab_size);
        memset(out_probs, 0, (size_t)vocab_size * sizeof(float));
        out_probs[best] = 1.0f;
        return;
    }

    const float inv_t = 1.0f / temp;
    float max_l = -INFINITY;
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        float scaled = out_probs[v] * inv_t;
        out_probs[v] = scaled;
        if (scaled > max_l) max_l = scaled;
    }

    const float cutoff = max_l - 22.0f;
    double sum_e = 0.0;
    float p_max = 0.0f;
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        float val = out_probs[v];
        if (val > cutoff) {
            float e = expf(val - max_l);
            out_probs[v] = e;
            sum_e += (double)e;
            if (e > p_max) p_max = e;
        } else {
            out_probs[v] = 0.0f;
        }
    }
    if (sum_e <= 0.0) {
        int32_t best = lfm3_argmax(logits, vocab_size);
        memset(out_probs, 0, (size_t)vocab_size * sizeof(float));
        out_probs[best] = 1.0f;
        return;
    }
    const float inv_sum = (float)(1.0 / sum_e);
    const float min_p_thresh = (min_p > 0.0f) ? (min_p * p_max * inv_sum) : 0.0f;

    uint32_t n_cand = 0u;
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        float p = out_probs[v] * inv_sum;
        if (p < min_p_thresh) p = 0.0f;
        out_probs[v] = p;
        if (p > 0.0f) n_cand++;
    }

    if (n_cand > 0u && ((top_k > 0u && top_k < n_cand) || top_p < 1.0f)) {
        samp_cand_t *cands = (samp_cand_t *)malloc((size_t)n_cand * sizeof(samp_cand_t));
        if (cands) {
            uint32_t ci = 0u;
            for (uint32_t v = 0u; v < vocab_size; ++v) {
                if (out_probs[v] > 0.0f) {
                    cands[ci].id = v;
                    cands[ci].prob = out_probs[v];
                    ci++;
                }
            }
            qsort(cands, n_cand, sizeof(samp_cand_t), cmp_cand_desc);

            uint32_t keep = (top_k > 0u && top_k < n_cand) ? top_k : n_cand;
            if (top_p < 1.0f) {
                /* Standard Top-K -> renormalize -> Top-P (matches HF/vLLM/llama.cpp and zero-DRAM Top-64 sampler!) */
                double k_sum = 0.0;
                if (top_k > 0u) {
                    for (uint32_t i = 0u; i < keep; ++i) k_sum += (double)cands[i].prob;
                } else {
                    k_sum = 1.0;
                }
                const double top_p_thresh = (double)top_p * k_sum;
                double cum = 0.0;
                uint32_t p_keep = 0u;
                for (uint32_t i = 0u; i < keep; ++i) {
                    cum += (double)cands[i].prob;
                    p_keep = i + 1u;
                    if (cum >= top_p_thresh) break;
                }
                keep = (p_keep > 0u) ? p_keep : 1u;
            }
            memset(out_probs, 0, (size_t)vocab_size * sizeof(float));
            double new_sum = 0.0;
            for (uint32_t i = 0u; i < keep; ++i) new_sum += (double)cands[i].prob;
            const float renorm = (new_sum > 0.0) ? (float)(1.0 / new_sum) : 1.0f;
            for (uint32_t i = 0u; i < keep; ++i) out_probs[cands[i].id] = cands[i].prob * renorm;
            free(cands);
            return;
        }
    }

    /* Final renormalization after min_p pruning */
    double final_sum = 0.0;
    for (uint32_t v = 0u; v < vocab_size; ++v) final_sum += (double)out_probs[v];
    if (final_sum > 0.0) {
        const float renorm = (float)(1.0 / final_sum);
        for (uint32_t v = 0u; v < vocab_size; ++v) out_probs[v] *= renorm;
    }
}

int32_t hexrex_sample_logits(const float *logits, uint32_t vocab_size, hexrex_sampler_cfg_t *cfg,
                             const int32_t *history, uint32_t hist_len) {
    if (!logits || vocab_size == 0u) return 0;
    if (!cfg || (cfg->temperature <= 0.0f && cfg->repeat_penalty <= 1.0f && cfg->presence_penalty == 0.0f &&
                 cfg->frequency_penalty == 0.0f)) {
        return lfm3_argmax(logits, vocab_size);
    }
    float *probs = (float *)malloc((size_t)vocab_size * sizeof(float));
    if (!probs) return lfm3_argmax(logits, vocab_size);
    hexrex_logits_to_probs(logits, vocab_size, cfg, history, hist_len, probs);

    double u = hexrex_rng_uniform(&cfg->rng_state);
    double cum = 0.0;
    int32_t chosen = 0;
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        if (probs[v] <= 0.0f) continue;
        chosen = (int32_t)v;
        cum += (double)probs[v];
        if (u < cum) break;
    }
    free(probs);
    return chosen;
}

int32_t hexrex_sample_topk64_row(const hexrex_topk64_row_t *row, uint32_t k_cnt, hexrex_sampler_cfg_t *cfg) {
    if (!row || row->ids[0] < 0) return 0;
    if (!cfg || cfg->temperature <= 0.0f) return row->ids[0];
    if (k_cnt == 0u || k_cnt > HEXREX_LM_TOPK64_MAX) k_cnt = HEXREX_LM_TOPK64_MAX;
    if (cfg->top_k > 0u && cfg->top_k < k_cnt) k_cnt = cfg->top_k;

    const float inv_t = 1.0f / cfg->temperature;
    const float top_p = (cfg->top_p > 0.0f && cfg->top_p < 1.0f) ? cfg->top_p : 1.0f;
    const float min_p = (cfg->min_p > 0.0f && cfg->min_p < 1.0f) ? cfg->min_p : 0.0f;

    /* Row is already sorted descending by logit (ties broken by ascending id). */
    const float max_l = row->vals[0] * inv_t;
    const float cutoff = max_l - 22.0f;

    samp_cand_t cands[HEXREX_LM_TOPK64_MAX];
    uint32_t keep = 0u;
    double k_sum = 0.0;
    for (uint32_t i = 0u; i < k_cnt; ++i) {
        if (row->ids[i] < 0) break;
        float scaled = row->vals[i] * inv_t;
        if (scaled <= cutoff) break;
        float e = expf(scaled - max_l);
        if (min_p > 0.0f && e < min_p) break; /* e / sum_e < min_p * (1.0 / sum_e) <=> e < min_p */
        cands[keep].id = (uint32_t)row->ids[i];
        cands[keep].prob = e;
        k_sum += (double)e;
        keep++;
    }
    if (keep == 0u || k_sum <= 0.0) {
        (void)hexrex_rng_uniform(&cfg->rng_state);
        return row->ids[0];
    }

    if (top_p < 1.0f) {
        const double top_p_thresh = (double)top_p * k_sum;
        double cum = 0.0;
        uint32_t p_keep = 0u;
        for (uint32_t i = 0u; i < keep; ++i) {
            cum += (double)cands[i].prob;
            p_keep = i + 1u;
            if (cum >= top_p_thresh) break;
        }
        keep = (p_keep > 0u) ? p_keep : 1u;
    }

    double new_sum = 0.0;
    for (uint32_t i = 0u; i < keep; ++i) new_sum += (double)cands[i].prob;
    const float renorm = (new_sum > 0.0) ? (float)(1.0 / new_sum) : 1.0f;
    for (uint32_t i = 0u; i < keep; ++i) cands[i].prob *= renorm;

    /* Sort surviving <= 64 candidates by ascending token ID so CDF walk is bit-exact with hexrex_sample_logits! */
    for (uint32_t i = 1u; i < keep; ++i) {
        samp_cand_t key = cands[i];
        uint32_t j = i;
        while (j > 0u && cands[j - 1u].id > key.id) {
            cands[j] = cands[j - 1u];
            j--;
        }
        cands[j] = key;
    }

    double u = hexrex_rng_uniform(&cfg->rng_state);
    double cum = 0.0;
    int32_t chosen = (int32_t)cands[0].id;
    for (uint32_t i = 0u; i < keep; ++i) {
        chosen = (int32_t)cands[i].id;
        cum += (double)cands[i].prob;
        if (u < cum) break;
    }
    return chosen;
}

int lfm3_lm_head(const lfm3_model_t *m, const float *h_norm_mk, float *out_logits_mv, uint32_t M) {
    return hexrex_linear_f32(m->dsp, h_norm_mk, &m->embed_tokens, out_logits_mv, M);
}
