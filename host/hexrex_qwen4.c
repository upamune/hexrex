/*
 * hexrex_qwen4.c — Specialized Bare-Metal Qwen4-35B-A3B (+ 20B Engram) Inference Engine
 *
 * Implements:
 *   - 4-stream Manifold Hyper-Connections (mHC) with Sinkhorn-Knopp doubly-stochastic mixing
 *   - Dedicated Gated DeltaNet (linear_attention) with causal Conv-4, L2 Q/K norm,
 *     exponential decay + delta-rule recurrence, and SiLU-gated RMSNorm
 *   - Full GQA Attention with partial NeoX RoPE and QK RMSNorm
 *   - 256-Expert Top-8 Sparse MoE + Gated Shared Expert with bounded-RAM UFS LRU streaming
 *     and Hexagon v81 VTCM-fused expert dispatch
 *   - 20B Engram 3-gram conditional memory streamed directly from UFS (.hxen, 0 RAM pinned)
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "../include/hexrex_qwen4.h"

/* Load a non-expert tensor: if mmap_all is active, zero-copy pointer;
 * if UFS-streaming mode (no_mmap), pread dense tensor into a small resident buffer! */
static int load_dense_tensor(qwen4_model_t *m, const char *name, hxr_tensor_t *out, bool optional) {
    int rc = hxr_find_tensor(&m->hxr, name, out);
    if (rc != HEXREX_OK) return optional ? HEXREX_OK : rc;
    if (out->data != NULL) return HEXREX_OK; /* already mmap'd */

    uint8_t *buf = NULL;
    if (posix_memalign((void **)&buf, 64u, (size_t)out->desc->nbytes) != 0) return HEXREX_ERR_NOMEM;
    rc = hxr_pread_tensor(&m->hxr, out->desc, 0u, buf, (size_t)out->desc->nbytes);
    if (rc != HEXREX_OK) {
        free(buf);
        return rc;
    }

    uint8_t **arr = (uint8_t **)realloc(m->dense_allocs, (size_t)(m->num_dense_allocs + 1u) * sizeof(uint8_t *));
    if (!arr) {
        free(buf);
        return HEXREX_ERR_NOMEM;
    }
    m->dense_allocs = arr;
    m->dense_allocs[m->num_dense_allocs++] = buf;
    out->data = buf;
    return HEXREX_OK;
}

static int load_dense_f32(qwen4_model_t *m, const char *name, const float **out, bool optional) {
    hxr_tensor_t t;
    memset(&t, 0, sizeof(t));
    int rc = load_dense_tensor(m, name, &t, optional);
    if (rc != HEXREX_OK) return rc;
    if (!t.desc) {
        *out = NULL;
        return HEXREX_OK;
    }
    if (t.desc->dtype != HXR_DTYPE_F32 || !t.data) return HEXREX_ERR_FORMAT;
    *out = (const float *)t.data;
    return HEXREX_OK;
}

static size_t matrix_bytes_for_dtype(uint32_t dtype, uint32_t N, uint32_t K) {
    if (dtype == HXR_DTYPE_HX4_V81) return (size_t)(N >> 5) * (size_t)(K >> 5) * sizeof(hx4_v81_tile_t);
    if (dtype == HXR_DTYPE_F32) return (size_t)N * K * sizeof(float);
    return (size_t)N * K * sizeof(uint16_t);
}

int qwen4_model_load(qwen4_model_t *m, const char *hxr_path, const char *engram_hxen_path, size_t expert_ram_budget,
                     bool ufs_streaming, hexrex_dsp_session_t *dsp) {
    if (!m || !hxr_path) return HEXREX_ERR_INVALID;
    memset(m, 0, sizeof(*m));
    m->dsp = dsp;
    m->ufs_streaming = ufs_streaming;

    /* In UFS streaming mode, pass mmap_all=false so giant MoE expert tables NEVER enter RSS! */
    int rc = hxr_open(&m->hxr, hxr_path, !ufs_streaming);
    if (rc != HEXREX_OK) return rc;

    const hxr_header_t *hdr = &m->hxr.hdr;
    if (hdr->arch != HXR_ARCH_QWEN4_35B_A3B || hdr->num_layers == 0u || hdr->num_layers > QWEN4_MAX_LAYERS) {
        hxr_close(&m->hxr);
        return HEXREX_ERR_FORMAT;
    }

    m->vocab_size = hdr->vocab_size;
    m->hidden_size = hdr->hidden_size;
    m->num_layers = hdr->num_layers;
    m->hc_count = hdr->hc_count ? hdr->hc_count : 4u;
    if (m->hc_count > QWEN4_MAX_HC_STREAMS) m->hc_count = QWEN4_MAX_HC_STREAMS;
    m->attn_heads = hdr->num_heads;
    m->attn_kv_heads = hdr->num_kv_heads;
    m->attn_head_dim = hdr->head_dim;
    m->gdn_conv_k = hdr->conv_kernel ? hdr->conv_kernel : 4u;
    m->num_experts = hdr->num_experts ? hdr->num_experts : 256u;
    m->experts_per_tok = hdr->experts_per_tok ? hdr->experts_per_tok : 8u;
    if (m->experts_per_tok > QWEN4_MAX_TOP_K) m->experts_per_tok = QWEN4_MAX_TOP_K;
    if (m->experts_per_tok > m->num_experts) m->experts_per_tok = m->num_experts;
    m->moe_inter = hdr->moe_intermediate ? hdr->moe_intermediate : 512u;
    m->norm_eps = hdr->norm_eps > 0.0f ? hdr->norm_eps : 1e-6f;
    m->rope_theta = hdr->rope_theta_full > 0.0f ? hdr->rope_theta_full : 10000000.0f;
    m->partial_rotary = hdr->partial_rotary_full > 0.0f ? hdr->partial_rotary_full : 0.25f;

    if (m->hidden_size == 0u || m->attn_heads == 0u || m->attn_kv_heads == 0u || m->attn_head_dim == 0u ||
        m->attn_heads < m->attn_kv_heads) {
        hxr_close(&m->hxr);
        return HEXREX_ERR_FORMAT;
    }

    /* GDN head geometry derived from tensor shapes on first GDN layer (or defaults) */
    m->gdn_key_heads = hdr->num_heads;
    m->gdn_val_heads = hdr->num_heads * 2u;
    m->gdn_head_dim = hdr->head_dim / 2u;
    if (m->gdn_head_dim == 0u) m->gdn_head_dim = 64u;

    if (load_dense_tensor(m, "model.embed_tokens.weight", &m->embed_tokens, false) != HEXREX_OK) goto fail;
    if (load_dense_tensor(m, "lm_head.weight", &m->lm_head, true) != HEXREX_OK) goto fail;
    if (!m->lm_head.desc) m->lm_head = m->embed_tokens; /* Tied fallback */
    if (load_dense_f32(m, "model.norm.weight", &m->final_norm, false) != HEXREX_OK) goto fail;

    char name[HXR_MAX_NAME];
    bool gdn_dims_inferred = false;
    bool expert_slab_inferred = false;

    for (uint32_t l = 0; l < m->num_layers; ++l) {
        qwen4_layer_w_t *lw = &m->layers[l];
        lw->type = hdr->layer_types[l]; /* 0=GDN, 1=Full Attn */

        snprintf(name, sizeof(name), "model.layers.%u.mhc_op.pre", l);
        if (load_dense_f32(m, name, &lw->mhc_op_pre, false) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.mhc_op.post", l);
        if (load_dense_f32(m, name, &lw->mhc_op_post, false) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.mhc_op.res", l);
        if (load_dense_f32(m, name, &lw->mhc_op_res, false) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.mhc_moe.pre", l);
        if (load_dense_f32(m, name, &lw->mhc_moe_pre, false) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.mhc_moe.post", l);
        if (load_dense_f32(m, name, &lw->mhc_moe_post, false) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.mhc_moe.res", l);
        if (load_dense_f32(m, name, &lw->mhc_moe_res, false) != HEXREX_OK) goto fail;

        snprintf(name, sizeof(name), "model.layers.%u.input_layernorm.weight", l);
        if (load_dense_f32(m, name, &lw->input_norm, false) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.post_attention_layernorm.weight", l);
        if (load_dense_f32(m, name, &lw->post_attn_norm, false) != HEXREX_OK) goto fail;

        if (lw->type == 0u) {
            snprintf(name, sizeof(name), "model.layers.%u.linear_attn.in_proj_qkv.weight", l);
            if (load_dense_tensor(m, name, &lw->gdn_in_qkv, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.linear_attn.in_proj_z.weight", l);
            if (load_dense_tensor(m, name, &lw->gdn_in_z, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.linear_attn.in_proj_ba.weight", l);
            if (load_dense_tensor(m, name, &lw->gdn_in_ba, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.linear_attn.conv1d.weight", l);
            if (load_dense_f32(m, name, &lw->gdn_conv_w, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.linear_attn.A_log", l);
            if (load_dense_f32(m, name, &lw->gdn_a_log, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.linear_attn.dt_bias", l);
            if (load_dense_f32(m, name, &lw->gdn_dt_bias, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.linear_attn.norm.weight", l);
            if (load_dense_f32(m, name, &lw->gdn_out_norm, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.linear_attn.out_proj.weight", l);
            if (load_dense_tensor(m, name, &lw->gdn_out_proj, false) != HEXREX_OK) goto fail;

            if (!gdn_dims_inferred) {
                uint32_t val_dim = lw->gdn_in_z.desc->shape[0];
                uint32_t qkv_dim = lw->gdn_in_qkv.desc->shape[0];
                uint32_t vh = lw->gdn_in_ba.desc->shape[0] / 2u;
                if (vh == 0u || qkv_dim <= val_dim) goto fail;
                uint32_t key_dim = (qkv_dim - val_dim) / 2u;
                uint32_t hd = val_dim / vh;
                if (hd == 0u || hd > 256u || key_dim < hd) goto fail;
                uint32_t kh = key_dim / hd;
                if (kh == 0u || vh < kh) goto fail;
                m->gdn_val_heads = vh;
                m->gdn_head_dim = hd;
                m->gdn_key_heads = kh;
                gdn_dims_inferred = true;
            }
        } else {
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.q_proj.weight", l);
            if (load_dense_tensor(m, name, &lw->attn_q_proj, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.k_proj.weight", l);
            if (load_dense_tensor(m, name, &lw->attn_k_proj, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.v_proj.weight", l);
            if (load_dense_tensor(m, name, &lw->attn_v_proj, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.o_proj.weight", l);
            if (load_dense_tensor(m, name, &lw->attn_o_proj, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.q_norm.weight", l);
            if (load_dense_f32(m, name, &lw->attn_q_norm, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.self_attn.k_norm.weight", l);
            if (load_dense_f32(m, name, &lw->attn_k_norm, false) != HEXREX_OK) goto fail;
        }

        /* MoE router + shared expert (small, always resident) */
        snprintf(name, sizeof(name), "model.layers.%u.mlp.gate.weight", l);
        if (load_dense_tensor(m, name, &lw->router_w, false) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_expert.w1.weight", l);
        if (load_dense_tensor(m, name, &lw->shared_w1, false) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_expert.w3.weight", l);
        if (load_dense_tensor(m, name, &lw->shared_w3, false) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_expert.w2.weight", l);
        if (load_dense_tensor(m, name, &lw->shared_w2, false) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_expert_gate.weight", l);
        if (load_dense_f32(m, name, &lw->shared_gate_w, false) != HEXREX_OK) goto fail;

        /* Routed MoE expert slabs: ONLY store descriptor! NEVER copy into RAM here! */
        hxr_tensor_t exp_t;
        snprintf(name, sizeof(name), "model.layers.%u.mlp.experts.slabs", l);
        if (hxr_find_tensor(&m->hxr, name, &exp_t) != HEXREX_OK) goto fail;
        lw->experts_desc = exp_t.desc;
        lw->experts_mmap = ufs_streaming ? NULL : exp_t.data;

        if (!expert_slab_inferred) {
            m->expert_dtype = exp_t.desc->dtype;
            m->expert_w1_bytes = matrix_bytes_for_dtype(m->expert_dtype, m->moe_inter, m->hidden_size);
            m->expert_w3_bytes = m->expert_w1_bytes;
            m->expert_w2_bytes = matrix_bytes_for_dtype(m->expert_dtype, m->hidden_size, m->moe_inter);
            m->expert_slab_bytes = m->expert_w1_bytes + m->expert_w3_bytes + m->expert_w2_bytes;
            expert_slab_inferred = true;
        }

        /* Optional Engram conditional memory gate at this layer */
        snprintf(name, sizeof(name), "model.layers.%u.engram.k_proj.weight", l);
        if (load_dense_tensor(m, name, &lw->engram_k_proj, true) == HEXREX_OK && lw->engram_k_proj.desc) {
            snprintf(name, sizeof(name), "model.layers.%u.engram.v_proj.weight", l);
            if (load_dense_tensor(m, name, &lw->engram_v_proj, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.engram.k_norm.weight", l);
            if (load_dense_f32(m, name, &lw->engram_k_norm, false) != HEXREX_OK) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.engram.h_norm.weight", l);
            if (load_dense_f32(m, name, &lw->engram_h_norm, false) != HEXREX_OK) goto fail;
            lw->has_engram = true;
        }
    }

    /* Initialize bounded-RAM UFS LRU cache for routed MoE experts */
    if (ufs_streaming && m->expert_slab_bytes > 0u) {
        size_t budget = expert_ram_budget;
        if (budget < m->expert_slab_bytes * 8u) budget = m->expert_slab_bytes * 8u;
        if (budget > HEXREX_DMABUF_CEILING) budget = HEXREX_DMABUF_CEILING;
        if (hexrex_ufs_cache_init(&m->expert_cache, m->hxr.fd, m->expert_slab_bytes, budget, true) != HEXREX_OK) {
            goto fail;
        }
        m->has_expert_cache = true;
    }

    /* Open direct UFS 4-bit Engram 3-gram table if provided */
    if (engram_hxen_path && engram_hxen_path[0] != '\0') {
        if (hexrex_engram_open(&m->engram_ufs, engram_hxen_path, true) != HEXREX_OK) goto fail;
        m->has_engram_ufs = true;
    }

    /* Precompute partial NeoX RoPE frequencies for Full Attention layers */
    uint32_t half_d = m->attn_head_dim / 2u;
    m->inv_freq = (float *)calloc(half_d, sizeof(float));
    if (!m->inv_freq) goto fail;
    uint32_t rot_pairs = (uint32_t)((float)half_d * m->partial_rotary + 0.5f);
    if (rot_pairs > half_d) rot_pairs = half_d;
    float rot_dim = (float)(rot_pairs * 2u);
    for (uint32_t i = 0; i < rot_pairs; ++i) {
        m->inv_freq[i] = 1.0f / powf(m->rope_theta, (2.0f * (float)i) / rot_dim);
    }
    for (uint32_t i = rot_pairs; i < half_d; ++i) {
        m->inv_freq[i] = 0.0f;
    }

    return HEXREX_OK;

fail:
    qwen4_model_free(m);
    return HEXREX_ERR_FORMAT;
}

void qwen4_model_free(qwen4_model_t *m) {
    if (!m) return;
    if (m->has_engram_ufs) hexrex_engram_close(&m->engram_ufs);
    if (m->has_expert_cache) hexrex_ufs_cache_free(&m->expert_cache);
    for (uint32_t i = 0; i < m->num_dense_allocs; ++i) free(m->dense_allocs[i]);
    free(m->dense_allocs);
    free(m->inv_freq);
    hxr_close(&m->hxr);
    memset(m, 0, sizeof(*m));
}

int qwen4_state_alloc(qwen4_state_t *st, const qwen4_model_t *m, uint32_t max_seq) {
    if (!st || !m || max_seq == 0u) return HEXREX_ERR_INVALID;
    memset(st, 0, sizeof(*st));
    st->max_seq = max_seq;
    st->prev_tok[0] = 0;
    st->prev_tok[1] = 0;

    const uint32_t H = m->hidden_size;
    const uint32_t key_dim = m->gdn_key_heads * m->gdn_head_dim;
    const uint32_t val_dim = m->gdn_val_heads * m->gdn_head_dim;
    const uint32_t gdn_qkv = 2u * key_dim + val_dim;
    const uint32_t attn_q = m->attn_heads * m->attn_head_dim;
    const uint32_t attn_kv = m->attn_kv_heads * m->attn_head_dim;
    const uint32_t max_qkv = (gdn_qkv > (attn_q + 2u * attn_kv)) ? gdn_qkv : (attn_q + 2u * attn_kv);

    for (uint32_t l = 0; l < m->num_layers; ++l) {
        if (m->layers[l].type == 0u) {
            st->gdn_S[l] = (float *)calloc((size_t)m->gdn_val_heads * m->gdn_head_dim * m->gdn_head_dim, sizeof(float));
            st->gdn_conv[l] = (float *)calloc((size_t)(m->gdn_conv_k - 1u) * gdn_qkv, sizeof(float));
            if (!st->gdn_S[l] || !st->gdn_conv[l]) goto oom;
        } else {
            st->k_cache[l] = (float *)calloc((size_t)max_seq * attn_kv, sizeof(float));
            st->v_cache[l] = (float *)calloc((size_t)max_seq * attn_kv, sizeof(float));
            if (!st->k_cache[l] || !st->v_cache[l]) goto oom;
        }
    }

    st->buf_streams = (float *)malloc((size_t)m->hc_count * H * sizeof(float));
    st->buf_streams_tmp = (float *)malloc((size_t)m->hc_count * H * sizeof(float));
    st->buf_u = (float *)malloc((size_t)H * sizeof(float));
    st->buf_norm = (float *)malloc((size_t)H * sizeof(float));
    st->buf_y = (float *)malloc((size_t)H * sizeof(float));
    st->buf_qkv = (float *)malloc((size_t)max_qkv * sizeof(float));
    st->buf_z = (float *)malloc((size_t)val_dim * sizeof(float));
    st->buf_ba = (float *)malloc((size_t)m->gdn_val_heads * 2u * sizeof(float));
    st->buf_gdn_out = (float *)malloc((size_t)val_dim * sizeof(float));
    st->buf_router = (float *)malloc((size_t)m->num_experts * sizeof(float));
    st->buf_moe_acc = (float *)malloc((size_t)H * sizeof(float));
    st->buf_moe_h1 = (float *)malloc((size_t)m->moe_inter * sizeof(float));
    st->buf_moe_h3 = (float *)malloc((size_t)m->moe_inter * sizeof(float));
    st->buf_moe_out = (float *)malloc((size_t)H * sizeof(float));
    st->buf_engram_raw = (float *)malloc((size_t)H * sizeof(float));
    st->buf_engram_k = (float *)malloc((size_t)H * sizeof(float));
    st->buf_engram_v = (float *)malloc((size_t)H * sizeof(float));
    if (posix_memalign((void **)&st->buf_expert_slab, 64u, m->expert_slab_bytes ? m->expert_slab_bytes : 64u) != 0) {
        goto oom;
    }

    if (!st->buf_streams || !st->buf_streams_tmp || !st->buf_u || !st->buf_norm || !st->buf_y || !st->buf_qkv ||
        !st->buf_z || !st->buf_ba || !st->buf_gdn_out || !st->buf_router || !st->buf_moe_acc || !st->buf_moe_h1 ||
        !st->buf_moe_h3 || !st->buf_moe_out || !st->buf_engram_raw || !st->buf_engram_k || !st->buf_engram_v) {
        goto oom;
    }
    return HEXREX_OK;

oom:
    qwen4_state_free(st);
    return HEXREX_ERR_NOMEM;
}

void qwen4_state_reset(qwen4_state_t *st, const qwen4_model_t *m) {
    if (!st || !m) return;
    st->cur_pos = 0u;
    st->prev_tok[0] = 0;
    st->prev_tok[1] = 0;
    const uint32_t gdn_qkv = 2u * m->gdn_key_heads * m->gdn_head_dim + m->gdn_val_heads * m->gdn_head_dim;
    for (uint32_t l = 0; l < m->num_layers; ++l) {
        if (m->layers[l].type == 0u) {
            memset(st->gdn_S[l], 0, (size_t)m->gdn_val_heads * m->gdn_head_dim * m->gdn_head_dim * sizeof(float));
            memset(st->gdn_conv[l], 0, (size_t)(m->gdn_conv_k - 1u) * gdn_qkv * sizeof(float));
        }
    }
}

void qwen4_state_free(qwen4_state_t *st) {
    if (!st) return;
    for (uint32_t l = 0; l < QWEN4_MAX_LAYERS; ++l) {
        free(st->gdn_S[l]);
        free(st->gdn_conv[l]);
        free(st->k_cache[l]);
        free(st->v_cache[l]);
    }
    free(st->buf_streams);
    free(st->buf_streams_tmp);
    free(st->buf_u);
    free(st->buf_norm);
    free(st->buf_y);
    free(st->buf_qkv);
    free(st->buf_z);
    free(st->buf_ba);
    free(st->buf_gdn_out);
    free(st->buf_router);
    free(st->buf_moe_acc);
    free(st->buf_moe_h1);
    free(st->buf_moe_h3);
    free(st->buf_moe_out);
    free(st->buf_engram_raw);
    free(st->buf_engram_k);
    free(st->buf_engram_v);
    free(st->buf_expert_slab);
    memset(st, 0, sizeof(*st));
}

/* ============================================================================
 * Manifold Hyper-Connections (mHC) Helpers: Sinkhorn-Knopp Doubly-Stochastic Mixing
 * ============================================================================ */
static void mhc_compute_weights(uint32_t S, const float *pre_logits, const float *post_logits, const float *res_logits,
                                float *h_pre, float *h_post, float *h_res) {
    /* h_pre = softmax(pre_logits) */
    float mx = pre_logits[0];
    for (uint32_t i = 1u; i < S; ++i)
        if (pre_logits[i] > mx) mx = pre_logits[i];
    float sum = 0.0f;
    for (uint32_t i = 0; i < S; ++i) {
        h_pre[i] = expf(pre_logits[i] - mx);
        sum += h_pre[i];
    }
    for (uint32_t i = 0; i < S; ++i) h_pre[i] /= sum;

    /* h_post = 2 * sigmoid(post_logits) */
    for (uint32_t i = 0; i < S; ++i) h_post[i] = 2.0f / (1.0f + expf(-post_logits[i]));

    /* h_res = Sinkhorn-Knopp projection of exp(res_logits) onto Birkhoff polytope */
    float rmax = res_logits[0];
    for (uint32_t i = 1u; i < S * S; ++i)
        if (res_logits[i] > rmax) rmax = res_logits[i];
    for (uint32_t i = 0; i < S * S; ++i) h_res[i] = expf(res_logits[i] - rmax);

    for (int it = 0; it < 8; ++it) {
        /* Row normalize */
        for (uint32_t r = 0; r < S; ++r) {
            float rs = 0.0f;
            for (uint32_t c = 0; c < S; ++c) rs += h_res[r * S + c];
            float inv = 1.0f / (rs + 1e-12f);
            for (uint32_t c = 0; c < S; ++c) h_res[r * S + c] *= inv;
        }
        /* Column normalize */
        for (uint32_t c = 0; c < S; ++c) {
            float cs = 0.0f;
            for (uint32_t r = 0; r < S; ++r) cs += h_res[r * S + c];
            float inv = 1.0f / (cs + 1e-12f);
            for (uint32_t r = 0; r < S; ++r) h_res[r * S + c] *= inv;
        }
    }
}

static void mhc_aggregate(uint32_t S, uint32_t H, const float *streams, const float *h_pre, float *u) {
    memset(u, 0, (size_t)H * sizeof(float));
    for (uint32_t s = 0; s < S; ++s) {
        const float w = h_pre[s];
        const float *xs = streams + (size_t)s * H;
        for (uint32_t d = 0; d < H; ++d) u[d] += w * xs[d];
    }
}

static void mhc_scatter(uint32_t S, uint32_t H, float *streams, float *tmp, const float *h_res, const float *h_post,
                        const float *y) {
    for (uint32_t s = 0; s < S; ++s) {
        float *dst = tmp + (size_t)s * H;
        const float hp = h_post[s];
        for (uint32_t d = 0; d < H; ++d) dst[d] = hp * y[d];
        for (uint32_t j = 0; j < S; ++j) {
            const float hr = h_res[s * S + j];
            const float *xj = streams + (size_t)j * H;
            for (uint32_t d = 0; d < H; ++d) dst[d] += hr * xj[d];
        }
    }
    memcpy(streams, tmp, (size_t)S * H * sizeof(float));
}

static void l2_normalize(float *v, uint32_t D) {
    double ss = 0.0;
    for (uint32_t d = 0; d < D; ++d) ss += (double)v[d] * (double)v[d];
    float inv = 1.0f / sqrtf((float)ss + 1e-6f);
    for (uint32_t d = 0; d < D; ++d) v[d] *= inv;
}

static void apply_rope_partial_neox(float *v, const float *inv_freq, uint32_t pos, uint32_t half_d) {
    for (uint32_t i = 0; i < half_d; ++i) {
        float freq = inv_freq[i];
        if (freq == 0.0f) continue;
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = v[i], x1 = v[i + half_d];
        v[i] = x0 * c - x1 * s;
        v[i + half_d] = x1 * c + x0 * s;
    }
}

/* Execute a single routed MoE expert from its contiguous slab [w1 | w3 | w2]
 * (models the Hexagon v81 VTCM-fused expert kernel with zero LPDDR intermediates!) */
static void run_expert_slab(const qwen4_model_t *m, const uint8_t *slab, const float *x_in, float *h1, float *h3,
                            float *y_out) {
    hxr_tensor_desc_t d_w13, d_w2;
    memset(&d_w13, 0, sizeof(d_w13));
    memset(&d_w2, 0, sizeof(d_w2));

    d_w13.dtype = m->expert_dtype;
    d_w13.ndim = 2u;
    d_w13.shape[0] = m->moe_inter;
    d_w13.shape[1] = m->hidden_size;
    d_w13.nbytes = m->expert_w1_bytes;

    d_w2.dtype = m->expert_dtype;
    d_w2.ndim = 2u;
    d_w2.shape[0] = m->hidden_size;
    d_w2.shape[1] = m->moe_inter;
    d_w2.nbytes = m->expert_w2_bytes;

    hxr_tensor_t tw1 = {&d_w13, slab};
    hxr_tensor_t tw3 = {&d_w13, slab + m->expert_w1_bytes};
    hxr_tensor_t tw2 = {&d_w2, slab + m->expert_w1_bytes + m->expert_w3_bytes};

    hexrex_linear_f32(m->dsp, x_in, &tw1, h1, 1u);
    hexrex_linear_f32(m->dsp, x_in, &tw3, h3, 1u);
    for (uint32_t i = 0; i < m->moe_inter; ++i) {
        h1[i] = hexrex_silu_f32(h1[i]) * h3[i];
    }
    hexrex_linear_f32(m->dsp, h1, &tw2, y_out, 1u);
}

static int qwen4_step_one(qwen4_model_t *m, qwen4_state_t *st, int32_t tok, float *out_logits) {
    if (!m || !st || st->cur_pos >= st->max_seq) return HEXREX_ERR_INVALID;
    if (m->gdn_key_heads == 0u || m->attn_kv_heads == 0u || m->experts_per_tok == 0u ||
        m->experts_per_tok > QWEN4_MAX_TOP_K) {
        return HEXREX_ERR_INVALID;
    }

    const uint32_t H = m->hidden_size;
    const uint32_t S = m->hc_count;
    const uint32_t K = m->experts_per_tok;
    const uint32_t pos = st->cur_pos;

    /* 1. Embed token and broadcast to all S mHC streams */
    int rc = hexrex_embed_lookup(&m->embed_tokens, (uint32_t)tok, st->buf_u);
    if (rc != HEXREX_OK) return rc;
    for (uint32_t s = 0; s < S; ++s) {
        memcpy(st->buf_streams + (size_t)s * H, st->buf_u, (size_t)H * sizeof(float));
    }

    /* Optional direct UFS Engram 3-gram lookup ONCE per token (0 RAM pinned!) */
    bool have_engram_vec = false;
    if (m->has_engram_ufs) {
        rc = hexrex_engram_lookup(&m->engram_ufs, st->prev_tok[0], st->prev_tok[1], tok, st->buf_engram_raw);
        if (rc != HEXREX_OK) return rc;
        st->engram_lookups++;
        have_engram_vec = true;
    }

    /* 2. Forward through all layers */
    const uint32_t key_dim = m->gdn_key_heads * m->gdn_head_dim;
    const uint32_t val_dim = m->gdn_val_heads * m->gdn_head_dim;
    const uint32_t gdn_qkv = 2u * key_dim + val_dim;
    const uint32_t gdn_gqa = m->gdn_val_heads / m->gdn_key_heads;
    const float gdn_qsc = 1.0f / sqrtf((float)m->gdn_head_dim);
    const uint32_t attn_kv = m->attn_kv_heads * m->attn_head_dim;
    const uint32_t attn_gqa = m->attn_heads / m->attn_kv_heads;
    if (gdn_gqa == 0u || attn_gqa == 0u) return HEXREX_ERR_INVALID;
    const float attn_sc = 1.0f / sqrtf((float)m->attn_head_dim);

    for (uint32_t l = 0; l < m->num_layers; ++l) {
        const qwen4_layer_w_t *lw = &m->layers[l];
        float h_pre[QWEN4_MAX_HC_STREAMS], h_post[QWEN4_MAX_HC_STREAMS];
        float h_res[QWEN4_MAX_HC_STREAMS * QWEN4_MAX_HC_STREAMS];

        /* ---- Sublayer A: mHC aggregate -> Gated DeltaNet or Full GQA Attention ---- */
        mhc_compute_weights(S, lw->mhc_op_pre, lw->mhc_op_post, lw->mhc_op_res, h_pre, h_post, h_res);
        mhc_aggregate(S, H, st->buf_streams, h_pre, st->buf_u);

        /* Optional Engram conditional memory injection gated by context similarity */
        if (have_engram_vec && lw->has_engram) {
            hexrex_linear_f32(m->dsp, st->buf_engram_raw, &lw->engram_k_proj, st->buf_engram_k, 1u);
            hexrex_linear_f32(m->dsp, st->buf_engram_raw, &lw->engram_v_proj, st->buf_engram_v, 1u);
            hexrex_rmsnorm_f32(st->buf_engram_k, st->buf_engram_k, lw->engram_k_norm, H, m->norm_eps);
            hexrex_rmsnorm_f32(st->buf_norm, st->buf_u, lw->engram_h_norm, H, m->norm_eps);
            double dot = 0.0;
            for (uint32_t d = 0; d < H; ++d) dot += (double)st->buf_norm[d] * (double)st->buf_engram_k[d];
            float alpha = 1.0f / (1.0f + expf(-(float)(dot / sqrt((double)H))));
            for (uint32_t d = 0; d < H; ++d) st->buf_u[d] += alpha * st->buf_engram_v[d];
        }

        hexrex_rmsnorm_f32(st->buf_norm, st->buf_u, lw->input_norm, H, m->norm_eps);

        if (lw->type == 0u) {
            /* Dedicated Gated DeltaNet step */
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->gdn_in_qkv, st->buf_qkv, 1u);
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->gdn_in_z, st->buf_z, 1u);
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->gdn_in_ba, st->buf_ba, 1u);

            /* Causal Conv-K (k=4) + SiLU on qkv */
            const uint32_t ck = m->gdn_conv_k;
            const uint32_t cs = ck - 1u;
            float *cstate = st->gdn_conv[l];
            for (uint32_t c = 0; c < gdn_qkv; ++c) {
                const float *wc = lw->gdn_conv_w + (size_t)c * ck;
                float raw = st->buf_qkv[c];
                float acc = raw * wc[cs];
                for (uint32_t t = 0; t < cs; ++t) {
                    acc += cstate[(size_t)t * gdn_qkv + c] * wc[t];
                }
                /* Shift conv ring for channel c */
                for (uint32_t t = 0; t + 1u < cs; ++t) {
                    cstate[(size_t)t * gdn_qkv + c] = cstate[(size_t)(t + 1u) * gdn_qkv + c];
                }
                if (cs > 0u) cstate[(size_t)(cs - 1u) * gdn_qkv + c] = raw;
                st->buf_qkv[c] = hexrex_silu_f32(acc);
            }

            float *q_all = st->buf_qkv;
            float *k_all = st->buf_qkv + key_dim;
            float *v_all = st->buf_qkv + 2u * key_dim;

            /* L2-normalize Q and K per key head, scale Q by 1/sqrt(D) */
            for (uint32_t kh = 0; kh < m->gdn_key_heads; ++kh) {
                float *qh = q_all + (size_t)kh * m->gdn_head_dim;
                float *k_vec = k_all + (size_t)kh * m->gdn_head_dim;
                l2_normalize(qh, m->gdn_head_dim);
                l2_normalize(k_vec, m->gdn_head_dim);
                for (uint32_t d = 0; d < m->gdn_head_dim; ++d) qh[d] *= gdn_qsc;
            }

            /* Parallel Gated Delta-Rule Recurrence per value head h (restrict pointers for AVX-512/NEON FMA) */
            const uint32_t D = m->gdn_head_dim;
            for (uint32_t vh = 0; vh < m->gdn_val_heads; ++vh) {
                const uint32_t kh = vh / gdn_gqa;
                const float *restrict qh = q_all + (size_t)kh * D;
                const float *restrict k_vec = k_all + (size_t)kh * D;
                const float *restrict v_vec = v_all + (size_t)vh * D;
                const float *restrict z_vec = st->buf_z + (size_t)vh * D;
                float *restrict o_vec = st->buf_gdn_out + (size_t)vh * D;

                float beta = 1.0f / (1.0f + expf(-st->buf_ba[vh]));
                float a_in = st->buf_ba[m->gdn_val_heads + vh] + lw->gdn_dt_bias[vh];
                float softplus = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
                float decay = expf(-expf(lw->gdn_a_log[vh]) * softplus);

                float *restrict Sh = st->gdn_S[l] + (size_t)vh * D * D;
                float pred[256] __attribute__((aligned(64)));
                for (uint32_t j = 0; j < D; ++j) pred[j] = 0.0f;
                for (uint32_t i = 0; i < D; ++i) {
                    float *restrict row = Sh + (size_t)i * D;
                    const float ki = k_vec[i];
                    for (uint32_t j = 0; j < D; ++j) {
                        float sv = row[j] * decay;
                        row[j] = sv;
                        pred[j] += sv * ki;
                    }
                }
                float delta[256] __attribute__((aligned(64)));
                for (uint32_t j = 0; j < D; ++j) {
                    delta[j] = beta * (v_vec[j] - pred[j]);
                    o_vec[j] = 0.0f;
                }
                for (uint32_t i = 0; i < D; ++i) {
                    float *restrict row = Sh + (size_t)i * D;
                    const float ki = k_vec[i];
                    const float qi = qh[i];
                    for (uint32_t j = 0; j < D; ++j) {
                        float sv = row[j] + ki * delta[j];
                        row[j] = sv;
                        o_vec[j] += sv * qi;
                    }
                }
                hexrex_rmsnorm_f32(o_vec, o_vec, lw->gdn_out_norm, D, m->norm_eps);
                for (uint32_t j = 0; j < D; ++j) {
                    o_vec[j] *= hexrex_silu_f32(z_vec[j]);
                }
            }
            hexrex_linear_f32(m->dsp, st->buf_gdn_out, &lw->gdn_out_proj, st->buf_y, 1u);
        } else {
            /* Full GQA Attention layer (zero per-layer malloc for typical seq/head dims) */
            const uint32_t q_dim = m->attn_heads * m->attn_head_dim;
            float *q = st->buf_qkv;
            float *k = q + q_dim;
            float *v = k + attn_kv;
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->attn_q_proj, q, 1u);
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->attn_k_proj, k, 1u);
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->attn_v_proj, v, 1u);

            const uint32_t D = m->attn_head_dim;
            for (uint32_t h = 0; h < m->attn_heads; ++h) {
                hexrex_rmsnorm_f32(q + h * D, q + h * D, lw->attn_q_norm, D, m->norm_eps);
                apply_rope_partial_neox(q + h * D, m->inv_freq, pos, D / 2u);
            }
            float *k_dst = st->k_cache[l] + (size_t)pos * attn_kv;
            float *v_dst = st->v_cache[l] + (size_t)pos * attn_kv;
            for (uint32_t kvh = 0; kvh < m->attn_kv_heads; ++kvh) {
                hexrex_rmsnorm_f32(k + kvh * D, k + kvh * D, lw->attn_k_norm, D, m->norm_eps);
                apply_rope_partial_neox(k + kvh * D, m->inv_freq, pos, D / 2u);
                memcpy(k_dst + kvh * D, k + kvh * D, (size_t)D * sizeof(float));
                memcpy(v_dst + kvh * D, v + kvh * D, (size_t)D * sizeof(float));
            }

            float stack_attn[4096], stack_scores[4096];
            float *attn_out = (q_dim <= 4096u) ? stack_attn : (float *)malloc((size_t)q_dim * sizeof(float));
            float *scores = (pos + 1u <= 4096u) ? stack_scores : (float *)malloc((size_t)(pos + 1u) * sizeof(float));
            if (!attn_out || !scores) {
                if (attn_out != stack_attn) free(attn_out);
                if (scores != stack_scores) free(scores);
                return HEXREX_ERR_NOMEM;
            }

            for (uint32_t h = 0; h < m->attn_heads; ++h) {
                const uint32_t kvh = h / attn_gqa;
                const float *restrict qh = q + h * D;
                float *restrict oh = attn_out + h * D;
                float max_s = -1e30f;
                for (uint32_t p = 0; p <= pos; ++p) {
                    const float *restrict kp = st->k_cache[l] + (size_t)p * attn_kv + kvh * D;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < D; ++d) dot += qh[d] * kp[d];
                    float s = dot * attn_sc;
                    scores[p] = s;
                    if (s > max_s) max_s = s;
                }
                double se = 0.0;
                for (uint32_t p = 0; p <= pos; ++p) {
                    scores[p] = expf(scores[p] - max_s);
                    se += scores[p];
                }
                float inv_se = 1.0f / (float)se;
                memset(oh, 0, (size_t)D * sizeof(float));
                for (uint32_t p = 0; p <= pos; ++p) {
                    float w = scores[p] * inv_se;
                    const float *restrict vp = st->v_cache[l] + (size_t)p * attn_kv + kvh * D;
                    for (uint32_t d = 0; d < D; ++d) oh[d] += w * vp[d];
                }
            }
            hexrex_linear_f32(m->dsp, attn_out, &lw->attn_o_proj, st->buf_y, 1u);
            if (attn_out != stack_attn) free(attn_out);
            if (scores != stack_scores) free(scores);
        }

        mhc_scatter(S, H, st->buf_streams, st->buf_streams_tmp, h_res, h_post, st->buf_y);

        /* ---- Sublayer B: mHC aggregate -> Top-K Sparse MoE (UFS + VTCM-fused) + Shared Expert ---- */
        mhc_compute_weights(S, lw->mhc_moe_pre, lw->mhc_moe_post, lw->mhc_moe_res, h_pre, h_post, h_res);
        mhc_aggregate(S, H, st->buf_streams, h_pre, st->buf_u);
        hexrex_rmsnorm_f32(st->buf_norm, st->buf_u, lw->post_attn_norm, H, m->norm_eps);

        /* Router softmax + Top-K selection */
        hexrex_linear_f32(m->dsp, st->buf_norm, &lw->router_w, st->buf_router, 1u);
        float rmax = st->buf_router[0];
        for (uint32_t e = 1u; e < m->num_experts; ++e)
            if (st->buf_router[e] > rmax) rmax = st->buf_router[e];
        double rsum = 0.0;
        for (uint32_t e = 0; e < m->num_experts; ++e) {
            st->buf_router[e] = expf(st->buf_router[e] - rmax);
            rsum += (double)st->buf_router[e];
        }
        float inv_rsum = 1.0f / (float)rsum;
        for (uint32_t e = 0; e < m->num_experts; ++e) st->buf_router[e] *= inv_rsum;

        uint32_t top_idx[QWEN4_MAX_TOP_K];
        float top_val[QWEN4_MAX_TOP_K];
        for (uint32_t k = 0; k < K; ++k) {
            top_idx[k] = 0u;
            top_val[k] = -1.0f;
        }
        for (uint32_t e = 0; e < m->num_experts; ++e) {
            float p = st->buf_router[e];
            if (p > top_val[K - 1u]) {
                uint32_t j = K - 1u;
                while (j > 0u && p > top_val[j - 1u]) {
                    top_val[j] = top_val[j - 1u];
                    top_idx[j] = top_idx[j - 1u];
                    j--;
                }
                top_val[j] = p;
                top_idx[j] = e;
            }
        }
        float wsum = 0.0f;
        for (uint32_t k = 0; k < K; ++k) wsum += top_val[k];
        float inv_wsum = 1.0f / (wsum + 1e-12f);

        memset(st->buf_moe_acc, 0, (size_t)H * sizeof(float));
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t e = top_idx[k];
            float w = top_val[k] * inv_wsum;
            const uint8_t *slab_ptr = NULL;
            if (m->ufs_streaming && m->has_expert_cache) {
                uint64_t off = lw->experts_desc->offset + (uint64_t)e * m->expert_slab_bytes;
                rc = hexrex_ufs_cache_read_copy(&m->expert_cache, l, e, off, st->buf_expert_slab);
                if (rc != HEXREX_OK) return rc;
                slab_ptr = st->buf_expert_slab;
            } else {
                slab_ptr = lw->experts_mmap + (size_t)e * m->expert_slab_bytes;
            }
            run_expert_slab(m, slab_ptr, st->buf_norm, st->buf_moe_h1, st->buf_moe_h3, st->buf_moe_out);
            for (uint32_t d = 0; d < H; ++d) st->buf_moe_acc[d] += w * st->buf_moe_out[d];
            st->experts_executed++;
        }

        /* Gated shared expert */
        hexrex_linear_f32(m->dsp, st->buf_norm, &lw->shared_w1, st->buf_moe_h1, 1u);
        hexrex_linear_f32(m->dsp, st->buf_norm, &lw->shared_w3, st->buf_moe_h3, 1u);
        for (uint32_t i = 0; i < m->moe_inter; ++i) {
            st->buf_moe_h1[i] = hexrex_silu_f32(st->buf_moe_h1[i]) * st->buf_moe_h3[i];
        }
        hexrex_linear_f32(m->dsp, st->buf_moe_h1, &lw->shared_w2, st->buf_moe_out, 1u);
        double sg_dot = 0.0;
        for (uint32_t d = 0; d < H; ++d) sg_dot += (double)st->buf_norm[d] * (double)lw->shared_gate_w[d];
        float sh_gate = 1.0f / (1.0f + expf(-(float)sg_dot));
        for (uint32_t d = 0; d < H; ++d) {
            st->buf_y[d] = st->buf_moe_acc[d] + sh_gate * st->buf_moe_out[d];
        }

        mhc_scatter(S, H, st->buf_streams, st->buf_streams_tmp, h_res, h_post, st->buf_y);
    }

    st->prev_tok[0] = st->prev_tok[1];
    st->prev_tok[1] = tok;
    st->cur_pos++;

    /* 3. Collapse S streams via mean -> final RMSNorm -> LM head */
    if (out_logits) {
        memset(st->buf_u, 0, (size_t)H * sizeof(float));
        const float inv_s = 1.0f / (float)S;
        for (uint32_t s = 0; s < S; ++s) {
            const float *xs = st->buf_streams + (size_t)s * H;
            for (uint32_t d = 0; d < H; ++d) st->buf_u[d] += xs[d] * inv_s;
        }
        hexrex_rmsnorm_f32(st->buf_norm, st->buf_u, m->final_norm, H, m->norm_eps);
        hexrex_linear_f32(m->dsp, st->buf_norm, &m->lm_head, out_logits, 1u);
    }
    return HEXREX_OK;
}

int qwen4_forward_seq(qwen4_model_t *m, qwen4_state_t *st, const int32_t *tokens, uint32_t M, float *out_logits) {
    if (!m || !st || !tokens || M == 0u) return HEXREX_ERR_INVALID;
    for (uint32_t i = 0; i < M; ++i) {
        bool is_last = (i + 1u == M);
        int rc = qwen4_step_one(m, st, tokens[i], is_last ? out_logits : NULL);
        if (rc != HEXREX_OK) return rc;
    }
    return HEXREX_OK;
}
