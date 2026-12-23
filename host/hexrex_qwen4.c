/*
 * hexrex_qwen4.c — Specialized Bare-Metal Qwen4-35B-A3B (+ 20B Engram) Inference Engine
 *
 * Implements:
 *   - 4-stream Manifold Hyper-Connections (mHC) with Sinkhorn-Knopp doubly-stochastic mixing
 *   - Dedicated Gated DeltaNet (linear_attention) with causal Conv-4, L2 Q/K norm,
 *     exponential decay + delta-rule recurrence, and SiLU-gated RMSNorm (6x HVX DSP ring offload)
 *   - Full GQA Attention with partial NeoX RoPE and QK RMSNorm (6x HVX DSP ring offload)
 *   - 256-Expert Top-8 Sparse MoE + Gated Shared Expert with bounded-RAM UFS LRU streaming
 *     and Hexagon v81 VTCM-fused multi-HVX expert dispatch over zero-copy DMA-BUF SPSC ring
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

static inline uint64_t q4_align128(uint64_t v) {
    return (v + 127ull) & ~127ull;
}

static inline void *q4_arena_ptr(void *base, uint64_t off) {
    return (uint8_t *)base + off;
}

static inline uint64_t q4_w_off(const qwen4_model_t *m, const void *ptr) {
    return (uint64_t)((const uint8_t *)ptr - m->weights_arena);
}

static inline bool q4_tensor_ring_ok(const hxr_tensor_t *t) {
    return t && t->desc && t->data &&
           (t->desc->dtype == HXR_DTYPE_HX4_V81 || t->desc->dtype == HXR_DTYPE_HX2_V81 ||
            t->desc->dtype == HXR_DTYPE_F16 || t->desc->dtype == HXR_DTYPE_F32);
}

static inline uint32_t q4_lm_wgt_flag(const hxr_tensor_t *t) {
    if (!t || !t->desc) return 0u;
    if (t->desc->dtype == HXR_DTYPE_F32) return HEXREX_FLAG_WGT_F32;
    if (t->desc->dtype == HXR_DTYPE_HX4_V81) return HEXREX_FLAG_WGT_HX4;
    if (t->desc->dtype == HXR_DTYPE_HX2_V81) return HEXREX_FLAG_WGT_HX2;
    return 0u;
}

static inline hexrex_cmd_t q4_linear_cmd(const qwen4_model_t *m, uint32_t M, uint64_t a_off, const hxr_tensor_t *w,
                                         uint64_t c_off, uint32_t flags) {
    hexrex_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    if (w->desc->dtype == HXR_DTYPE_F32) {
        cmd.opcode = HEXREX_OP_LINEAR_F32_HVX;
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
    cmd.b_va = q4_w_off(m, w->data);
    cmd.c_va = c_off;
    return cmd;
}

static inline hexrex_cmd_t q4_rmsnorm_cmd(const qwen4_model_t *m, uint32_t M, uint32_t dim, uint64_t in_off,
                                          const float *w_ptr, uint64_t out_off, float eps, uint32_t flags) {
    hexrex_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode = HEXREX_OP_RMSNORM_HVX;
    cmd.flags = flags;
    cmd.m = M;
    cmd.n = dim;
    cmd.k = dim;
    cmd.a_va = in_off;
    cmd.b_va = q4_w_off(m, w_ptr);
    cmd.c_va = out_off;
    cmd.fparam0 = eps;
    return cmd;
}

static bool is_expert_slab_name(const char *name) {
    size_t len = strlen(name);
    const char *suf = ".experts.slabs";
    size_t slen = strlen(suf);
    return len >= slen && strcmp(name + (len - slen), suf) == 0;
}

/* Load a non-expert tensor: if mmap_all/shared is active, zero-copy pointer;
 * if UFS-streaming mode (no_mmap), pread dense tensor directly into contiguous dense_arena DMA-BUF! */
static int load_dense_tensor(qwen4_model_t *m, const char *name, hxr_tensor_t *out, bool optional) {
    int rc = hxr_find_tensor(&m->hxr, name, out);
    if (rc != HEXREX_OK) return optional ? HEXREX_OK : rc;
    if (out->data != NULL) return HEXREX_OK; /* already mapped */

    const size_t nbytes = (size_t)out->desc->nbytes;
    const size_t aligned = (size_t)q4_align128((uint64_t)nbytes);
    if (!m->dense_arena || m->dense_cursor + aligned > m->dense_bytes) return HEXREX_ERR_NOMEM;

    uint8_t *dst = m->dense_arena + m->dense_cursor;
    rc = hxr_pread_tensor(&m->hxr, out->desc, 0u, dst, nbytes);
    if (rc != HEXREX_OK) return rc;
    m->dense_cursor += aligned;
    out->data = dst;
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
    if (dtype == HXR_DTYPE_HX2_V81) return (size_t)(N >> 5) * (size_t)(K >> 5) * sizeof(hx2_v81_tile_t);
    if (dtype == HXR_DTYPE_F32) return (size_t)N * K * sizeof(float);
    return (size_t)N * K * sizeof(uint16_t);
}

int qwen4_model_load(qwen4_model_t *m, const char *hxr_path, const char *engram_hxen_path, size_t expert_ram_budget,
                     bool ufs_streaming, hexrex_dsp_session_t *dsp) {
    if (!m || !hxr_path) return HEXREX_ERR_INVALID;
    memset(m, 0, sizeof(*m));
    m->dsp = dsp;
    m->ufs_streaming = ufs_streaming;
    m->dense_fd = -1;
    m->weights_fd = -1;

    /* In UFS streaming mode, pass mmap_all=false so giant MoE expert tables NEVER enter RSS!
     * In non-streaming mode with DSP session, open directly into a contiguous shared DMA-BUF! */
    int rc;
    if (!ufs_streaming && dsp != NULL) {
        rc = hxr_open_shared(&m->hxr, hxr_path, dsp, 4096u);
    } else {
        rc = hxr_open(&m->hxr, hxr_path, !ufs_streaming);
    }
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

    /* Pre-allocate ONE contiguous shared DMA-BUF for all resident non-expert dense tensors in UFS streaming mode! */
    if (ufs_streaming) {
        uint64_t dense_total = 0u;
        for (uint32_t i = 0u; i < m->hxr.hdr.num_tensors; ++i) {
            const hxr_tensor_desc_t *d = &m->hxr.descs[i];
            if (is_expert_slab_name(d->name)) continue;
            dense_total += q4_align128(d->nbytes);
        }
        dense_total += q4_align128((uint64_t)(m->attn_head_dim / 2u) * sizeof(float)) + 256u;
        m->dense_bytes = (size_t)dense_total;
        if (dsp != NULL) {
            m->dense_arena = (uint8_t *)hexrex_sess_alloc_shared(dsp, m->dense_bytes, &m->dense_fd);
            if (m->dense_arena) m->dense_sess = dsp;
        }
        if (!m->dense_arena) {
            if (posix_memalign((void **)&m->dense_arena, 128u, m->dense_bytes) != 0) goto fail;
            memset(m->dense_arena, 0, m->dense_bytes);
        }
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

        /* Optional Manifold Hyper-Connections (mHC): absent on vanilla Qwen3-MoE -> identity S=1 residual! */
        snprintf(name, sizeof(name), "model.layers.%u.mhc_op.pre", l);
        if (load_dense_f32(m, name, &lw->mhc_op_pre, true) != HEXREX_OK) goto fail;
        if (lw->mhc_op_pre != NULL) {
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
        } else if (l == 0u) {
            m->hc_count = 1u;
        }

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

        /* MoE router + optional shared expert (supports both w1/w3/w2 and HF gate_proj/up_proj/down_proj!) */
        snprintf(name, sizeof(name), "model.layers.%u.mlp.gate.weight", l);
        if (load_dense_tensor(m, name, &lw->router_w, false) != HEXREX_OK) goto fail;

        snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_expert.w1.weight", l);
        if (load_dense_tensor(m, name, &lw->shared_w1, true) != HEXREX_OK) goto fail;
        if (!lw->shared_w1.desc) {
            snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_expert.gate_proj.weight", l);
            if (load_dense_tensor(m, name, &lw->shared_w1, true) != HEXREX_OK) goto fail;
        }
        if (lw->shared_w1.desc) {
            snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_expert.w3.weight", l);
            if (load_dense_tensor(m, name, &lw->shared_w3, true) != HEXREX_OK) goto fail;
            if (!lw->shared_w3.desc) {
                snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_expert.up_proj.weight", l);
                if (load_dense_tensor(m, name, &lw->shared_w3, false) != HEXREX_OK) goto fail;
            }
            snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_expert.w2.weight", l);
            if (load_dense_tensor(m, name, &lw->shared_w2, true) != HEXREX_OK) goto fail;
            if (!lw->shared_w2.desc) {
                snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_expert.down_proj.weight", l);
                if (load_dense_tensor(m, name, &lw->shared_w2, false) != HEXREX_OK) goto fail;
            }
            snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_expert_gate.weight", l);
            if (load_dense_f32(m, name, &lw->shared_gate_w, true) != HEXREX_OK) goto fail;
            lw->has_shared_expert = true;
        }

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

    /* Initialize bounded-RAM O(1) Zero-Copy DMA-BUF UFS LRU cache for routed MoE experts */
    if (ufs_streaming && m->expert_slab_bytes > 0u) {
        size_t stride = (m->expert_slab_bytes + 127u) & ~((size_t)127u);
        size_t budget = expert_ram_budget;
        if (budget < stride * QWEN4_MAX_TOP_K) budget = stride * QWEN4_MAX_TOP_K;
        if (budget > HEXREX_DMABUF_CEILING) budget = HEXREX_DMABUF_CEILING;
        if (hexrex_ufs_cache_init_shared(&m->expert_cache, m->dsp, m->hxr.fd, m->expert_slab_bytes, budget, true) !=
            HEXREX_OK) {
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

    /* Publish weights arena + inv_freq tail for DSP SPSC ring execution */
    const size_t freq_bytes = (size_t)half_d * sizeof(float);
    if (ufs_streaming && m->dense_arena && m->dense_sess) {
        if (m->dense_cursor + freq_bytes <= m->dense_bytes) {
            m->inv_freq_off = (uint64_t)m->dense_cursor;
            memcpy(m->dense_arena + m->inv_freq_off, m->inv_freq, freq_bytes);
            m->dense_cursor += (size_t)q4_align128((uint64_t)freq_bytes);
            m->weights_arena = m->dense_arena;
            m->weights_bytes = m->dense_bytes;
            m->weights_fd = m->dense_fd;
            m->weights_ring_ready = true;
        }
    } else if (!ufs_streaming && m->hxr.dmabuf_sess != NULL && m->hxr.tail_offset > 0u &&
               (uint64_t)m->hxr.tail_offset + freq_bytes <= (uint64_t)m->hxr.dmabuf_size) {
        m->weights_arena = (uint8_t *)m->hxr.map_base;
        m->weights_bytes = m->hxr.dmabuf_size;
        m->weights_fd = m->hxr.dmabuf_fd;
        m->inv_freq_off = (uint64_t)m->hxr.tail_offset;
        memcpy(m->weights_arena + m->inv_freq_off, m->inv_freq, freq_bytes);
        m->weights_ring_ready = true;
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
    if (m->dense_arena) {
        if (m->dense_sess) {
            hexrex_sess_free_shared(m->dense_sess, m->dense_arena, m->dense_bytes);
        } else {
            free(m->dense_arena);
        }
    }
    free(m->inv_freq);
    hxr_close(&m->hxr);
    memset(m, 0, sizeof(*m));
}

static void mhc_compute_weights(uint32_t S, const float *pre_logits, const float *post_logits, const float *res_logits,
                                float *h_pre, float *h_post, float *h_res);

int qwen4_state_alloc(qwen4_state_t *st, const qwen4_model_t *m, uint32_t max_seq) {
    if (!st || !m || max_seq == 0u) return HEXREX_ERR_INVALID;
    memset(st, 0, sizeof(*st));
    st->max_seq = max_seq;
    st->prev_tok[0] = 0;
    st->prev_tok[1] = 0;
    st->acts_fd = -1;

    const uint32_t CMAX = QWEN4_PREFILL_CHUNK;
    const uint32_t H = m->hidden_size;
    const uint32_t S = m->hc_count;
    const uint32_t key_dim = m->gdn_key_heads * m->gdn_head_dim;
    const uint32_t val_dim = m->gdn_val_heads * m->gdn_head_dim;
    const uint32_t gdn_qkv = 2u * key_dim + val_dim;
    const uint32_t attn_q = m->attn_heads * m->attn_head_dim;
    const uint32_t attn_kv = m->attn_kv_heads * m->attn_head_dim;
    const uint32_t max_qkv = (gdn_qkv > (attn_q + 2u * attn_kv)) ? gdn_qkv : (attn_q + 2u * attn_kv);

    /* Layout ONE contiguous 128B-aligned shared arena for C=32 batched scratch + DSP-resident mHC
     * streams/coeffs + Batched HMX MoE descriptors + Top-K/logits + persistent GDN/KV states */
    uint64_t cur = 0u;
    st->off_streams = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * S * H * sizeof(float));
    st->off_streams_tmp = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * S * H * sizeof(float));
    st->off_u = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * H * sizeof(float));
    st->off_norm = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * H * sizeof(float));
    st->off_y = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * H * sizeof(float));
    st->off_qkv = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * max_qkv * sizeof(float));
    st->off_z = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * val_dim * sizeof(float));
    st->off_ba = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * m->gdn_val_heads * 2u * sizeof(float));
    st->off_gdn_out = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * val_dim * sizeof(float));
    st->off_attn_out = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * attn_q * sizeof(float));
    st->off_router = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * m->num_experts * sizeof(float));
    st->off_moe_acc = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * H * sizeof(float));
    st->off_moe_h1 = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * m->moe_inter * sizeof(float));
    st->off_moe_h3 = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * m->moe_inter * sizeof(float));
    st->off_moe_out = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * H * sizeof(float));
    st->off_engram_raw = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * H * sizeof(float));
    st->off_engram_k = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * H * sizeof(float));
    st->off_engram_v = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * H * sizeof(float));

    st->off_gdn_c32_q = cur;
    cur = q4_align128(cur + 32ull * 128ull * sizeof(uint16_t));
    st->off_gdn_c32_k = cur;
    cur = q4_align128(cur + 32ull * 128ull * sizeof(uint16_t));
    st->off_gdn_c32_v = cur;
    cur = q4_align128(cur + 32ull * 128ull * sizeof(uint16_t));
    st->off_gdn_c32_gb = cur;
    cur = q4_align128(cur + 64ull * sizeof(float));
    st->off_gdn_c32_so = cur;
    cur = q4_align128(cur + (128ull * 128ull + 32ull * 128ull) * sizeof(float));

    st->off_topk = cur;
    cur = q4_align128(cur + sizeof(hexrex_topk_row_t));
    st->off_logits = cur;
    cur = q4_align128(cur + (uint64_t)m->vocab_size * sizeof(float));

    st->expert_slab_stride = q4_align128(m->expert_slab_bytes ? (uint64_t)m->expert_slab_bytes : 128ull);
    st->off_expert_slabs = cur;
    cur = q4_align128(cur + (uint64_t)QWEN4_MAX_TOP_K * st->expert_slab_stride);

    st->off_moe_batch_descs = cur;
    cur = q4_align128(cur + (uint64_t)CMAX * QWEN4_MAX_TOP_K * sizeof(hexrex_moe_batch_desc_t));

    for (uint32_t l = 0u; l < m->num_layers; ++l) {
        st->off_mhc_op_pre[l] = cur;
        cur = q4_align128(cur + (uint64_t)S * sizeof(float));
        st->off_mhc_op_scat[l] = cur;
        cur = q4_align128(cur + (uint64_t)(S + S * S) * sizeof(float));
        st->off_mhc_moe_pre[l] = cur;
        cur = q4_align128(cur + (uint64_t)S * sizeof(float));
        st->off_mhc_moe_scat[l] = cur;
        cur = q4_align128(cur + (uint64_t)(S + S * S) * sizeof(float));

        if (m->layers[l].type == 0u) {
            st->off_gdn_desc[l] = cur;
            cur = q4_align128(cur + sizeof(hexrex_gdn_desc_t));
            st->off_gdn_S[l] = cur;
            cur = q4_align128(cur + (uint64_t)m->gdn_val_heads * m->gdn_head_dim * m->gdn_head_dim * sizeof(float));
            st->off_gdn_conv[l] = cur;
            cur = q4_align128(cur + (uint64_t)(m->gdn_conv_k - 1u) * gdn_qkv * sizeof(float));
        } else {
            st->off_gqa_desc[l] = cur;
            cur = q4_align128(cur + sizeof(hexrex_gqa_desc_t));
            st->off_k_cache[l] = cur;
            cur = q4_align128(cur + (uint64_t)max_seq * attn_kv * sizeof(float));
            st->off_v_cache[l] = cur;
            cur = q4_align128(cur + (uint64_t)max_seq * attn_kv * sizeof(float));
        }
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

    st->buf_streams = (float *)q4_arena_ptr(st->acts_arena, st->off_streams);
    st->buf_streams_tmp = (float *)q4_arena_ptr(st->acts_arena, st->off_streams_tmp);
    st->buf_u = (float *)q4_arena_ptr(st->acts_arena, st->off_u);
    st->buf_norm = (float *)q4_arena_ptr(st->acts_arena, st->off_norm);
    st->buf_y = (float *)q4_arena_ptr(st->acts_arena, st->off_y);
    st->buf_qkv = (float *)q4_arena_ptr(st->acts_arena, st->off_qkv);
    st->buf_z = (float *)q4_arena_ptr(st->acts_arena, st->off_z);
    st->buf_ba = (float *)q4_arena_ptr(st->acts_arena, st->off_ba);
    st->buf_gdn_out = (float *)q4_arena_ptr(st->acts_arena, st->off_gdn_out);
    st->buf_attn_out = (float *)q4_arena_ptr(st->acts_arena, st->off_attn_out);
    st->buf_router = (float *)q4_arena_ptr(st->acts_arena, st->off_router);
    st->buf_moe_acc = (float *)q4_arena_ptr(st->acts_arena, st->off_moe_acc);
    st->buf_moe_h1 = (float *)q4_arena_ptr(st->acts_arena, st->off_moe_h1);
    st->buf_moe_h3 = (float *)q4_arena_ptr(st->acts_arena, st->off_moe_h3);
    st->buf_moe_out = (float *)q4_arena_ptr(st->acts_arena, st->off_moe_out);
    st->buf_engram_raw = (float *)q4_arena_ptr(st->acts_arena, st->off_engram_raw);
    st->buf_engram_k = (float *)q4_arena_ptr(st->acts_arena, st->off_engram_k);
    st->buf_engram_v = (float *)q4_arena_ptr(st->acts_arena, st->off_engram_v);
    st->buf_gdn_c32_q = (uint16_t *)q4_arena_ptr(st->acts_arena, st->off_gdn_c32_q);
    st->buf_gdn_c32_k = (uint16_t *)q4_arena_ptr(st->acts_arena, st->off_gdn_c32_k);
    st->buf_gdn_c32_v = (uint16_t *)q4_arena_ptr(st->acts_arena, st->off_gdn_c32_v);
    st->buf_gdn_c32_gb = (float *)q4_arena_ptr(st->acts_arena, st->off_gdn_c32_gb);
    st->buf_gdn_c32_so = (float *)q4_arena_ptr(st->acts_arena, st->off_gdn_c32_so);
    st->buf_topk = (hexrex_topk_row_t *)q4_arena_ptr(st->acts_arena, st->off_topk);
    st->buf_logits = (float *)q4_arena_ptr(st->acts_arena, st->off_logits);
    st->buf_expert_slab = (uint8_t *)q4_arena_ptr(st->acts_arena, st->off_expert_slabs);
    st->buf_moe_batch_descs = (hexrex_moe_batch_desc_t *)q4_arena_ptr(st->acts_arena, st->off_moe_batch_descs);

    const float gdn_qsc = 1.0f / sqrtf((float)m->gdn_head_dim);
    const float attn_sc = 1.0f / sqrtf((float)m->attn_head_dim);
    for (uint32_t l = 0u; l < m->num_layers; ++l) {
        const qwen4_layer_w_t *lw = &m->layers[l];

        /* Precompute static Sinkhorn-Knopp mHC coeffs ONCE into acts_arena for zero-overhead DSP mHC! */
        float *op_pre = (float *)q4_arena_ptr(st->acts_arena, st->off_mhc_op_pre[l]);
        float *op_scat = (float *)q4_arena_ptr(st->acts_arena, st->off_mhc_op_scat[l]);
        mhc_compute_weights(S, lw->mhc_op_pre, lw->mhc_op_post, lw->mhc_op_res, op_pre, op_scat, op_scat + S);
        float *moe_pre = (float *)q4_arena_ptr(st->acts_arena, st->off_mhc_moe_pre[l]);
        float *moe_scat = (float *)q4_arena_ptr(st->acts_arena, st->off_mhc_moe_scat[l]);
        mhc_compute_weights(S, lw->mhc_moe_pre, lw->mhc_moe_post, lw->mhc_moe_res, moe_pre, moe_scat, moe_scat + S);

        if (lw->type == 0u) {
            st->gdn_S[l] = (float *)q4_arena_ptr(st->acts_arena, st->off_gdn_S[l]);
            st->gdn_conv[l] = (float *)q4_arena_ptr(st->acts_arena, st->off_gdn_conv[l]);
            if (m->weights_ring_ready) {
                hexrex_gdn_desc_t *gd = (hexrex_gdn_desc_t *)q4_arena_ptr(st->acts_arena, st->off_gdn_desc[l]);
                memset(gd, 0, sizeof(*gd));
                gd->qkv_off = st->off_qkv;
                gd->z_off = st->off_z;
                gd->ba_off = st->off_ba;
                gd->out_off = st->off_gdn_out;
                gd->state_s_off = st->off_gdn_S[l];
                gd->conv_st_off = st->off_gdn_conv[l];
                gd->conv_w_off = q4_w_off(m, lw->gdn_conv_w);
                gd->a_log_w_off = q4_w_off(m, lw->gdn_a_log);
                gd->dt_bias_w_off = q4_w_off(m, lw->gdn_dt_bias);
                gd->norm_w_off = q4_w_off(m, lw->gdn_out_norm);
                gd->key_heads = m->gdn_key_heads;
                gd->val_heads = m->gdn_val_heads;
                gd->head_dim = m->gdn_head_dim;
                gd->conv_k = m->gdn_conv_k;
                gd->norm_eps = m->norm_eps;
                gd->q_scale = gdn_qsc;
            }
        } else {
            st->k_cache[l] = (float *)q4_arena_ptr(st->acts_arena, st->off_k_cache[l]);
            st->v_cache[l] = (float *)q4_arena_ptr(st->acts_arena, st->off_v_cache[l]);
            if (m->weights_ring_ready) {
                hexrex_gqa_desc_t *ga = (hexrex_gqa_desc_t *)q4_arena_ptr(st->acts_arena, st->off_gqa_desc[l]);
                memset(ga, 0, sizeof(*ga));
                ga->q_off = st->off_qkv;
                ga->k_off = st->off_qkv + (uint64_t)CMAX * attn_q * sizeof(float);
                ga->v_off = st->off_qkv + (uint64_t)CMAX * (attn_q + attn_kv) * sizeof(float);
                ga->out_off = st->off_attn_out;
                ga->k_cache_off = st->off_k_cache[l];
                ga->v_cache_off = st->off_v_cache[l];
                ga->q_norm_w_off = q4_w_off(m, lw->attn_q_norm);
                ga->k_norm_w_off = q4_w_off(m, lw->attn_k_norm);
                ga->inv_freq_w_off = m->inv_freq_off;
                ga->num_heads = m->attn_heads;
                ga->num_kv_heads = m->attn_kv_heads;
                ga->head_dim = m->attn_head_dim;
                ga->sliding_win = 0u;
                ga->norm_eps = m->norm_eps;
                ga->attn_scale = attn_sc;
            }
        }
    }

    if (st->acts_sess && m->weights_ring_ready) {
        if (hexrex_sess_bind_arena(m->dsp, 0u, m->weights_arena, m->weights_fd, (uint64_t)m->weights_bytes,
                                   st->acts_arena, st->acts_fd, (uint64_t)st->acts_bytes) == HEXREX_OK) {
            st->dsp_ring_active = true;
            st->needs_full_inval = true;
            /* Bind UFS LRU expert slab cache DMA-BUF directly into Arena Slot 2 (weights-only, ZERO expert memcpy!) */
            if (m->ufs_streaming && m->has_expert_cache && m->expert_cache.arena &&
                hexrex_sess_bind_arena(m->dsp, QWEN4_UFS_ARENA_SLOT, m->expert_cache.arena, m->expert_cache.arena_fd,
                                       (uint64_t)m->expert_cache.arena_bytes, NULL, -1, 0u) == HEXREX_OK) {
                st->ufs_slot_bound = true;
            }
        }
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
    st->needs_full_inval = true;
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
    if (st->ufs_slot_bound && st->acts_sess) {
        hexrex_sess_unbind_arena(st->acts_sess, QWEN4_UFS_ARENA_SLOT);
    }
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

int qwen4_prefix_snap_init(qwen4_prefix_snap_t *snap, const qwen4_model_t *m, uint32_t max_tokens, bool save_logits) {
    if (!snap || !m || max_tokens == 0u) return HEXREX_ERR_INVALID;
    memset(snap, 0, sizeof(*snap));
    uint32_t n_gdn = 0u;
    for (uint32_t l = 0u; l < m->num_layers; ++l) {
        if (m->layers[l].type == 0u) n_gdn++;
    }
    const uint32_t gdn_qkv = 2u * m->gdn_key_heads * m->gdn_head_dim + m->gdn_val_heads * m->gdn_head_dim;
    snap->max_tokens = max_tokens;
    snap->num_gdn_layers = n_gdn;
    snap->gdn_s_bytes = (size_t)m->gdn_val_heads * m->gdn_head_dim * m->gdn_head_dim * sizeof(float);
    snap->gdn_conv_bytes = (size_t)(m->gdn_conv_k - 1u) * gdn_qkv * sizeof(float);
    snap->vocab_size = m->vocab_size;
    snap->tokens = (int32_t *)calloc(max_tokens, sizeof(int32_t));
    if (!snap->tokens) goto fail;
    if (n_gdn > 0u) {
        snap->gdn_s_blob = (float *)malloc((size_t)n_gdn * snap->gdn_s_bytes);
        snap->gdn_conv_blob = (float *)malloc((size_t)n_gdn * snap->gdn_conv_bytes);
        if (!snap->gdn_s_blob || !snap->gdn_conv_blob) goto fail;
    }
    if (save_logits) {
        snap->last_logits = (float *)malloc((size_t)m->vocab_size * sizeof(float));
        if (!snap->last_logits) goto fail;
    }
    return HEXREX_OK;
fail:
    qwen4_prefix_snap_free(snap);
    return HEXREX_ERR_NOMEM;
}

void qwen4_prefix_snap_free(qwen4_prefix_snap_t *snap) {
    if (!snap) return;
    free(snap->tokens);
    free(snap->gdn_s_blob);
    free(snap->gdn_conv_blob);
    free(snap->last_logits);
    memset(snap, 0, sizeof(*snap));
}

int qwen4_state_save_snap(const qwen4_model_t *m, const qwen4_state_t *st, const int32_t *tokens, uint32_t n_tokens,
                          const float *last_logits, qwen4_prefix_snap_t *snap) {
    if (!m || !st || !tokens || !snap || !snap->tokens || n_tokens > snap->max_tokens || n_tokens != st->cur_pos) {
        return HEXREX_ERR_INVALID;
    }
    memcpy(snap->tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    snap->cur_pos = st->cur_pos;
    snap->prev_tok[0] = st->prev_tok[0];
    snap->prev_tok[1] = st->prev_tok[1];
    uint32_t gi = 0u;
    for (uint32_t l = 0u; l < m->num_layers; ++l) {
        if (m->layers[l].type != 0u) continue;
        memcpy((uint8_t *)snap->gdn_s_blob + (size_t)gi * snap->gdn_s_bytes, st->gdn_S[l], snap->gdn_s_bytes);
        memcpy((uint8_t *)snap->gdn_conv_blob + (size_t)gi * snap->gdn_conv_bytes, st->gdn_conv[l],
               snap->gdn_conv_bytes);
        gi++;
    }
    if (last_logits && snap->last_logits) {
        memcpy(snap->last_logits, last_logits, (size_t)snap->vocab_size * sizeof(float));
        snap->has_last_logits = true;
    } else {
        snap->has_last_logits = false;
    }
    snap->valid = true;
    return HEXREX_OK;
}

int qwen4_state_restore_snap(const qwen4_model_t *m, qwen4_state_t *st, const qwen4_prefix_snap_t *snap) {
    if (!m || !st || !snap || !snap->valid || snap->cur_pos > st->max_seq) return HEXREX_ERR_INVALID;
    st->cur_pos = snap->cur_pos;
    st->prev_tok[0] = snap->prev_tok[0];
    st->prev_tok[1] = snap->prev_tok[1];
    uint32_t gi = 0u;
    for (uint32_t l = 0u; l < m->num_layers; ++l) {
        if (m->layers[l].type != 0u) continue;
        memcpy(st->gdn_S[l], (const uint8_t *)snap->gdn_s_blob + (size_t)gi * snap->gdn_s_bytes, snap->gdn_s_bytes);
        memcpy(st->gdn_conv[l], (const uint8_t *)snap->gdn_conv_blob + (size_t)gi * snap->gdn_conv_bytes,
               snap->gdn_conv_bytes);
        gi++;
    }
    st->needs_full_inval = true;
    return HEXREX_OK;
}

/* ============================================================================
 * Manifold Hyper-Connections (mHC) Helpers: Sinkhorn-Knopp Doubly-Stochastic Mixing
 * ============================================================================ */
static void mhc_compute_weights(uint32_t S, const float *pre_logits, const float *post_logits, const float *res_logits,
                                float *h_pre, float *h_post, float *h_res) {
    if (!pre_logits || !post_logits || !res_logits) {
        for (uint32_t i = 0u; i < S; ++i) {
            h_pre[i] = (i == 0u) ? 1.0f : 0.0f;
            h_post[i] = 1.0f;
            for (uint32_t j = 0u; j < S; ++j) h_res[i * S + j] = (i == j) ? 1.0f : 0.0f;
        }
        return;
    }
    float mx = pre_logits[0];
    for (uint32_t i = 1u; i < S; ++i)
        if (pre_logits[i] > mx) mx = pre_logits[i];
    float sum = 0.0f;
    for (uint32_t i = 0u; i < S; ++i) {
        h_pre[i] = expf(pre_logits[i] - mx);
        sum += h_pre[i];
    }
    for (uint32_t i = 0u; i < S; ++i) h_pre[i] /= sum;

    for (uint32_t i = 0u; i < S; ++i) h_post[i] = 2.0f / (1.0f + expf(-post_logits[i]));

    float rmax = res_logits[0];
    for (uint32_t i = 1u; i < S * S; ++i)
        if (res_logits[i] > rmax) rmax = res_logits[i];
    for (uint32_t i = 0u; i < S * S; ++i) h_res[i] = expf(res_logits[i] - rmax);

    for (int it = 0; it < 8; ++it) {
        for (uint32_t r = 0u; r < S; ++r) {
            float rs = 0.0f;
            for (uint32_t c = 0u; c < S; ++c) rs += h_res[r * S + c];
            float inv = 1.0f / (rs + 1e-12f);
            for (uint32_t c = 0u; c < S; ++c) h_res[r * S + c] *= inv;
        }
        for (uint32_t c = 0u; c < S; ++c) {
            float cs = 0.0f;
            for (uint32_t r = 0u; r < S; ++r) cs += h_res[r * S + c];
            float inv = 1.0f / (cs + 1e-12f);
            for (uint32_t r = 0u; r < S; ++r) h_res[r * S + c] *= inv;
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

/* Host fallback: execute a single routed MoE expert from its contiguous slab [w1 | w3 | w2] */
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

static inline uint32_t qwen4_moe_dtype_flag(uint32_t dtype) {
    if (dtype == HXR_DTYPE_F32) return HEXREX_FLAG_WGT_F32;
    if (dtype == HXR_DTYPE_HX2_V81) return HEXREX_FLAG_WGT_HX2;
    return 0u;
}

static inline bool qwen4_moe_dtype_ring_ok(uint32_t dtype) {
    return dtype == HXR_DTYPE_HX4_V81 || dtype == HXR_DTYPE_HX2_V81 || dtype == HXR_DTYPE_F32;
}

/* Collapse final token's S mHC streams -> final RMSNorm -> NPU-resident LM head (Top-K and/or full logits) */
static int qwen4_lm_head_exec(qwen4_model_t *m, qwen4_state_t *st, const float *last_streams, bool ring_ok,
                              float *out_logits, hexrex_topk_row_t *out_topk, uint32_t k_top) {
    const uint32_t H = m->hidden_size;
    const uint32_t S = m->hc_count;
    const uint32_t V = m->vocab_size;

    memset(st->buf_u, 0, (size_t)H * sizeof(float));
    const float inv_s = 1.0f / (float)S;
    for (uint32_t s = 0u; s < S; ++s) {
        const float *xs = last_streams + (size_t)s * H;
        for (uint32_t d = 0u; d < H; ++d) st->buf_u[d] += xs[d] * inv_s;
    }

    uint32_t eff_k = k_top;
    if (eff_k == 0u) eff_k = 1u;
    if (eff_k > HEXREX_LM_TOPK_MAX) eff_k = HEXREX_LM_TOPK_MAX;
    if (eff_k > V) eff_k = V;

    if (ring_ok && q4_tensor_ring_ok(&m->lm_head)) {
        hexrex_cmd_t lcmds[2];
        lcmds[0] =
            q4_rmsnorm_cmd(m, 1u, H, st->off_u, m->final_norm, st->off_norm, m->norm_eps, HEXREX_FLAG_SKIP_CACHE_FLUSH);
        lcmds[0].sync_in_bytes = H * (uint32_t)sizeof(float);

        memset(&lcmds[1], 0, sizeof(lcmds[1]));
        lcmds[1].opcode = HEXREX_OP_LM_HEAD_TOPK_HVX;
        lcmds[1].m = 1u;
        lcmds[1].n = V;
        lcmds[1].k = H;
        lcmds[1].a_va = st->off_norm;
        lcmds[1].b_va = q4_w_off(m, m->lm_head.data);
        lcmds[1].aux0 = eff_k;
        const uint32_t wf = q4_lm_wgt_flag(&m->lm_head);
        if (out_logits != NULL && out_topk != NULL) {
            lcmds[1].flags = HEXREX_FLAG_SKIP_CACHE_INVAL | wf | HEXREX_FLAG_LM_DUAL_OUT;
            lcmds[1].c_va = st->off_logits;
            lcmds[1].d_va = st->off_topk;
            lcmds[1].sync_out_bytes = V * (uint32_t)sizeof(float);
        } else if (out_logits != NULL) {
            lcmds[1].flags = HEXREX_FLAG_SKIP_CACHE_INVAL | wf;
            lcmds[1].c_va = st->off_logits;
            lcmds[1].sync_out_bytes = V * (uint32_t)sizeof(float);
        } else {
            lcmds[1].flags = HEXREX_FLAG_SKIP_CACHE_INVAL | wf | HEXREX_FLAG_LM_TOPK_ONLY;
            lcmds[1].c_va = st->off_topk;
            lcmds[1].sync_out_bytes = (uint32_t)sizeof(hexrex_topk_row_t);
        }

        int rc = hexrex_sess_ring_exec_batch(m->dsp, lcmds, NULL, 2u);
        if (rc != HEXREX_OK) return rc;
        if (out_logits) memcpy(out_logits, st->buf_logits, (size_t)V * sizeof(float));
        if (out_topk) *out_topk = st->buf_topk[0];
        return HEXREX_OK;
    }

    hexrex_rmsnorm_f32(st->buf_norm, st->buf_u, m->final_norm, H, m->norm_eps);
    float *lg = out_logits ? out_logits : st->buf_logits;
    hexrex_linear_f32(m->dsp, st->buf_norm, &m->lm_head, lg, 1u);
    if (out_topk) {
        hexrex_topk_row_t tk;
        for (uint32_t i = 0u; i < HEXREX_LM_TOPK_MAX; ++i) {
            tk.ids[i] = -1;
            tk.vals[i] = -3.402823466e38f;
        }
        for (uint32_t v = 0u; v < V; ++v) {
            float val = lg[v];
            if (val > tk.vals[eff_k - 1u]) {
                uint32_t j = eff_k - 1u;
                while (j > 0u && val > tk.vals[j - 1u]) {
                    tk.vals[j] = tk.vals[j - 1u];
                    tk.ids[j] = tk.ids[j - 1u];
                    j--;
                }
                tk.vals[j] = val;
                tk.ids[j] = (int32_t)v;
            }
        }
        *out_topk = tk;
    }
    return HEXREX_OK;
}

static inline hexrex_cmd_t q4_mhc_cmd(uint32_t mode, uint32_t M, uint32_t S, uint32_t H, uint64_t off_streams,
                                      uint64_t off_coeffs, uint64_t off_uy, uint64_t off_tmp, uint32_t flags) {
    hexrex_cmd_t c;
    memset(&c, 0, sizeof(c));
    c.opcode = HEXREX_OP_MHC_HVX;
    c.flags = flags;
    c.m = M;
    c.k = H;
    c.aux0 = mode;
    c.aux1 = S;
    c.a_va = off_streams;
    c.b_va = off_coeffs;
    c.c_va = off_uy;
    c.d_va = off_tmp;
    return c;
}

static inline hexrex_cmd_t q4_engram_gate_cmd(uint32_t M, uint32_t H, uint64_t off_norm, uint64_t off_k, uint64_t off_v,
                                              uint64_t off_u, uint32_t flags) {
    hexrex_cmd_t c;
    memset(&c, 0, sizeof(c));
    c.opcode = HEXREX_OP_ENGRAM_GATE_HVX;
    c.flags = flags;
    c.m = M;
    c.k = H;
    c.a_va = off_norm;
    c.b_va = off_k;
    c.d_va = off_v;
    c.c_va = off_u;
    c.fparam0 = 1.0f / sqrtf((float)H);
    return c;
}

static inline bool q4_sublayer_a_ring_ok(const qwen4_layer_w_t *lw, bool ring_ok, bool have_engram_vec) {
    if (!ring_ok || !q4_tensor_ring_ok(&lw->router_w)) return false;
    if (have_engram_vec && lw->has_engram) {
        if (!q4_tensor_ring_ok(&lw->engram_k_proj) || !q4_tensor_ring_ok(&lw->engram_v_proj)) return false;
    }
    if (lw->type == 0u) {
        return q4_tensor_ring_ok(&lw->gdn_in_qkv) && q4_tensor_ring_ok(&lw->gdn_in_z) &&
               q4_tensor_ring_ok(&lw->gdn_in_ba) && q4_tensor_ring_ok(&lw->gdn_out_proj);
    }
    return q4_tensor_ring_ok(&lw->attn_q_proj) && q4_tensor_ring_ok(&lw->attn_k_proj) &&
           q4_tensor_ring_ok(&lw->attn_v_proj) && q4_tensor_ring_ok(&lw->attn_o_proj);
}

static inline bool q4_sublayer_b_ring_ok(const qwen4_layer_w_t *lw, bool ring_ok) {
    if (!ring_ok) return false;
    if (!lw->has_shared_expert) return true;
    return q4_tensor_ring_ok(&lw->shared_w1) && q4_tensor_ring_ok(&lw->shared_w3) &&
           q4_tensor_ring_ok(&lw->shared_w2) && qwen4_moe_dtype_ring_ok(lw->shared_w1.desc->dtype);
}

static int qwen4_step_one(qwen4_model_t *m, qwen4_state_t *st, int32_t tok, float *out_logits,
                          hexrex_topk_row_t *out_topk, uint32_t k_top) {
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

    /* Optional direct UFS Engram 3-gram lookup ONCE per token (parallel QD=num_heads, 0 RAM pinned!) */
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
    const uint32_t attn_q = m->attn_heads * m->attn_head_dim;
    const uint32_t attn_kv = m->attn_kv_heads * m->attn_head_dim;
    const uint32_t attn_gqa = m->attn_heads / m->attn_kv_heads;
    if (gdn_gqa == 0u || attn_gqa == 0u) return HEXREX_ERR_INVALID;
    const float attn_sc = 1.0f / sqrtf((float)m->attn_head_dim);
    const uint64_t attn_k_off = st->off_qkv + (uint64_t)QWEN4_PREFILL_CHUNK * attn_q * sizeof(float);
    const uint64_t attn_v_off = st->off_qkv + (uint64_t)QWEN4_PREFILL_CHUNK * (attn_q + attn_kv) * sizeof(float);

    const bool ring_ok = st->dsp_ring_active && ((H & 31u) == 0u) && ((m->gdn_head_dim & 31u) == 0u) &&
                         ((m->attn_head_dim & 31u) == 0u) && ((m->moe_inter & 31u) == 0u) &&
                         qwen4_moe_dtype_ring_ok(m->expert_dtype);
    const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;

    if (ring_ok && st->needs_full_inval) {
        hexrex_cmd_t sync_cmd;
        memset(&sync_cmd, 0, sizeof(sync_cmd));
        sync_cmd.opcode = HEXREX_OP_NOP;
        sync_cmd.flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
        sync_cmd.a_va = 0u;
        sync_cmd.sync_in_bytes = 0u;
        rc = hexrex_sess_ring_exec_batch(m->dsp, &sync_cmd, NULL, 1u);
        if (rc != HEXREX_OK) return rc;
        st->needs_full_inval = false;
    }

    bool streams_on_dsp = false;
    bool engram_synced = false;

    for (uint32_t l = 0; l < m->num_layers; ++l) {
        const qwen4_layer_w_t *lw = &m->layers[l];
        const bool sub_a_dsp = q4_sublayer_a_ring_ok(lw, ring_ok, have_engram_vec);
        const bool sub_b_dsp = q4_sublayer_b_ring_ok(lw, ring_ok);
        const bool need_norm_host = !sub_b_dsp || (lw->has_shared_expert && lw->shared_gate_w != NULL);

        if (sub_a_dsp) {
            /* Fused Sublayer A + mHC + optional Engram + GDN/GQA + mHC + PostNorm + Router in ONE DSP ring batch! */
            hexrex_cmd_t cmds[20];
            uint32_t nc = 0u;

            uint32_t f_in = streams_on_dsp ? mid : HEXREX_FLAG_SKIP_CACHE_FLUSH;
            cmds[nc] = q4_mhc_cmd(0u, 1u, S, H, st->off_streams, st->off_mhc_op_pre[l], st->off_u, 0u, f_in);
            if (!streams_on_dsp) cmds[nc].sync_in_bytes = S * H * (uint32_t)sizeof(float);
            nc++;

            if (have_engram_vec && lw->has_engram) {
                uint32_t ef = engram_synced ? mid : HEXREX_FLAG_SKIP_CACHE_FLUSH;
                cmds[nc] = q4_linear_cmd(m, 1u, st->off_engram_raw, &lw->engram_k_proj, st->off_engram_k, ef);
                if (!engram_synced) cmds[nc].sync_in_bytes = H * (uint32_t)sizeof(float);
                nc++;
                engram_synced = true;
                cmds[nc++] = q4_linear_cmd(m, 1u, st->off_engram_raw, &lw->engram_v_proj, st->off_engram_v, mid);
                cmds[nc++] =
                    q4_rmsnorm_cmd(m, 1u, H, st->off_engram_k, lw->engram_k_norm, st->off_engram_k, m->norm_eps, mid);
                cmds[nc++] = q4_rmsnorm_cmd(m, 1u, H, st->off_u, lw->engram_h_norm, st->off_norm, m->norm_eps, mid);
                cmds[nc++] =
                    q4_engram_gate_cmd(1u, H, st->off_norm, st->off_engram_k, st->off_engram_v, st->off_u, mid);
            }

            cmds[nc++] = q4_rmsnorm_cmd(m, 1u, H, st->off_u, lw->input_norm, st->off_norm, m->norm_eps, mid);

            if (lw->type == 0u) {
                cmds[nc++] = q4_linear_cmd(m, 1u, st->off_norm, &lw->gdn_in_qkv, st->off_qkv, mid);
                cmds[nc++] = q4_linear_cmd(m, 1u, st->off_norm, &lw->gdn_in_z, st->off_z, mid);
                cmds[nc++] = q4_linear_cmd(m, 1u, st->off_norm, &lw->gdn_in_ba, st->off_ba, mid);

                memset(&cmds[nc], 0, sizeof(cmds[nc]));
                cmds[nc].opcode = HEXREX_OP_GDN_STEP_HVX;
                cmds[nc].flags = mid;
                cmds[nc].m = 1u;
                cmds[nc].a_va = st->off_gdn_desc[l];
                nc++;

                cmds[nc++] = q4_linear_cmd(m, 1u, st->off_gdn_out, &lw->gdn_out_proj, st->off_y, mid);
            } else {
                cmds[nc++] = q4_linear_cmd(m, 1u, st->off_norm, &lw->attn_q_proj, st->off_qkv, mid);
                cmds[nc++] = q4_linear_cmd(m, 1u, st->off_norm, &lw->attn_k_proj, attn_k_off, mid);
                cmds[nc++] = q4_linear_cmd(m, 1u, st->off_norm, &lw->attn_v_proj, attn_v_off, mid);

                memset(&cmds[nc], 0, sizeof(cmds[nc]));
                cmds[nc].opcode = HEXREX_OP_GQA_ATTN_HVX;
                cmds[nc].flags = mid | HEXREX_FLAG_KV_F32;
                cmds[nc].m = 1u;
                cmds[nc].aux0 = pos;
                cmds[nc].aux1 = pos;
                cmds[nc].a_va = st->off_gqa_desc[l];
                nc++;

                cmds[nc++] = q4_linear_cmd(m, 1u, st->off_attn_out, &lw->attn_o_proj, st->off_y, mid);
            }

            cmds[nc++] =
                q4_mhc_cmd(1u, 1u, S, H, st->off_streams, st->off_mhc_op_scat[l], st->off_y, st->off_streams_tmp, mid);
            cmds[nc++] = q4_mhc_cmd(0u, 1u, S, H, st->off_streams, st->off_mhc_moe_pre[l], st->off_u, 0u, mid);
            cmds[nc] = q4_rmsnorm_cmd(m, 1u, H, st->off_u, lw->post_attn_norm, st->off_norm, m->norm_eps,
                                      need_norm_host ? HEXREX_FLAG_SKIP_CACHE_INVAL : mid);
            if (need_norm_host) cmds[nc].sync_out_bytes = H * (uint32_t)sizeof(float);
            nc++;
            cmds[nc] = q4_linear_cmd(m, 1u, st->off_norm, &lw->router_w, st->off_router, HEXREX_FLAG_SKIP_CACHE_INVAL);
            cmds[nc].sync_out_bytes = m->num_experts * (uint32_t)sizeof(float);
            nc++;

            if (!sub_b_dsp) {
                memset(&cmds[nc], 0, sizeof(cmds[nc]));
                cmds[nc].opcode = HEXREX_OP_NOP;
                cmds[nc].flags = HEXREX_FLAG_SKIP_CACHE_INVAL;
                cmds[nc].c_va = st->off_streams;
                cmds[nc].sync_out_bytes = S * H * (uint32_t)sizeof(float);
                nc++;
            }

            rc = hexrex_sess_ring_exec_batch(m->dsp, cmds, NULL, nc);
            if (rc != HEXREX_OK) return rc;
            streams_on_dsp = sub_b_dsp;
        } else {
            /* Standard Host CPU Sublayer A + Router path */
            if (streams_on_dsp) {
                hexrex_cmd_t fcmd;
                memset(&fcmd, 0, sizeof(fcmd));
                fcmd.opcode = HEXREX_OP_NOP;
                fcmd.flags = HEXREX_FLAG_SKIP_CACHE_INVAL;
                fcmd.c_va = st->off_streams;
                fcmd.sync_out_bytes = S * H * (uint32_t)sizeof(float);
                rc = hexrex_sess_ring_exec_batch(m->dsp, &fcmd, NULL, 1u);
                if (rc != HEXREX_OK) return rc;
                streams_on_dsp = false;
            }
            float h_pre[QWEN4_MAX_HC_STREAMS], h_post[QWEN4_MAX_HC_STREAMS];
            float h_res[QWEN4_MAX_HC_STREAMS * QWEN4_MAX_HC_STREAMS];
            mhc_compute_weights(S, lw->mhc_op_pre, lw->mhc_op_post, lw->mhc_op_res, h_pre, h_post, h_res);
            mhc_aggregate(S, H, st->buf_streams, h_pre, st->buf_u);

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
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->gdn_in_qkv, st->buf_qkv, 1u);
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->gdn_in_z, st->buf_z, 1u);
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->gdn_in_ba, st->buf_ba, 1u);

                const uint32_t ck = m->gdn_conv_k;
                const uint32_t cs = ck - 1u;
                float *cstate = st->gdn_conv[l];
                for (uint32_t c = 0; c < gdn_qkv; ++c) {
                    const float *wc = lw->gdn_conv_w + (size_t)c * ck;
                    float raw = st->buf_qkv[c];
                    float acc = raw * wc[cs];
                    for (uint32_t t = 0; t < cs; ++t) acc += cstate[(size_t)t * gdn_qkv + c] * wc[t];
                    for (uint32_t t = 0; t + 1u < cs; ++t) {
                        cstate[(size_t)t * gdn_qkv + c] = cstate[(size_t)(t + 1u) * gdn_qkv + c];
                    }
                    if (cs > 0u) cstate[(size_t)(cs - 1u) * gdn_qkv + c] = raw;
                    st->buf_qkv[c] = hexrex_silu_f32(acc);
                }

                float *q_all = st->buf_qkv;
                float *k_all = st->buf_qkv + key_dim;
                float *v_all = st->buf_qkv + 2u * key_dim;
                for (uint32_t kh = 0; kh < m->gdn_key_heads; ++kh) {
                    float *qh = q_all + (size_t)kh * m->gdn_head_dim;
                    float *k_vec = k_all + (size_t)kh * m->gdn_head_dim;
                    l2_normalize(qh, m->gdn_head_dim);
                    l2_normalize(k_vec, m->gdn_head_dim);
                    for (uint32_t d = 0; d < m->gdn_head_dim; ++d) qh[d] *= gdn_qsc;
                }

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
                    for (uint32_t j = 0; j < D; ++j) o_vec[j] *= hexrex_silu_f32(z_vec[j]);
                }
                hexrex_linear_f32(m->dsp, st->buf_gdn_out, &lw->gdn_out_proj, st->buf_y, 1u);
            } else {
                float *q = st->buf_qkv;
                float *k = (float *)q4_arena_ptr(st->acts_arena, attn_k_off);
                float *v = (float *)q4_arena_ptr(st->acts_arena, attn_v_off);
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

                float stack_scores[4096];
                float *scores =
                    (pos + 1u <= 4096u) ? stack_scores : (float *)malloc((size_t)(pos + 1u) * sizeof(float));
                if (!scores) return HEXREX_ERR_NOMEM;

                for (uint32_t h = 0; h < m->attn_heads; ++h) {
                    const uint32_t kvh = h / attn_gqa;
                    const float *restrict qh = q + h * D;
                    float *restrict oh = st->buf_attn_out + h * D;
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
                hexrex_linear_f32(m->dsp, st->buf_attn_out, &lw->attn_o_proj, st->buf_y, 1u);
                if (scores != stack_scores) free(scores);
            }

            mhc_scatter(S, H, st->buf_streams, st->buf_streams_tmp, h_res, h_post, st->buf_y);
            mhc_compute_weights(S, lw->mhc_moe_pre, lw->mhc_moe_post, lw->mhc_moe_res, h_pre, h_post, h_res);
            mhc_aggregate(S, H, st->buf_streams, h_pre, st->buf_u);
            hexrex_rmsnorm_f32(st->buf_norm, st->buf_u, lw->post_attn_norm, H, m->norm_eps);
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->router_w, st->buf_router, 1u);
        }

        /* Host Top-K softmax routing (tiny: num_experts floats) */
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

        float sh_gate = 1.0f;
        if (lw->has_shared_expert && lw->shared_gate_w != NULL) {
            double sg_dot = 0.0;
            for (uint32_t d = 0; d < H; ++d) sg_dot += (double)st->buf_norm[d] * (double)lw->shared_gate_w[d];
            sh_gate = 1.0f / (1.0f + expf(-(float)sg_dot));
        }

        if (sub_b_dsp) {
            const bool from_ufs = m->ufs_streaming && m->has_expert_cache;
            const bool ufs_zero_copy = from_ufs && st->ufs_slot_bound && (m->expert_cache.num_slots >= K);
            uint32_t pinned_slots[QWEN4_MAX_TOP_K];
            uint64_t exp_offs[QWEN4_MAX_TOP_K];
            uint64_t misses_before = from_ufs ? m->expert_cache.misses : 0u;

            if (ufs_zero_copy) {
                for (uint32_t k = 0u; k < K; ++k) {
                    exp_offs[k] = lw->experts_desc->offset + (uint64_t)top_idx[k] * m->expert_slab_bytes;
                }
                rc = hexrex_ufs_cache_pin_batch(&m->expert_cache, l, top_idx, exp_offs, K, pinned_slots, NULL);
                if (rc != HEXREX_OK) return rc;
            } else if (from_ufs) {
                for (uint32_t k = 0u; k < K; ++k) {
                    uint64_t off = lw->experts_desc->offset + (uint64_t)top_idx[k] * m->expert_slab_bytes;
                    uint8_t *dst_slab = st->buf_expert_slab + (size_t)k * (size_t)st->expert_slab_stride;
                    rc = hexrex_ufs_cache_read_copy(&m->expert_cache, l, top_idx[k], off, dst_slab);
                    if (rc != HEXREX_OK) return rc;
                }
            }

            hexrex_cmd_t mcmds[2u * QWEN4_MAX_TOP_K + 6u];
            uint32_t mc = 0u;

            if (!sub_a_dsp) {
                /* Sublayer A ran on CPU: invalidate buf_norm & buf_streams on DSP */
                memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                mcmds[mc].opcode = HEXREX_OP_NOP;
                mcmds[mc].flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
                mcmds[mc].a_va = st->off_norm;
                mcmds[mc].sync_in_bytes = H * (uint32_t)sizeof(float);
                mc++;
                memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                mcmds[mc].opcode = HEXREX_OP_NOP;
                mcmds[mc].flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
                mcmds[mc].a_va = st->off_streams;
                mcmds[mc].sync_in_bytes = S * H * (uint32_t)sizeof(float);
                mc++;
            }

            if (ufs_zero_copy) {
                if (m->expert_cache.misses > misses_before) {
                    for (uint32_t k = 0u; k < K; ++k) {
                        memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                        mcmds[mc].opcode = HEXREX_OP_NOP;
                        mcmds[mc].flags = HEXREX_FLAG_ARENA_SLOTS(0u, QWEN4_UFS_ARENA_SLOT) | mid;
                        mcmds[mc].b_va = (uint64_t)pinned_slots[k] * (uint64_t)m->expert_cache.slot_stride;
                        mcmds[mc].aux0 = (uint32_t)m->expert_slab_bytes;
                        mc++;
                    }
                }
            } else if (from_ufs) {
                memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                mcmds[mc].opcode = HEXREX_OP_NOP;
                mcmds[mc].flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
                mcmds[mc].a_va = st->off_expert_slabs;
                mcmds[mc].sync_in_bytes = (uint32_t)((uint64_t)K * st->expert_slab_stride);
                mc++;
            }

            const uint32_t exp_dtype_f = qwen4_moe_dtype_flag(m->expert_dtype);
            const uint32_t exp_loc_f = ufs_zero_copy ? HEXREX_FLAG_ARENA_SLOTS(0u, QWEN4_UFS_ARENA_SLOT)
                                                     : (from_ufs ? HEXREX_FLAG_WEIGHTS_IN_ACTS : 0u);
            const uint64_t mmap_base_off = from_ufs ? 0u : q4_w_off(m, lw->experts_mmap);

            for (uint32_t k = 0u; k < K; ++k) {
                uint32_t e = top_idx[k];
                uint64_t base_off = ufs_zero_copy
                                        ? ((uint64_t)pinned_slots[k] * (uint64_t)m->expert_cache.slot_stride)
                                        : (from_ufs ? (st->off_expert_slabs + (uint64_t)k * st->expert_slab_stride)
                                                    : (mmap_base_off + (uint64_t)e * m->expert_slab_bytes));
                memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                mcmds[mc].opcode = HEXREX_OP_MOE_VTCM_FUSED;
                mcmds[mc].flags = mid | exp_dtype_f | exp_loc_f | ((k == 0u) ? HEXREX_FLAG_ZERO_ACCUM : 0u);
                mcmds[mc].m = 1u;
                mcmds[mc].k = H;
                mcmds[mc].n = m->moe_inter;
                mcmds[mc].a_va = st->off_norm;
                mcmds[mc].b_va = base_off;
                mcmds[mc].d_va = base_off + m->expert_w1_bytes;
                mcmds[mc].e_va = base_off + m->expert_w1_bytes + m->expert_w3_bytes;
                mcmds[mc].c_va = st->off_y;
                mcmds[mc].fparam0 = top_val[k] * inv_wsum;
                mc++;
                st->experts_executed++;
            }

            if (lw->has_shared_expert) {
                const uint32_t sh_dtype_f = qwen4_moe_dtype_flag(lw->shared_w1.desc->dtype);
                memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                mcmds[mc].opcode = HEXREX_OP_MOE_VTCM_FUSED;
                mcmds[mc].flags = mid | sh_dtype_f;
                mcmds[mc].m = 1u;
                mcmds[mc].k = H;
                mcmds[mc].n = m->moe_inter;
                mcmds[mc].a_va = st->off_norm;
                mcmds[mc].b_va = q4_w_off(m, lw->shared_w1.data);
                mcmds[mc].d_va = q4_w_off(m, lw->shared_w3.data);
                mcmds[mc].e_va = q4_w_off(m, lw->shared_w2.data);
                mcmds[mc].c_va = st->off_y;
                mcmds[mc].fparam0 = sh_gate;
                mc++;
            }

            /* Fused mHC scatter on DSP: keeps buf_streams resident across layers! */
            mcmds[mc++] =
                q4_mhc_cmd(1u, 1u, S, H, st->off_streams, st->off_mhc_moe_scat[l], st->off_y, st->off_streams_tmp, mid);

            if (l + 1u == m->num_layers && (out_logits || out_topk)) {
                memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                mcmds[mc].opcode = HEXREX_OP_NOP;
                mcmds[mc].flags = HEXREX_FLAG_SKIP_CACHE_INVAL;
                mcmds[mc].c_va = st->off_streams;
                mcmds[mc].sync_out_bytes = S * H * (uint32_t)sizeof(float);
                mc++;
            }

            rc = hexrex_sess_ring_exec_batch(m->dsp, mcmds, NULL, mc);
            if (ufs_zero_copy) hexrex_ufs_cache_unpin_batch(&m->expert_cache, pinned_slots, K);
            if (rc != HEXREX_OK) return rc;
            streams_on_dsp = !(l + 1u == m->num_layers && (out_logits || out_topk));
        } else {
            memset(st->buf_moe_acc, 0, (size_t)H * sizeof(float));
            for (uint32_t k = 0; k < K; ++k) {
                uint32_t e = top_idx[k];
                float w = top_val[k] * inv_wsum;
                const uint8_t *slab_ptr = NULL;
                uint32_t pslot = 0u;
                bool pinned = false;
                if (m->ufs_streaming && m->has_expert_cache) {
                    uint64_t off = lw->experts_desc->offset + (uint64_t)e * m->expert_slab_bytes;
                    rc = hexrex_ufs_cache_pin_slot(&m->expert_cache, l, e, off, &pslot, &slab_ptr);
                    if (rc != HEXREX_OK) return rc;
                    pinned = true;
                } else {
                    slab_ptr = lw->experts_mmap + (size_t)e * m->expert_slab_bytes;
                }
                run_expert_slab(m, slab_ptr, st->buf_norm, st->buf_moe_h1, st->buf_moe_h3, st->buf_moe_out);
                if (pinned) hexrex_ufs_cache_unpin_slot(&m->expert_cache, pslot);
                for (uint32_t d = 0; d < H; ++d) st->buf_moe_acc[d] += w * st->buf_moe_out[d];
                st->experts_executed++;
            }

            if (lw->has_shared_expert) {
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->shared_w1, st->buf_moe_h1, 1u);
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->shared_w3, st->buf_moe_h3, 1u);
                for (uint32_t i = 0; i < m->moe_inter; ++i) {
                    st->buf_moe_h1[i] = hexrex_silu_f32(st->buf_moe_h1[i]) * st->buf_moe_h3[i];
                }
                hexrex_linear_f32(m->dsp, st->buf_moe_h1, &lw->shared_w2, st->buf_moe_out, 1u);
                for (uint32_t d = 0; d < H; ++d) {
                    st->buf_y[d] = st->buf_moe_acc[d] + sh_gate * st->buf_moe_out[d];
                }
            } else {
                memcpy(st->buf_y, st->buf_moe_acc, (size_t)H * sizeof(float));
            }

            float h_pre[QWEN4_MAX_HC_STREAMS], h_post[QWEN4_MAX_HC_STREAMS];
            float h_res[QWEN4_MAX_HC_STREAMS * QWEN4_MAX_HC_STREAMS];
            mhc_compute_weights(S, lw->mhc_moe_pre, lw->mhc_moe_post, lw->mhc_moe_res, h_pre, h_post, h_res);
            mhc_scatter(S, H, st->buf_streams, st->buf_streams_tmp, h_res, h_post, st->buf_y);
            streams_on_dsp = false;
        }
    }

    st->prev_tok[0] = st->prev_tok[1];
    st->prev_tok[1] = tok;
    st->cur_pos++;

    /* 3. Collapse S streams via mean -> final RMSNorm -> NPU-resident LM head */
    if (out_logits || out_topk) {
        return qwen4_lm_head_exec(m, st, st->buf_streams, ring_ok, out_logits, out_topk, k_top);
    }
    return HEXREX_OK;
}

/* ============================================================================
 * Batched Prefill Chunk Engine (2 <= C <= 32):
 *   - Fused DSP Sublayer A: mHC + Engram + RMSNorm + Batched HMX M=C linear projections
 *     + Internal WY-HMX Chunk-32 Gated DeltaNet (6.40x faster, 0 host round-trips!)
 *     + mHC scatter/agg + PostNorm + Router in ONE DSP ring batch!
 *   - Parallel QD=N Zero-Copy UFS Arena Slot 2 pinning + HEXREX_OP_MOE_BATCH_HMX
 *     (reads each shared expert's weights ONCE across all cnt routed tokens on HMX 32x32!)
 *   - Batched M=C Optional Shared Expert + Fused DSP mHC scatter
 * ============================================================================ */
static int qwen4_prefill_chunk(qwen4_model_t *m, qwen4_state_t *st, const int32_t *tokens, uint32_t C,
                               float *out_logits, hexrex_topk_row_t *out_topk, uint32_t k_top) {
    if (!m || !st || !tokens || C < 2u || C > QWEN4_PREFILL_CHUNK) return HEXREX_ERR_INVALID;
    if (st->cur_pos + C > st->max_seq) return HEXREX_ERR_INVALID;
    if (m->gdn_key_heads == 0u || m->attn_kv_heads == 0u || m->experts_per_tok == 0u ||
        m->experts_per_tok > QWEN4_MAX_TOP_K) {
        return HEXREX_ERR_INVALID;
    }

    const uint32_t H = m->hidden_size;
    const uint32_t S = m->hc_count;
    const uint32_t K = m->experts_per_tok;
    const uint32_t pos0 = st->cur_pos;

    /* 1. Batched embedding lookup & mHC stream broadcast for all C tokens */
    int rc = HEXREX_OK;
    for (uint32_t r = 0u; r < C; ++r) {
        float *erow = st->buf_u + (size_t)r * H;
        rc = hexrex_embed_lookup(&m->embed_tokens, (uint32_t)tokens[r], erow);
        if (rc != HEXREX_OK) return rc;
        float *sbase = st->buf_streams + (size_t)r * S * H;
        for (uint32_t s = 0u; s < S; ++s) {
            memcpy(sbase + (size_t)s * H, erow, (size_t)H * sizeof(float));
        }
    }

    /* Optional batched direct UFS Engram 3-gram lookups across chunk */
    bool have_engram_vec = false;
    int32_t p0 = st->prev_tok[0];
    int32_t p1 = st->prev_tok[1];
    if (m->has_engram_ufs) {
        for (uint32_t r = 0u; r < C; ++r) {
            rc = hexrex_engram_lookup(&m->engram_ufs, p0, p1, tokens[r], st->buf_engram_raw + (size_t)r * H);
            if (rc != HEXREX_OK) return rc;
            st->engram_lookups++;
            p0 = p1;
            p1 = tokens[r];
        }
        have_engram_vec = true;
    } else {
        for (uint32_t r = 0u; r < C; ++r) {
            p0 = p1;
            p1 = tokens[r];
        }
    }

    const uint32_t key_dim = m->gdn_key_heads * m->gdn_head_dim;
    const uint32_t val_dim = m->gdn_val_heads * m->gdn_head_dim;
    const uint32_t gdn_qkv = 2u * key_dim + val_dim;
    const uint32_t gdn_gqa = m->gdn_val_heads / m->gdn_key_heads;
    const float gdn_qsc = 1.0f / sqrtf((float)m->gdn_head_dim);
    const uint32_t attn_q = m->attn_heads * m->attn_head_dim;
    const uint32_t attn_kv = m->attn_kv_heads * m->attn_head_dim;
    const uint32_t attn_gqa = m->attn_heads / m->attn_kv_heads;
    if (gdn_gqa == 0u || attn_gqa == 0u) return HEXREX_ERR_INVALID;
    const float attn_sc = 1.0f / sqrtf((float)m->attn_head_dim);
    const uint64_t attn_k_off = st->off_qkv + (uint64_t)QWEN4_PREFILL_CHUNK * attn_q * sizeof(float);
    const uint64_t attn_v_off = st->off_qkv + (uint64_t)QWEN4_PREFILL_CHUNK * (attn_q + attn_kv) * sizeof(float);

    const bool ring_ok = st->dsp_ring_active && ((H & 31u) == 0u) && ((m->gdn_head_dim & 31u) == 0u) &&
                         ((m->attn_head_dim & 31u) == 0u) && ((m->moe_inter & 31u) == 0u) &&
                         qwen4_moe_dtype_ring_ok(m->expert_dtype);
    const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;

    if (ring_ok && st->needs_full_inval) {
        hexrex_cmd_t sync_cmd;
        memset(&sync_cmd, 0, sizeof(sync_cmd));
        sync_cmd.opcode = HEXREX_OP_NOP;
        sync_cmd.flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
        sync_cmd.a_va = 0u;
        sync_cmd.sync_in_bytes = 0u;
        rc = hexrex_sess_ring_exec_batch(m->dsp, &sync_cmd, NULL, 1u);
        if (rc != HEXREX_OK) return rc;
        st->needs_full_inval = false;
    }

    bool streams_on_dsp = false;
    bool engram_synced = false;

    for (uint32_t l = 0u; l < m->num_layers; ++l) {
        const qwen4_layer_w_t *lw = &m->layers[l];
        const bool sub_a_dsp = q4_sublayer_a_ring_ok(lw, ring_ok, have_engram_vec);
        const bool sub_b_dsp = q4_sublayer_b_ring_ok(lw, ring_ok);
        const bool need_norm_host = !sub_b_dsp || (lw->has_shared_expert && lw->shared_gate_w != NULL);

        if (sub_a_dsp) {
            /* Fused Sublayer A + mHC + Engram + GDN(WY-HMX chunk-32)/GQA + mHC + Router in ONE batch! */
            hexrex_cmd_t cmds[20];
            uint32_t nc = 0u;

            uint32_t f_in = streams_on_dsp ? mid : HEXREX_FLAG_SKIP_CACHE_FLUSH;
            cmds[nc] = q4_mhc_cmd(0u, C, S, H, st->off_streams, st->off_mhc_op_pre[l], st->off_u, 0u, f_in);
            if (!streams_on_dsp) cmds[nc].sync_in_bytes = C * S * H * (uint32_t)sizeof(float);
            nc++;

            if (have_engram_vec && lw->has_engram) {
                uint32_t ef = engram_synced ? mid : HEXREX_FLAG_SKIP_CACHE_FLUSH;
                cmds[nc] = q4_linear_cmd(m, C, st->off_engram_raw, &lw->engram_k_proj, st->off_engram_k, ef);
                if (!engram_synced) cmds[nc].sync_in_bytes = C * H * (uint32_t)sizeof(float);
                nc++;
                engram_synced = true;
                cmds[nc++] = q4_linear_cmd(m, C, st->off_engram_raw, &lw->engram_v_proj, st->off_engram_v, mid);
                cmds[nc++] =
                    q4_rmsnorm_cmd(m, C, H, st->off_engram_k, lw->engram_k_norm, st->off_engram_k, m->norm_eps, mid);
                cmds[nc++] = q4_rmsnorm_cmd(m, C, H, st->off_u, lw->engram_h_norm, st->off_norm, m->norm_eps, mid);
                cmds[nc++] = q4_engram_gate_cmd(C, H, st->off_norm, st->off_engram_k, st->off_engram_v, st->off_u, mid);
            }

            cmds[nc++] = q4_rmsnorm_cmd(m, C, H, st->off_u, lw->input_norm, st->off_norm, m->norm_eps, mid);

            if (lw->type == 0u) {
                cmds[nc++] = q4_linear_cmd(m, C, st->off_norm, &lw->gdn_in_qkv, st->off_qkv, mid);
                cmds[nc++] = q4_linear_cmd(m, C, st->off_norm, &lw->gdn_in_z, st->off_z, mid);
                cmds[nc++] = q4_linear_cmd(m, C, st->off_norm, &lw->gdn_in_ba, st->off_ba, mid);

                memset(&cmds[nc], 0, sizeof(cmds[nc]));
                cmds[nc].opcode = HEXREX_OP_GDN_STEP_HVX;
                cmds[nc].flags = mid;
                cmds[nc].m = C;
                cmds[nc].a_va = st->off_gdn_desc[l];
                nc++;
                if (C == QWEN4_PREFILL_CHUNK && m->gdn_head_dim == 128u) {
                    st->gdn_hmx_chunks += m->gdn_val_heads;
                }

                cmds[nc++] = q4_linear_cmd(m, C, st->off_gdn_out, &lw->gdn_out_proj, st->off_y, mid);
            } else {
                cmds[nc++] = q4_linear_cmd(m, C, st->off_norm, &lw->attn_q_proj, st->off_qkv, mid);
                cmds[nc++] = q4_linear_cmd(m, C, st->off_norm, &lw->attn_k_proj, attn_k_off, mid);
                cmds[nc++] = q4_linear_cmd(m, C, st->off_norm, &lw->attn_v_proj, attn_v_off, mid);

                memset(&cmds[nc], 0, sizeof(cmds[nc]));
                cmds[nc].opcode = HEXREX_OP_GQA_ATTN_HVX;
                cmds[nc].flags = mid | HEXREX_FLAG_KV_F32;
                cmds[nc].m = C;
                cmds[nc].aux0 = pos0 + C - 1u;
                cmds[nc].aux1 = pos0;
                cmds[nc].a_va = st->off_gqa_desc[l];
                nc++;

                cmds[nc++] = q4_linear_cmd(m, C, st->off_attn_out, &lw->attn_o_proj, st->off_y, mid);
            }

            cmds[nc++] =
                q4_mhc_cmd(1u, C, S, H, st->off_streams, st->off_mhc_op_scat[l], st->off_y, st->off_streams_tmp, mid);
            cmds[nc++] = q4_mhc_cmd(0u, C, S, H, st->off_streams, st->off_mhc_moe_pre[l], st->off_u, 0u, mid);
            cmds[nc] = q4_rmsnorm_cmd(m, C, H, st->off_u, lw->post_attn_norm, st->off_norm, m->norm_eps,
                                      need_norm_host ? HEXREX_FLAG_SKIP_CACHE_INVAL : mid);
            if (need_norm_host) cmds[nc].sync_out_bytes = C * H * (uint32_t)sizeof(float);
            nc++;
            cmds[nc] = q4_linear_cmd(m, C, st->off_norm, &lw->router_w, st->off_router, HEXREX_FLAG_SKIP_CACHE_INVAL);
            cmds[nc].sync_out_bytes = C * m->num_experts * (uint32_t)sizeof(float);
            nc++;

            if (!sub_b_dsp) {
                memset(&cmds[nc], 0, sizeof(cmds[nc]));
                cmds[nc].opcode = HEXREX_OP_NOP;
                cmds[nc].flags = HEXREX_FLAG_SKIP_CACHE_INVAL;
                cmds[nc].c_va = st->off_streams;
                cmds[nc].sync_out_bytes = C * S * H * (uint32_t)sizeof(float);
                nc++;
            }

            rc = hexrex_sess_ring_exec_batch(m->dsp, cmds, NULL, nc);
            if (rc != HEXREX_OK) return rc;
            streams_on_dsp = sub_b_dsp;
        } else {
            /* Host CPU Batched M=C Sublayer A + Router path */
            if (streams_on_dsp) {
                hexrex_cmd_t fcmd;
                memset(&fcmd, 0, sizeof(fcmd));
                fcmd.opcode = HEXREX_OP_NOP;
                fcmd.flags = HEXREX_FLAG_SKIP_CACHE_INVAL;
                fcmd.c_va = st->off_streams;
                fcmd.sync_out_bytes = C * S * H * (uint32_t)sizeof(float);
                rc = hexrex_sess_ring_exec_batch(m->dsp, &fcmd, NULL, 1u);
                if (rc != HEXREX_OK) return rc;
                streams_on_dsp = false;
            }
            float h_pre[QWEN4_MAX_HC_STREAMS], h_post[QWEN4_MAX_HC_STREAMS];
            float h_res[QWEN4_MAX_HC_STREAMS * QWEN4_MAX_HC_STREAMS];
            mhc_compute_weights(S, lw->mhc_op_pre, lw->mhc_op_post, lw->mhc_op_res, h_pre, h_post, h_res);
            for (uint32_t r = 0u; r < C; ++r) {
                mhc_aggregate(S, H, st->buf_streams + (size_t)r * S * H, h_pre, st->buf_u + (size_t)r * H);
            }

            if (have_engram_vec && lw->has_engram) {
                hexrex_linear_f32(m->dsp, st->buf_engram_raw, &lw->engram_k_proj, st->buf_engram_k, C);
                hexrex_linear_f32(m->dsp, st->buf_engram_raw, &lw->engram_v_proj, st->buf_engram_v, C);
                for (uint32_t r = 0u; r < C; ++r) {
                    hexrex_rmsnorm_f32(st->buf_engram_k + (size_t)r * H, st->buf_engram_k + (size_t)r * H,
                                       lw->engram_k_norm, H, m->norm_eps);
                    hexrex_rmsnorm_f32(st->buf_norm + (size_t)r * H, st->buf_u + (size_t)r * H, lw->engram_h_norm, H,
                                       m->norm_eps);
                }
                const double inv_sqH = 1.0 / sqrt((double)H);
                for (uint32_t r = 0u; r < C; ++r) {
                    const float *nr = st->buf_norm + (size_t)r * H;
                    const float *kr = st->buf_engram_k + (size_t)r * H;
                    const float *vr = st->buf_engram_v + (size_t)r * H;
                    float *ur = st->buf_u + (size_t)r * H;
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < H; ++d) dot += (double)nr[d] * (double)kr[d];
                    float alpha = 1.0f / (1.0f + expf(-(float)(dot * inv_sqH)));
                    for (uint32_t d = 0u; d < H; ++d) ur[d] += alpha * vr[d];
                }
            }

            for (uint32_t r = 0u; r < C; ++r) {
                hexrex_rmsnorm_f32(st->buf_norm + (size_t)r * H, st->buf_u + (size_t)r * H, lw->input_norm, H,
                                   m->norm_eps);
            }
            if (lw->type == 0u) {
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->gdn_in_qkv, st->buf_qkv, C);
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->gdn_in_z, st->buf_z, C);
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->gdn_in_ba, st->buf_ba, C);

                const uint32_t ck = m->gdn_conv_k;
                const uint32_t cs = ck - 1u;
                const uint32_t D = m->gdn_head_dim;
                float *cstate = st->gdn_conv[l];
                for (uint32_t r = 0u; r < C; ++r) {
                    float *qkv = st->buf_qkv + (size_t)r * gdn_qkv;
                    const float *z_row = st->buf_z + (size_t)r * val_dim;
                    const float *ba = st->buf_ba + (size_t)r * (2u * m->gdn_val_heads);
                    float *out_row = st->buf_gdn_out + (size_t)r * val_dim;

                    for (uint32_t c = 0u; c < gdn_qkv; ++c) {
                        const float *wc = lw->gdn_conv_w + (size_t)c * ck;
                        float raw = qkv[c];
                        float acc = raw * wc[cs];
                        for (uint32_t t = 0u; t < cs; ++t) acc += cstate[(size_t)t * gdn_qkv + c] * wc[t];
                        for (uint32_t t = 0u; t + 1u < cs; ++t) {
                            cstate[(size_t)t * gdn_qkv + c] = cstate[(size_t)(t + 1u) * gdn_qkv + c];
                        }
                        if (cs > 0u) cstate[(size_t)(cs - 1u) * gdn_qkv + c] = raw;
                        qkv[c] = hexrex_silu_f32(acc);
                    }

                    float *q_all = qkv;
                    float *k_all = qkv + key_dim;
                    float *v_all = qkv + 2u * key_dim;
                    for (uint32_t kh = 0u; kh < m->gdn_key_heads; ++kh) {
                        float *qh = q_all + (size_t)kh * D;
                        float *k_vec = k_all + (size_t)kh * D;
                        l2_normalize(qh, D);
                        l2_normalize(k_vec, D);
                        for (uint32_t d = 0u; d < D; ++d) qh[d] *= gdn_qsc;
                    }

                    for (uint32_t vh = 0u; vh < m->gdn_val_heads; ++vh) {
                        const uint32_t kh = vh / gdn_gqa;
                        const float *restrict qh = q_all + (size_t)kh * D;
                        const float *restrict k_vec = k_all + (size_t)kh * D;
                        const float *restrict v_vec = v_all + (size_t)vh * D;
                        const float *restrict z_vec = z_row + (size_t)vh * D;
                        float *restrict o_vec = out_row + (size_t)vh * D;

                        float beta = 1.0f / (1.0f + expf(-ba[vh]));
                        float a_in = ba[m->gdn_val_heads + vh] + lw->gdn_dt_bias[vh];
                        float softplus = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
                        float decay = expf(-expf(lw->gdn_a_log[vh]) * softplus);

                        float *restrict Sh = st->gdn_S[l] + (size_t)vh * D * D;
                        float pred[256] __attribute__((aligned(64)));
                        for (uint32_t j = 0u; j < D; ++j) pred[j] = 0.0f;
                        for (uint32_t i = 0u; i < D; ++i) {
                            float *restrict row = Sh + (size_t)i * D;
                            const float ki = k_vec[i];
                            for (uint32_t j = 0u; j < D; ++j) {
                                float sv = row[j] * decay;
                                row[j] = sv;
                                pred[j] += sv * ki;
                            }
                        }
                        float delta[256] __attribute__((aligned(64)));
                        for (uint32_t j = 0u; j < D; ++j) {
                            delta[j] = beta * (v_vec[j] - pred[j]);
                            o_vec[j] = 0.0f;
                        }
                        for (uint32_t i = 0u; i < D; ++i) {
                            float *restrict row = Sh + (size_t)i * D;
                            const float ki = k_vec[i];
                            const float qi = qh[i];
                            for (uint32_t j = 0u; j < D; ++j) {
                                float sv = row[j] + ki * delta[j];
                                row[j] = sv;
                                o_vec[j] += sv * qi;
                            }
                        }
                        hexrex_rmsnorm_f32(o_vec, o_vec, lw->gdn_out_norm, D, m->norm_eps);
                        for (uint32_t j = 0u; j < D; ++j) o_vec[j] *= hexrex_silu_f32(z_vec[j]);
                    }
                }
                hexrex_linear_f32(m->dsp, st->buf_gdn_out, &lw->gdn_out_proj, st->buf_y, C);
            } else {
                float *q_all = st->buf_qkv;
                float *k_all = (float *)q4_arena_ptr(st->acts_arena, attn_k_off);
                float *v_all = (float *)q4_arena_ptr(st->acts_arena, attn_v_off);
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->attn_q_proj, q_all, C);
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->attn_k_proj, k_all, C);
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->attn_v_proj, v_all, C);

                const uint32_t D = m->attn_head_dim;
                float stack_scores[4096];
                const uint32_t max_k = pos0 + C;
                float *scores = (max_k <= 4096u) ? stack_scores : (float *)malloc((size_t)max_k * sizeof(float));
                if (!scores) return HEXREX_ERR_NOMEM;

                for (uint32_t r = 0u; r < C; ++r) {
                    const uint32_t pos = pos0 + r;
                    float *q = q_all + (size_t)r * attn_q;
                    float *k = k_all + (size_t)r * attn_kv;
                    float *v = v_all + (size_t)r * attn_kv;
                    for (uint32_t h = 0u; h < m->attn_heads; ++h) {
                        hexrex_rmsnorm_f32(q + h * D, q + h * D, lw->attn_q_norm, D, m->norm_eps);
                        apply_rope_partial_neox(q + h * D, m->inv_freq, pos, D / 2u);
                    }
                    float *k_dst = st->k_cache[l] + (size_t)pos * attn_kv;
                    float *v_dst = st->v_cache[l] + (size_t)pos * attn_kv;
                    for (uint32_t kvh = 0u; kvh < m->attn_kv_heads; ++kvh) {
                        hexrex_rmsnorm_f32(k + kvh * D, k + kvh * D, lw->attn_k_norm, D, m->norm_eps);
                        apply_rope_partial_neox(k + kvh * D, m->inv_freq, pos, D / 2u);
                        memcpy(k_dst + kvh * D, k + kvh * D, (size_t)D * sizeof(float));
                        memcpy(v_dst + kvh * D, v + kvh * D, (size_t)D * sizeof(float));
                    }
                    for (uint32_t h = 0u; h < m->attn_heads; ++h) {
                        const uint32_t kvh = h / attn_gqa;
                        const float *restrict qh = q + h * D;
                        float *restrict oh = st->buf_attn_out + (size_t)r * attn_q + h * D;
                        float max_s = -1e30f;
                        for (uint32_t p = 0u; p <= pos; ++p) {
                            const float *restrict kp = st->k_cache[l] + (size_t)p * attn_kv + kvh * D;
                            float dot = 0.0f;
                            for (uint32_t d = 0u; d < D; ++d) dot += qh[d] * kp[d];
                            float s = dot * attn_sc;
                            scores[p] = s;
                            if (s > max_s) max_s = s;
                        }
                        double se = 0.0;
                        for (uint32_t p = 0u; p <= pos; ++p) {
                            scores[p] = expf(scores[p] - max_s);
                            se += scores[p];
                        }
                        float inv_se = 1.0f / (float)se;
                        memset(oh, 0, (size_t)D * sizeof(float));
                        for (uint32_t p = 0u; p <= pos; ++p) {
                            float w = scores[p] * inv_se;
                            const float *restrict vp = st->v_cache[l] + (size_t)p * attn_kv + kvh * D;
                            for (uint32_t d = 0u; d < D; ++d) oh[d] += w * vp[d];
                        }
                    }
                }
                hexrex_linear_f32(m->dsp, st->buf_attn_out, &lw->attn_o_proj, st->buf_y, C);
                if (scores != stack_scores) free(scores);
            }

            for (uint32_t r = 0u; r < C; ++r) {
                mhc_scatter(S, H, st->buf_streams + (size_t)r * S * H, st->buf_streams_tmp, h_res, h_post,
                            st->buf_y + (size_t)r * H);
            }
            mhc_compute_weights(S, lw->mhc_moe_pre, lw->mhc_moe_post, lw->mhc_moe_res, h_pre, h_post, h_res);
            for (uint32_t r = 0u; r < C; ++r) {
                mhc_aggregate(S, H, st->buf_streams + (size_t)r * S * H, h_pre, st->buf_u + (size_t)r * H);
                hexrex_rmsnorm_f32(st->buf_norm + (size_t)r * H, st->buf_u + (size_t)r * H, lw->post_attn_norm, H,
                                   m->norm_eps);
            }
            hexrex_linear_f32(m->dsp, st->buf_norm, &lw->router_w, st->buf_router, C);
        }

        /* Build compact CSR-grouped unique expert dispatch lists across all C*K assignments (<= 256) */
        uint32_t uniq_exp[QWEN4_PREFILL_CHUNK * QWEN4_MAX_TOP_K];
        uint16_t grp_head[QWEN4_PREFILL_CHUNK * QWEN4_MAX_TOP_K];
        uint16_t assign_next[QWEN4_PREFILL_CHUNK * QWEN4_MAX_TOP_K];
        uint8_t assign_tok[QWEN4_PREFILL_CHUNK * QWEN4_MAX_TOP_K];
        float assign_w[QWEN4_PREFILL_CHUNK * QWEN4_MAX_TOP_K];
        float sh_gate[QWEN4_PREFILL_CHUNK];
        uint32_t n_uniq = 0u;
        uint32_t n_assign = 0u;

        for (uint32_t r = 0u; r < C; ++r) {
            float *rlog = st->buf_router + (size_t)r * m->num_experts;
            float rmax = rlog[0];
            for (uint32_t e = 1u; e < m->num_experts; ++e)
                if (rlog[e] > rmax) rmax = rlog[e];
            double rsum = 0.0;
            for (uint32_t e = 0u; e < m->num_experts; ++e) {
                rlog[e] = expf(rlog[e] - rmax);
                rsum += (double)rlog[e];
            }
            float inv_rsum = 1.0f / (float)rsum;
            for (uint32_t e = 0u; e < m->num_experts; ++e) rlog[e] *= inv_rsum;

            uint32_t top_idx[QWEN4_MAX_TOP_K];
            float top_val[QWEN4_MAX_TOP_K];
            for (uint32_t k = 0u; k < K; ++k) {
                top_idx[k] = 0u;
                top_val[k] = -1.0f;
            }
            for (uint32_t e = 0u; e < m->num_experts; ++e) {
                float p = rlog[e];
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
            for (uint32_t k = 0u; k < K; ++k) wsum += top_val[k];
            float inv_wsum = 1.0f / (wsum + 1e-12f);

            for (uint32_t k = 0u; k < K; ++k) {
                uint32_t e = top_idx[k];
                uint32_t g = n_uniq;
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    if (uniq_exp[u] == e) {
                        g = u;
                        break;
                    }
                }
                if (g == n_uniq) {
                    uniq_exp[n_uniq] = e;
                    grp_head[n_uniq] = 0xFFFFu;
                    n_uniq++;
                }
                uint16_t aidx = (uint16_t)n_assign++;
                assign_tok[aidx] = (uint8_t)r;
                assign_w[aidx] = top_val[k] * inv_wsum;
                assign_next[aidx] = grp_head[g];
                grp_head[g] = aidx;
            }

            if (lw->has_shared_expert && lw->shared_gate_w != NULL) {
                const float *nr = st->buf_norm + (size_t)r * H;
                double sg_dot = 0.0;
                for (uint32_t d = 0u; d < H; ++d) sg_dot += (double)nr[d] * (double)lw->shared_gate_w[d];
                sh_gate[r] = 1.0f / (1.0f + expf(-(float)sg_dot));
            } else {
                sh_gate[r] = 1.0f;
            }
        }

        if (sub_b_dsp) {
            const bool from_ufs = m->ufs_streaming && m->has_expert_cache;
            const bool ufs_zero_copy = from_ufs && st->ufs_slot_bound && (m->expert_cache.num_slots > 0u);
            uint32_t batch_cap = 64u;
            if (ufs_zero_copy && m->expert_cache.num_slots < batch_cap) batch_cap = m->expert_cache.num_slots;
            if (from_ufs && !ufs_zero_copy) batch_cap = QWEN4_MAX_TOP_K;

            const uint32_t exp_dtype_f = qwen4_moe_dtype_flag(m->expert_dtype);
            const uint32_t exp_loc_f = ufs_zero_copy ? HEXREX_FLAG_ARENA_SLOTS(0u, QWEN4_UFS_ARENA_SLOT)
                                                     : (from_ufs ? HEXREX_FLAG_WEIGHTS_IN_ACTS : 0u);
            const uint64_t mmap_base_off = from_ufs ? 0u : q4_w_off(m, lw->experts_mmap);
            bool tok_written[QWEN4_PREFILL_CHUNK];
            memset(tok_written, 0, sizeof(tok_written));

            hexrex_cmd_t mcmds[136];
            uint32_t pinned_slots[64];
            uint64_t batch_offs[64];
            bool synced_cpu_inputs = sub_a_dsp;

            for (uint32_t u0 = 0u; u0 < n_uniq; u0 += batch_cap) {
                uint32_t b = n_uniq - u0;
                if (b > batch_cap) b = batch_cap;

                uint64_t misses_before = from_ufs ? m->expert_cache.misses : 0u;
                if (ufs_zero_copy) {
                    for (uint32_t bi = 0u; bi < b; ++bi) {
                        batch_offs[bi] = lw->experts_desc->offset + (uint64_t)uniq_exp[u0 + bi] * m->expert_slab_bytes;
                    }
                    rc = hexrex_ufs_cache_pin_batch(&m->expert_cache, l, uniq_exp + u0, batch_offs, b, pinned_slots,
                                                    NULL);
                    if (rc != HEXREX_OK) return rc;
                } else if (from_ufs) {
                    for (uint32_t bi = 0u; bi < b; ++bi) {
                        uint32_t e = uniq_exp[u0 + bi];
                        uint64_t off = lw->experts_desc->offset + (uint64_t)e * m->expert_slab_bytes;
                        uint8_t *dst_slab = st->buf_expert_slab + (size_t)bi * (size_t)st->expert_slab_stride;
                        rc = hexrex_ufs_cache_read_copy(&m->expert_cache, l, e, off, dst_slab);
                        if (rc != HEXREX_OK) return rc;
                    }
                }
                st->moe_grouped_fetches += b;

                uint32_t mc = 0u;
                if (!synced_cpu_inputs) {
                    memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                    mcmds[mc].opcode = HEXREX_OP_NOP;
                    mcmds[mc].flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
                    mcmds[mc].a_va = st->off_norm;
                    mcmds[mc].sync_in_bytes = C * H * (uint32_t)sizeof(float);
                    mc++;
                    memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                    mcmds[mc].opcode = HEXREX_OP_NOP;
                    mcmds[mc].flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
                    mcmds[mc].a_va = st->off_streams;
                    mcmds[mc].sync_in_bytes = C * S * H * (uint32_t)sizeof(float);
                    mc++;
                    synced_cpu_inputs = true;
                }

                if (ufs_zero_copy) {
                    if (m->expert_cache.misses > misses_before) {
                        for (uint32_t bi = 0u; bi < b; ++bi) {
                            memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                            mcmds[mc].opcode = HEXREX_OP_NOP;
                            mcmds[mc].flags = HEXREX_FLAG_ARENA_SLOTS(0u, QWEN4_UFS_ARENA_SLOT) | mid;
                            mcmds[mc].b_va = (uint64_t)pinned_slots[bi] * (uint64_t)m->expert_cache.slot_stride;
                            mcmds[mc].aux0 = (uint32_t)m->expert_slab_bytes;
                            mc++;
                        }
                    }
                } else if (from_ufs) {
                    memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                    mcmds[mc].opcode = HEXREX_OP_NOP;
                    mcmds[mc].flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
                    mcmds[mc].a_va = st->off_expert_slabs;
                    mcmds[mc].sync_in_bytes = (uint32_t)((uint64_t)b * st->expert_slab_stride);
                    mc++;
                }

                uint32_t n_descs = 0u;
                uint32_t desc_inval_idx = mc;
                /* Reserve optional NOP slot to invalidate batched descriptors written by host */
                mc++;

                for (uint32_t bi = 0u; bi < b; ++bi) {
                    uint32_t e = uniq_exp[u0 + bi];
                    uint64_t base_off = ufs_zero_copy
                                            ? ((uint64_t)pinned_slots[bi] * (uint64_t)m->expert_cache.slot_stride)
                                            : (from_ufs ? (st->off_expert_slabs + (uint64_t)bi * st->expert_slab_stride)
                                                        : (mmap_base_off + (uint64_t)e * m->expert_slab_bytes));

                    uint32_t cnt = 0u;
                    uint32_t toks[QWEN4_PREFILL_CHUNK];
                    float wts[QWEN4_PREFILL_CHUNK];
                    for (uint16_t aidx = grp_head[u0 + bi]; aidx != 0xFFFFu; aidx = assign_next[aidx]) {
                        toks[cnt] = assign_tok[aidx];
                        wts[cnt] = assign_w[aidx];
                        cnt++;
                    }
                    st->experts_executed += cnt;

                    if (cnt >= 2u) {
                        hexrex_moe_batch_desc_t *desc = &st->buf_moe_batch_descs[n_descs];
                        memset(desc, 0, sizeof(*desc));
                        desc->x_all_off = st->off_norm;
                        desc->y_all_off = st->off_y;
                        desc->w_gate_off = base_off;
                        desc->w_up_off = base_off + m->expert_w1_bytes;
                        desc->w_down_off = base_off + m->expert_w1_bytes + m->expert_w3_bytes;
                        desc->count = cnt;
                        desc->h_dim = H;
                        desc->i_dim = m->moe_inter;
                        uint32_t zmask = 0u;
                        for (uint32_t ri = 0u; ri < cnt; ++ri) {
                            uint32_t r = toks[ri];
                            desc->tok_idx[ri] = r;
                            desc->weights[ri] = wts[ri];
                            if (!tok_written[r]) {
                                zmask |= (1u << ri);
                                tok_written[r] = true;
                            }
                        }
                        desc->zero_mask = zmask;

                        memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                        mcmds[mc].opcode = HEXREX_OP_MOE_BATCH_HMX;
                        mcmds[mc].flags = mid | exp_dtype_f | exp_loc_f;
                        mcmds[mc].m = cnt;
                        mcmds[mc].k = H;
                        mcmds[mc].n = m->moe_inter;
                        mcmds[mc].a_va = st->off_moe_batch_descs + (uint64_t)n_descs * sizeof(hexrex_moe_batch_desc_t);
                        mc++;
                        n_descs++;
                        st->moe_hmx_batches++;
                    } else if (cnt == 1u) {
                        uint32_t r = toks[0];
                        uint32_t zf = tok_written[r] ? 0u : HEXREX_FLAG_ZERO_ACCUM;
                        tok_written[r] = true;

                        memset(&mcmds[mc], 0, sizeof(mcmds[mc]));
                        mcmds[mc].opcode = HEXREX_OP_MOE_VTCM_FUSED;
                        mcmds[mc].flags = mid | exp_dtype_f | exp_loc_f | zf;
                        mcmds[mc].m = 1u;
                        mcmds[mc].k = H;
                        mcmds[mc].n = m->moe_inter;
                        mcmds[mc].a_va = st->off_norm + (uint64_t)r * H * sizeof(float);
                        mcmds[mc].b_va = base_off;
                        mcmds[mc].d_va = base_off + m->expert_w1_bytes;
                        mcmds[mc].e_va = base_off + m->expert_w1_bytes + m->expert_w3_bytes;
                        mcmds[mc].c_va = st->off_y + (uint64_t)r * H * sizeof(float);
                        mcmds[mc].fparam0 = wts[0];
                        mc++;
                    }
                }

                if (n_descs > 0u) {
                    memset(&mcmds[desc_inval_idx], 0, sizeof(mcmds[desc_inval_idx]));
                    mcmds[desc_inval_idx].opcode = HEXREX_OP_NOP;
                    mcmds[desc_inval_idx].flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
                    mcmds[desc_inval_idx].a_va = st->off_moe_batch_descs;
                    mcmds[desc_inval_idx].sync_in_bytes = n_descs * (uint32_t)sizeof(hexrex_moe_batch_desc_t);
                } else {
                    memmove(&mcmds[desc_inval_idx], &mcmds[desc_inval_idx + 1u],
                            (size_t)(mc - desc_inval_idx - 1u) * sizeof(hexrex_cmd_t));
                    mc--;
                }

                if (mc > 0u) {
                    rc = hexrex_sess_ring_exec_batch(m->dsp, mcmds, NULL, mc);
                }
                if (ufs_zero_copy) hexrex_ufs_cache_unpin_batch(&m->expert_cache, pinned_slots, b);
                if (rc != HEXREX_OK) return rc;
            }

            /* Optional Batched M=C Shared Expert on HMX + Fused DSP mHC scatter */
            hexrex_cmd_t scmds[QWEN4_PREFILL_CHUNK + 8u];
            uint32_t sc = 0u;
            if (lw->has_shared_expert) {
                scmds[sc++] = q4_linear_cmd(m, C, st->off_norm, &lw->shared_w1, st->off_moe_h1, mid);
                scmds[sc++] = q4_linear_cmd(m, C, st->off_norm, &lw->shared_w3, st->off_moe_h3, mid);

                memset(&scmds[sc], 0, sizeof(scmds[sc]));
                scmds[sc].opcode = HEXREX_OP_SWIGLU_HVX;
                scmds[sc].flags = mid;
                scmds[sc].m = C;
                scmds[sc].k = m->moe_inter;
                scmds[sc].a_va = st->off_moe_h1;
                scmds[sc].b_va = st->off_moe_h3;
                scmds[sc].c_va = st->off_moe_h1;
                sc++;

                scmds[sc++] = q4_linear_cmd(m, C, st->off_moe_h1, &lw->shared_w2, st->off_moe_out, mid);

                for (uint32_t r = 0u; r < C; ++r) {
                    memset(&scmds[sc], 0, sizeof(scmds[sc]));
                    scmds[sc].opcode = HEXREX_OP_RESIDUAL_ADD_HVX;
                    scmds[sc].flags = mid | HEXREX_FLAG_SCALE_ADD;
                    scmds[sc].m = 1u;
                    scmds[sc].k = H;
                    scmds[sc].a_va = st->off_moe_out + (uint64_t)r * H * sizeof(float);
                    scmds[sc].c_va = st->off_y + (uint64_t)r * H * sizeof(float);
                    scmds[sc].fparam0 = sh_gate[r];
                    sc++;
                }
            }

            scmds[sc++] =
                q4_mhc_cmd(1u, C, S, H, st->off_streams, st->off_mhc_moe_scat[l], st->off_y, st->off_streams_tmp, mid);

            if (l + 1u == m->num_layers && (out_logits || out_topk)) {
                memset(&scmds[sc], 0, sizeof(scmds[sc]));
                scmds[sc].opcode = HEXREX_OP_NOP;
                scmds[sc].flags = HEXREX_FLAG_SKIP_CACHE_INVAL;
                scmds[sc].c_va = st->off_streams + (uint64_t)(C - 1u) * S * H * sizeof(float);
                scmds[sc].sync_out_bytes = S * H * (uint32_t)sizeof(float);
                sc++;
            }

            rc = hexrex_sess_ring_exec_batch(m->dsp, scmds, NULL, sc);
            if (rc != HEXREX_OK) return rc;
            streams_on_dsp = !(l + 1u == m->num_layers && (out_logits || out_topk));
        } else {
            memset(st->buf_moe_acc, 0, (size_t)C * H * sizeof(float));
            for (uint32_t u = 0u; u < n_uniq; ++u) {
                uint32_t e = uniq_exp[u];
                const uint8_t *slab_ptr = NULL;
                uint32_t pslot = 0u;
                bool pinned = false;
                if (m->ufs_streaming && m->has_expert_cache) {
                    uint64_t off = lw->experts_desc->offset + (uint64_t)e * m->expert_slab_bytes;
                    rc = hexrex_ufs_cache_pin_slot(&m->expert_cache, l, e, off, &pslot, &slab_ptr);
                    if (rc != HEXREX_OK) return rc;
                    pinned = true;
                } else {
                    slab_ptr = lw->experts_mmap + (size_t)e * m->expert_slab_bytes;
                }
                st->moe_grouped_fetches++;
                for (uint16_t aidx = grp_head[u]; aidx != 0xFFFFu; aidx = assign_next[aidx]) {
                    uint32_t r = assign_tok[aidx];
                    float w = assign_w[aidx];
                    run_expert_slab(m, slab_ptr, st->buf_norm + (size_t)r * H, st->buf_moe_h1, st->buf_moe_h3,
                                    st->buf_moe_out);
                    float *acc = st->buf_moe_acc + (size_t)r * H;
                    for (uint32_t d = 0u; d < H; ++d) acc[d] += w * st->buf_moe_out[d];
                    st->experts_executed++;
                }
                if (pinned) hexrex_ufs_cache_unpin_slot(&m->expert_cache, pslot);
            }

            if (lw->has_shared_expert) {
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->shared_w1, st->buf_moe_h1, C);
                hexrex_linear_f32(m->dsp, st->buf_norm, &lw->shared_w3, st->buf_moe_h3, C);
                const size_t total_inter = (size_t)C * m->moe_inter;
                for (size_t i = 0u; i < total_inter; ++i) {
                    st->buf_moe_h1[i] = hexrex_silu_f32(st->buf_moe_h1[i]) * st->buf_moe_h3[i];
                }
                hexrex_linear_f32(m->dsp, st->buf_moe_h1, &lw->shared_w2, st->buf_moe_out, C);
                for (uint32_t r = 0u; r < C; ++r) {
                    const float *acc = st->buf_moe_acc + (size_t)r * H;
                    const float *sho = st->buf_moe_out + (size_t)r * H;
                    float *yr = st->buf_y + (size_t)r * H;
                    const float sg = sh_gate[r];
                    for (uint32_t d = 0u; d < H; ++d) yr[d] = acc[d] + sg * sho[d];
                }
            } else {
                memcpy(st->buf_y, st->buf_moe_acc, (size_t)C * H * sizeof(float));
            }

            float h_pre[QWEN4_MAX_HC_STREAMS], h_post[QWEN4_MAX_HC_STREAMS];
            float h_res[QWEN4_MAX_HC_STREAMS * QWEN4_MAX_HC_STREAMS];
            mhc_compute_weights(S, lw->mhc_moe_pre, lw->mhc_moe_post, lw->mhc_moe_res, h_pre, h_post, h_res);
            for (uint32_t r = 0u; r < C; ++r) {
                mhc_scatter(S, H, st->buf_streams + (size_t)r * S * H, st->buf_streams_tmp, h_res, h_post,
                            st->buf_y + (size_t)r * H);
            }
            streams_on_dsp = false;
        }
    }

    st->prev_tok[0] = p0;
    st->prev_tok[1] = p1;
    st->cur_pos += C;

    if (out_logits || out_topk) {
        return qwen4_lm_head_exec(m, st, st->buf_streams + (size_t)(C - 1u) * S * H, ring_ok, out_logits, out_topk,
                                  k_top);
    }
    return HEXREX_OK;
}

static int qwen4_forward_seq_impl(qwen4_model_t *m, qwen4_state_t *st, const int32_t *tokens, uint32_t M,
                                  float *out_logits, hexrex_topk_row_t *out_topk, uint32_t k_top) {
    if (!m || !st || !tokens || M == 0u) return HEXREX_ERR_INVALID;
    uint32_t pos = 0u;
    while (pos < M) {
        uint32_t chunk = M - pos;
        if (chunk > QWEN4_PREFILL_CHUNK) chunk = QWEN4_PREFILL_CHUNK;
        bool is_last = (pos + chunk == M);
        int rc;
        if (chunk >= 2u) {
            rc = qwen4_prefill_chunk(m, st, tokens + pos, chunk, is_last ? out_logits : NULL, is_last ? out_topk : NULL,
                                     k_top);
        } else {
            rc = qwen4_step_one(m, st, tokens[pos], is_last ? out_logits : NULL, is_last ? out_topk : NULL, k_top);
        }
        if (rc != HEXREX_OK) return rc;
        pos += chunk;
    }
    return HEXREX_OK;
}

int qwen4_forward_seq(qwen4_model_t *m, qwen4_state_t *st, const int32_t *tokens, uint32_t M, float *out_logits) {
    return qwen4_forward_seq_impl(m, st, tokens, M, out_logits, NULL, 1u);
}

int qwen4_forward_seq_topk(qwen4_model_t *m, qwen4_state_t *st, const int32_t *tokens, uint32_t M, uint32_t k_top,
                           hexrex_topk_row_t *out_topk) {
    if (!out_topk) return HEXREX_ERR_INVALID;
    return qwen4_forward_seq_impl(m, st, tokens, M, NULL, out_topk, k_top);
}
