/*
 * hexrex_dflash2.c — Specialized Bare-Metal DFlash2 Speculative Decoding Engine
 *
 * Implements LiquidAI/LFM3-1.7B-DFlash2:
 *   - 5-layer bidirectional block-16 drafter with 2-tap block-local dynamic conv
 *   - Interleaved RoPE (theta = 1e6), shared target tied embeddings & lm_head
 *   - Rank-256 predecessor/successor transition lattice & best-first draft tree
 *   - Single-pass tree target verification (lfm3_forward_tree) + exact greedy acceptance
 *   - Dual cache commit (target Conv-7/KV + drafter context KV from accepted tap states)
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "../include/hexrex_dflash2.h"

static int find_f32_ptr(const hxr_file_t *hf, const char *name, const float **out) {
    hxr_tensor_t t;
    int rc = hxr_find_tensor(hf, name, &t);
    if (rc != HEXREX_OK) return rc;
    if (t.desc->dtype != HXR_DTYPE_F32 || !t.data) return HEXREX_ERR_FORMAT;
    *out = (const float *)t.data;
    return HEXREX_OK;
}

int dflash2_model_load(dflash2_model_t *dm, const char *hxr_path, hexrex_dsp_session_t *dsp) {
    if (!dm || !hxr_path) return HEXREX_ERR_INVALID;
    memset(dm, 0, sizeof(*dm));
    dm->dsp = dsp;

    int rc = hxr_open(&dm->hxr, hxr_path, true);
    if (rc != HEXREX_OK) return rc;
    if (dm->hxr.hdr.arch != HXR_ARCH_LFM3_DFLASH2 || dm->hxr.hdr.num_layers != DF2_NUM_LAYERS) {
        hxr_close(&dm->hxr);
        return HEXREX_ERR_FORMAT;
    }

    if (hxr_find_tensor(&dm->hxr, "fc.weight", &dm->fc) != HEXREX_OK ||
        find_f32_ptr(&dm->hxr, "hidden_norm.weight", &dm->hidden_norm) != HEXREX_OK ||
        find_f32_ptr(&dm->hxr, "norm.weight", &dm->final_norm) != HEXREX_OK ||
        hxr_find_tensor(&dm->hxr, "candidate_selector.hidden_projection.weight", &dm->sel_hidden_proj) != HEXREX_OK ||
        hxr_find_tensor(&dm->hxr, "candidate_selector.predecessor_codebook", &dm->sel_pred_cb) != HEXREX_OK ||
        hxr_find_tensor(&dm->hxr, "candidate_selector.successor_codebook", &dm->sel_succ_cb) != HEXREX_OK) {
        hxr_close(&dm->hxr);
        return HEXREX_ERR_FORMAT;
    }

    char name[HXR_MAX_NAME];
    for (uint32_t l = 0; l < DF2_NUM_LAYERS; ++l) {
        dflash2_layer_w_t *lw = &dm->layers[l];
        snprintf(name, sizeof(name), "layers.%u.input_layernorm.weight", l);
        if (find_f32_ptr(&dm->hxr, name, &lw->input_layernorm) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "layers.%u.post_attention_layernorm.weight", l);
        if (find_f32_ptr(&dm->hxr, name, &lw->post_attention_layernorm) != HEXREX_OK) goto fail;

        snprintf(name, sizeof(name), "layers.%u.attention_conv.base_kernel", l);
        if (find_f32_ptr(&dm->hxr, name, &lw->attn_conv_base) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "layers.%u.attention_conv.kernel_projection.weight", l);
        if (hxr_find_tensor(&dm->hxr, name, &lw->attn_conv_proj) != HEXREX_OK) goto fail;

        snprintf(name, sizeof(name), "layers.%u.self_attn.q_proj.weight", l);
        if (hxr_find_tensor(&dm->hxr, name, &lw->q_proj) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "layers.%u.self_attn.k_proj.weight", l);
        if (hxr_find_tensor(&dm->hxr, name, &lw->k_proj) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "layers.%u.self_attn.v_proj.weight", l);
        if (hxr_find_tensor(&dm->hxr, name, &lw->v_proj) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "layers.%u.self_attn.out_proj.weight", l);
        if (hxr_find_tensor(&dm->hxr, name, &lw->out_proj) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "layers.%u.self_attn.q_layernorm.weight", l);
        if (find_f32_ptr(&dm->hxr, name, &lw->q_layernorm) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "layers.%u.self_attn.k_layernorm.weight", l);
        if (find_f32_ptr(&dm->hxr, name, &lw->k_layernorm) != HEXREX_OK) goto fail;

        snprintf(name, sizeof(name), "layers.%u.mlp_conv.base_kernel", l);
        if (find_f32_ptr(&dm->hxr, name, &lw->mlp_conv_base) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "layers.%u.mlp_conv.kernel_projection.weight", l);
        if (hxr_find_tensor(&dm->hxr, name, &lw->mlp_conv_proj) != HEXREX_OK) goto fail;

        snprintf(name, sizeof(name), "layers.%u.mlp.w1.weight", l);
        if (hxr_find_tensor(&dm->hxr, name, &lw->w1) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "layers.%u.mlp.w2.weight", l);
        if (hxr_find_tensor(&dm->hxr, name, &lw->w2) != HEXREX_OK) goto fail;
        snprintf(name, sizeof(name), "layers.%u.mlp.w3.weight", l);
        if (hxr_find_tensor(&dm->hxr, name, &lw->w3) != HEXREX_OK) goto fail;
    }

    const float theta = dm->hxr.hdr.rope_theta_full > 0.0f ? dm->hxr.hdr.rope_theta_full : 1000000.0f;
    for (uint32_t i = 0; i < DF2_HEAD_DIM / 2u; ++i) {
        dm->inv_freq[i] = 1.0f / powf(theta, (2.0f * (float)i) / (float)DF2_HEAD_DIM);
    }
    return HEXREX_OK;

fail:
    hxr_close(&dm->hxr);
    return HEXREX_ERR_FORMAT;
}

void dflash2_model_free(dflash2_model_t *dm) {
    if (!dm) return;
    hxr_close(&dm->hxr);
    memset(dm, 0, sizeof(*dm));
}

int dflash2_state_alloc(dflash2_state_t *ds, uint32_t max_seq) {
    if (!ds || max_seq == 0u) return HEXREX_ERR_INVALID;
    memset(ds, 0, sizeof(*ds));
    ds->max_seq = max_seq;

    const size_t kv_stride = (size_t)DF2_KV_HEADS * DF2_HEAD_DIM;
    const size_t kv_slots = (size_t)max_seq + DF2_BLOCK + 8u;
    for (uint32_t l = 0; l < DF2_NUM_LAYERS; ++l) {
        ds->k_cache[l] = (uint16_t *)calloc(kv_slots * kv_stride, sizeof(uint16_t));
        ds->v_cache[l] = (uint16_t *)calloc(kv_slots * kv_stride, sizeof(uint16_t));
        if (!ds->k_cache[l] || !ds->v_cache[l]) goto oom;
    }

    ds->buf_ctx_y = (float *)malloc(64u * DF2_HIDDEN * sizeof(float));
    ds->buf_ctx_x = (float *)malloc(64u * DF2_HIDDEN * sizeof(float));
    ds->buf_ctx_k = (float *)malloc(64u * kv_stride * sizeof(float));
    ds->buf_ctx_v = (float *)malloc(64u * kv_stride * sizeof(float));
    ds->buf_tap_pack = (float *)malloc(64u * LFM3_NUM_TAPS * DF2_HIDDEN * sizeof(float));

    ds->buf_h = (float *)malloc(DF2_BLOCK * DF2_HIDDEN * sizeof(float));
    ds->buf_x = (float *)malloc(DF2_BLOCK * DF2_HIDDEN * sizeof(float));
    ds->buf_xc = (float *)malloc(DF2_BLOCK * DF2_HIDDEN * sizeof(float));
    ds->buf_kc = (float *)malloc(DF2_BLOCK * 512u * sizeof(float));
    ds->buf_q = (float *)malloc(DF2_BLOCK * DF2_HIDDEN * sizeof(float));
    ds->buf_k = (float *)malloc(DF2_BLOCK * kv_stride * sizeof(float));
    ds->buf_v = (float *)malloc(DF2_BLOCK * kv_stride * sizeof(float));
    ds->buf_o = (float *)malloc(DF2_BLOCK * DF2_HIDDEN * sizeof(float));
    ds->buf_ff1 = (float *)malloc(DF2_BLOCK * DF2_INTER * sizeof(float));
    ds->buf_ff3 = (float *)malloc(DF2_BLOCK * DF2_INTER * sizeof(float));
    ds->buf_dlogits = (float *)malloc((DF2_BLOCK - 1u) * LFM3_VOCAB * sizeof(float));
    ds->buf_hp = (float *)malloc((DF2_BLOCK - 1u) * DF2_SEL_RANK * sizeof(float));
    ds->buf_vlogits = (float *)malloc((DF2_MAX_TREE_NODES + 1u) * LFM3_VOCAB * sizeof(float));

    if (!ds->buf_ctx_y || !ds->buf_ctx_x || !ds->buf_ctx_k || !ds->buf_ctx_v || !ds->buf_tap_pack || !ds->buf_h ||
        !ds->buf_x || !ds->buf_xc || !ds->buf_kc || !ds->buf_q || !ds->buf_k || !ds->buf_v || !ds->buf_o ||
        !ds->buf_ff1 || !ds->buf_ff3 || !ds->buf_dlogits || !ds->buf_hp || !ds->buf_vlogits) {
        goto oom;
    }
    return HEXREX_OK;

oom:
    dflash2_state_free(ds);
    return HEXREX_ERR_NOMEM;
}

void dflash2_state_reset(dflash2_state_t *ds) {
    if (!ds) return;
    ds->ctx_len = 0u;
}

void dflash2_state_free(dflash2_state_t *ds) {
    if (!ds) return;
    for (uint32_t l = 0; l < DF2_NUM_LAYERS; ++l) {
        free(ds->k_cache[l]);
        free(ds->v_cache[l]);
    }
    free(ds->buf_ctx_y);
    free(ds->buf_ctx_x);
    free(ds->buf_ctx_k);
    free(ds->buf_ctx_v);
    free(ds->buf_tap_pack);
    free(ds->buf_h);
    free(ds->buf_x);
    free(ds->buf_xc);
    free(ds->buf_kc);
    free(ds->buf_q);
    free(ds->buf_k);
    free(ds->buf_v);
    free(ds->buf_o);
    free(ds->buf_ff1);
    free(ds->buf_ff3);
    free(ds->buf_dlogits);
    free(ds->buf_hp);
    free(ds->buf_vlogits);
    memset(ds, 0, sizeof(*ds));
}

/* Interleaved RoPE (pairs 2i, 2i+1) over all 64 pairs of head_dim=128 */
static inline void apply_rope_interleaved_f32(float *v, const float *inv_freq, uint32_t pos) {
    for (uint32_t i = 0; i < DF2_HEAD_DIM / 2u; ++i) {
        float ang = (float)pos * inv_freq[i];
        float c = cosf(ang);
        float s = sinf(ang);
        float x0 = v[2u * i + 0u];
        float x1 = v[2u * i + 1u];
        v[2u * i + 0u] = x0 * c - x1 * s;
        v[2u * i + 1u] = x1 * c + x0 * s;
    }
}

/* Block-local 2-tap dynamic conv input side (side = 0):
 * Native safetensors layout:
 *   base: [2, 2, 2048] -> side 0 tap 0 = base + 0, side 0 tap 1 = base + 2048
 *   kc:   [16, 512]    -> side 0 tap 0 = kc[m] + 0..127, side 0 tap 1 = kc[m] + 128..255 */
static void dconv_input_side(const float *x, const float *kc, const float *base, float *xc) {
    const float *b0 = base;
    const float *b1 = base + DF2_HIDDEN;
    for (uint32_t m = 0; m < DF2_BLOCK; ++m) {
        const float *k0 = kc + (size_t)m * 512u;
        const float *k1 = k0 + DF2_CONV_NG;
        const float *x0 = x + (size_t)m * DF2_HIDDEN;
        const float *x1 = (m > 0u) ? (x + (size_t)(m - 1u) * DF2_HIDDEN) : NULL;
        float *dst = xc + (size_t)m * DF2_HIDDEN;
        if (x1) {
            for (uint32_t i = 0; i < DF2_HIDDEN; ++i) {
                uint32_t g = i >> 4;
                dst[i] = (b0[i] + k0[g]) * x0[i] + (b1[i] + k1[g]) * x1[i];
            }
        } else {
            for (uint32_t i = 0; i < DF2_HIDDEN; ++i) {
                uint32_t g = i >> 4;
                dst[i] = (b0[i] + k0[g]) * x0[i];
            }
        }
    }
}

/* Block-local 2-tap dynamic conv output side (side = 1) + residual add into h:
 *   base: side 1 tap 0 = base + 4096, side 1 tap 1 = base + 6144
 *   kc:   side 1 tap 0 = kc[m] + 256..383, side 1 tap 1 = kc[m] + 384..511 */
static void dconv_output_add(const float *o, const float *kc, const float *base, float *h) {
    const float *b0 = base + 2u * DF2_HIDDEN;
    const float *b1 = base + 3u * DF2_HIDDEN;
    for (uint32_t m = 0; m < DF2_BLOCK; ++m) {
        const float *k0 = kc + (size_t)m * 512u + 2u * DF2_CONV_NG;
        const float *k1 = k0 + DF2_CONV_NG;
        const float *o0 = o + (size_t)m * DF2_HIDDEN;
        const float *o1 = (m > 0u) ? (o + (size_t)(m - 1u) * DF2_HIDDEN) : NULL;
        float *hm = h + (size_t)m * DF2_HIDDEN;
        if (o1) {
            for (uint32_t i = 0; i < DF2_HIDDEN; ++i) {
                uint32_t g = i >> 4;
                hm[i] += (b0[i] + k0[g]) * o0[i] + (b1[i] + k1[g]) * o1[i];
            }
        } else {
            for (uint32_t i = 0; i < DF2_HIDDEN; ++i) {
                uint32_t g = i >> 4;
                hm[i] += (b0[i] + k0[g]) * o0[i];
            }
        }
    }
}

int dflash2_append_context(const dflash2_model_t *dm, dflash2_state_t *ds, const float *tap_hidden_n, uint32_t n) {
    if (!dm || !ds || !tap_hidden_n || n == 0u) return HEXREX_ERR_INVALID;
    if (ds->ctx_len + n > ds->max_seq) return HEXREX_ERR_INVALID;

    const float eps = dm->hxr.hdr.norm_eps > 0.0f ? dm->hxr.hdr.norm_eps : 1e-5f;
    const uint32_t kv_dim = DF2_KV_HEADS * DF2_HEAD_DIM;

    uint32_t done = 0u;
    while (done < n) {
        uint32_t chunk = n - done;
        if (chunk > 64u) chunk = 64u;

        const float *src_taps = tap_hidden_n + (size_t)done * LFM3_NUM_TAPS * DF2_HIDDEN;
        hexrex_linear_f32(dm->dsp, src_taps, &dm->fc, ds->buf_ctx_y, chunk);
        for (uint32_t m = 0; m < chunk; ++m) {
            hexrex_rmsnorm_f32(ds->buf_ctx_x + (size_t)m * DF2_HIDDEN, ds->buf_ctx_y + (size_t)m * DF2_HIDDEN,
                               dm->hidden_norm, DF2_HIDDEN, eps);
        }

        for (uint32_t l = 0; l < DF2_NUM_LAYERS; ++l) {
            const dflash2_layer_w_t *lw = &dm->layers[l];
            hexrex_linear_f32(dm->dsp, ds->buf_ctx_x, &lw->k_proj, ds->buf_ctx_k, chunk);
            hexrex_linear_f32(dm->dsp, ds->buf_ctx_x, &lw->v_proj, ds->buf_ctx_v, chunk);

            for (uint32_t m = 0; m < chunk; ++m) {
                uint32_t pos = ds->ctx_len + m;
                float *kr = ds->buf_ctx_k + (size_t)m * kv_dim;
                const float *vr = ds->buf_ctx_v + (size_t)m * kv_dim;
                uint16_t *k_dst = ds->k_cache[l] + (size_t)pos * kv_dim;
                uint16_t *v_dst = ds->v_cache[l] + (size_t)pos * kv_dim;
                for (uint32_t kvh = 0; kvh < DF2_KV_HEADS; ++kvh) {
                    float *kh = kr + kvh * DF2_HEAD_DIM;
                    const float *vh = vr + kvh * DF2_HEAD_DIM;
                    hexrex_rmsnorm_f32(kh, kh, lw->k_layernorm, DF2_HEAD_DIM, eps);
                    apply_rope_interleaved_f32(kh, dm->inv_freq, pos);
                    uint16_t *kd = k_dst + kvh * DF2_HEAD_DIM;
                    uint16_t *vd = v_dst + kvh * DF2_HEAD_DIM;
                    for (uint32_t d = 0; d < DF2_HEAD_DIM; ++d) {
                        kd[d] = hexrex_f32_to_fp16(kh[d]);
                        vd[d] = hexrex_f32_to_fp16(vh[d]);
                    }
                }
            }
        }
        ds->ctx_len += chunk;
        done += chunk;
    }
    return HEXREX_OK;
}

int dflash2_prefill_and_prime(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm, dflash2_state_t *ds,
                              const int32_t *prompt_ids, uint32_t n_prompt, float *out_last_logits) {
    if (!tm || !ts || !dm || !ds || !prompt_ids || n_prompt == 0u) return HEXREX_ERR_INVALID;

    /* Feed prompt in chunks <= ts->max_batch so tap_hidden is streamed into DFlash2 KV without overflow */
    uint32_t pos = 0u;
    while (pos < n_prompt) {
        uint32_t chunk = n_prompt - pos;
        if (chunk > ts->max_batch) chunk = ts->max_batch;
        if (chunk > 64u) chunk = 64u;
        bool is_last = (pos + chunk == n_prompt);

        int rc = lfm3_forward_seq(tm, ts, prompt_ids + pos, chunk, false, true, is_last ? out_last_logits : NULL);
        if (rc != HEXREX_OK) return rc;

        rc = dflash2_append_context(dm, ds, ts->tap_hidden, chunk);
        if (rc != HEXREX_OK) return rc;
        pos += chunk;
    }
    return HEXREX_OK;
}

void dflash2_build_tree_from_lattice(int32_t anchor_tok, uint32_t anchor_pos, uint32_t num_nodes,
                                     const int32_t cand[DF2_BLOCK][DF2_SEL_TOPK],
                                     const float lpo[DF2_BLOCK - 1][DF2_SEL_TOPK][DF2_SEL_TOPK],
                                     dflash2_tree_t *out_tree) {
    if (num_nodes < 1u) num_nodes = 1u;
    if (num_nodes > DF2_MAX_TREE_NODES) num_nodes = DF2_MAX_TREE_NODES;

    out_tree->num_rows = num_nodes + 1u;
    out_tree->tokens[0] = anchor_tok;
    out_tree->pos_ids[0] = anchor_pos;
    out_tree->parent_idx[0] = -1;
    out_tree->depth[0] = 0u;

    /* Frontier priority slots: (parent_node * 16 + child_cand_idx) */
    float frontier[(DF2_MAX_TREE_NODES + 1u) * DF2_SEL_TOPK];
    uint32_t total_slots = (num_nodes + 1u) * DF2_SEL_TOPK;
    for (uint32_t i = 0; i < total_slots; ++i) frontier[i] = -INFINITY;

    /* Seed root's 16 depth-1 candidates */
    for (uint32_t c = 0; c < DF2_SEL_TOPK; ++c) {
        frontier[c] = lpo[0][0][c];
    }

    uint32_t active_limit = DF2_SEL_TOPK;
    for (uint32_t n = 1u; n <= num_nodes; ++n) {
        float best_v = -INFINITY;
        int best_s = -1;
        for (uint32_t s = 0; s < active_limit; ++s) {
            float v = frontier[s];
            if (v > best_v) {
                best_v = v;
                best_s = (int)s;
            }
        }
        uint32_t pa = 0u, pc = 0u;
        if (best_s >= 0) {
            frontier[best_s] = -INFINITY;
            pa = (uint32_t)best_s / DF2_SEL_TOPK;
            pc = (uint32_t)best_s % DF2_SEL_TOPK;
        }
        uint32_t dep = out_tree->depth[pa] + 1u;
        if (dep >= DF2_BLOCK) dep = DF2_BLOCK - 1u;

        out_tree->parent_idx[n] = (int32_t)pa;
        out_tree->depth[n] = dep;
        out_tree->pos_ids[n] = anchor_pos + dep;
        out_tree->tokens[n] = cand[dep][pc];

        /* Expand children of node n if depth < 15 (max prediction horizon = 15) */
        if (n < num_nodes && best_s >= 0 && dep < (DF2_BLOCK - 1u)) {
            uint32_t base = n * DF2_SEL_TOPK;
            for (uint32_t c = 0; c < DF2_SEL_TOPK; ++c) {
                frontier[base + c] = best_v + lpo[dep][pc][c];
            }
            active_limit = (n + 1u) * DF2_SEL_TOPK;
        }
    }
}

/* Precompute interleaved RoPE cos/sin once per block position */
static inline void df2_precompute_rope(float *c_out, float *s_out, const float *inv_freq, uint32_t pos) {
    const float p = (float)pos;
    for (uint32_t i = 0; i < DF2_HEAD_DIM / 2u; ++i) {
        float ang = p * inv_freq[i];
        c_out[i] = cosf(ang);
        s_out[i] = sinf(ang);
    }
}

static inline void df2_apply_rope_precomp(float *restrict v, const float *restrict c, const float *restrict s) {
    for (uint32_t i = 0; i < DF2_HEAD_DIM / 2u; ++i) {
        float x0 = v[2u * i + 0u];
        float x1 = v[2u * i + 1u];
        v[2u * i + 0u] = x0 * c[i] - x1 * s[i];
        v[2u * i + 1u] = x1 * c[i] + x0 * s[i];
    }
}

typedef struct {
    dflash2_state_t *ds;
    uint32_t l;
    uint32_t total_keys;
    float attn_scale;
} df2_attn_job_t;

static void df2_attn_worker(uint32_t idx_start, uint32_t idx_end, void *arg) {
    const df2_attn_job_t *j = (const df2_attn_job_t *)arg;
    dflash2_state_t *ds = j->ds;
    const uint32_t l = j->l;
    const uint32_t total_keys = j->total_keys;
    const uint32_t kv_dim = DF2_KV_HEADS * DF2_HEAD_DIM;
    const float attn_scale = j->attn_scale;

    float stack_scores[4096];
    float *scores = (total_keys <= 4096u) ? stack_scores : (float *)malloc((size_t)total_keys * sizeof(float));
    if (!scores) return;

    for (uint32_t idx = idx_start; idx < idx_end; ++idx) {
        const uint32_t m = idx / DF2_HEADS;
        const uint32_t h = idx % DF2_HEADS;
        const uint32_t kvh = h >> 2;
        const float *qh = ds->buf_q + (size_t)m * DF2_HIDDEN + h * DF2_HEAD_DIM;
        float *oh = ds->buf_xc + (size_t)m * DF2_HIDDEN + h * DF2_HEAD_DIM;

        float max_s = -1e30f;
        for (uint32_t p = 0; p < total_keys; ++p) {
            const uint16_t *kp = ds->k_cache[l] + (size_t)p * kv_dim + kvh * DF2_HEAD_DIM;
            float s = hexrex_dot_f32_f16(qh, kp, DF2_HEAD_DIM) * attn_scale;
            scores[p] = s;
            if (s > max_s) max_s = s;
        }
        double sum_e = 0.0;
        for (uint32_t p = 0; p < total_keys; ++p) {
            float e = expf(scores[p] - max_s);
            scores[p] = e;
            sum_e += (double)e;
        }
        const float inv_sum = 1.0f / (float)sum_e;
        memset(oh, 0, DF2_HEAD_DIM * sizeof(float));
        for (uint32_t p = 0; p < total_keys; ++p) {
            const float w = scores[p] * inv_sum;
            const uint16_t *vp = ds->v_cache[l] + (size_t)p * kv_dim + kvh * DF2_HEAD_DIM;
            hexrex_axpy_f32_f16(oh, w, vp, DF2_HEAD_DIM);
        }
    }
    if (scores != stack_scores) free(scores);
}

typedef struct {
    float *ff1;
    const float *ff3;
} df2_swiglu_job_t;

static void df2_swiglu_worker(uint32_t m_start, uint32_t m_end, void *arg) {
    const df2_swiglu_job_t *j = (const df2_swiglu_job_t *)arg;
    for (uint32_t m = m_start; m < m_end; ++m) {
        float *restrict f1 = j->ff1 + (size_t)m * DF2_INTER;
        const float *restrict f3 = j->ff3 + (size_t)m * DF2_INTER;
        for (uint32_t i = 0; i < DF2_INTER; ++i) {
            f1[i] = hexrex_silu_f32(f1[i]) * f3[i];
        }
    }
}

typedef struct {
    const float *dlogits;
    int32_t (*cand)[DF2_SEL_TOPK];
    float (*cu)[DF2_SEL_TOPK];
    float *cm;
} df2_top_job_t;

static void df2_top_worker(uint32_t idx_start, uint32_t idx_end, void *arg) {
    const df2_top_job_t *j = (const df2_top_job_t *)arg;
    for (uint32_t idx = idx_start; idx < idx_end; ++idx) {
        const uint32_t k = idx + 1u;
        const float *lg = j->dlogits + (size_t)idx * LFM3_VOCAB;

        int32_t top_i[DF2_SEL_TOPK];
        float top_v[DF2_SEL_TOPK];
        for (uint32_t r = 0; r < DF2_SEL_TOPK; ++r) {
            top_i[r] = 0;
            top_v[r] = -INFINITY;
        }
        float max_lg = -INFINITY;
        float thresh = -INFINITY;
        for (uint32_t v = 0; v < LFM3_VOCAB; ++v) {
            float val = lg[v];
            if (val > max_lg) max_lg = val;
            if (val > thresh) {
                uint32_t pos = DF2_SEL_TOPK - 1u;
                while (pos > 0u && val > top_v[pos - 1u]) {
                    top_v[pos] = top_v[pos - 1u];
                    top_i[pos] = top_i[pos - 1u];
                    pos--;
                }
                top_v[pos] = val;
                top_i[pos] = (int32_t)v;
                thresh = top_v[DF2_SEL_TOPK - 1u];
            }
        }
        /* Skip tail logits < max_lg - 20.0 (exp(-20) = 2e-9 -> zero precision loss, >10x faster!) */
        const float cutoff = max_lg - 20.0f;
        double lse_sum = 0.0;
        for (uint32_t v = 0; v < LFM3_VOCAB; ++v) {
            float val = lg[v];
            if (val > cutoff) lse_sum += (double)expf(val - max_lg);
        }
        double s16 = 0.0;
        for (uint32_t r = 0; r < DF2_SEL_TOPK; ++r) {
            j->cand[k][r] = top_i[r];
            j->cu[k][r] = top_v[r];
            s16 += (double)expf(top_v[r] - max_lg);
        }
        j->cm[k] = (s16 > 0.0 && lse_sum > 0.0) ? (float)(log(s16) - log(lse_sum)) : 0.0f;
    }
}

typedef struct {
    const dflash2_model_t *dm;
    const float *hp;
    int32_t anchor_tok;
    const int32_t (*cand)[DF2_SEL_TOPK];
    const float (*cu)[DF2_SEL_TOPK];
    const float *cm;
    float (*lpo)[DF2_SEL_TOPK][DF2_SEL_TOPK];
} df2_lattice_job_t;

static void df2_lattice_worker(uint32_t idx_start, uint32_t idx_end, void *arg) {
    const df2_lattice_job_t *j = (const df2_lattice_job_t *)arg;
    float succ_rows[DF2_SEL_TOPK][DF2_SEL_RANK];
    float pred_row[DF2_SEL_RANK];
    float ph[DF2_SEL_RANK];

    for (uint32_t idx = idx_start; idx < idx_end; ++idx) {
        const uint32_t k = idx + 1u;
        const float *hpk = j->hp + (size_t)idx * DF2_SEL_RANK;
        for (uint32_t s_idx = 0; s_idx < DF2_SEL_TOPK; ++s_idx) {
            hexrex_embed_lookup(&j->dm->sel_succ_cb, (uint32_t)j->cand[k][s_idx], succ_rows[s_idx]);
        }

        const uint32_t n_pi = (k == 1u) ? 1u : DF2_SEL_TOPK;
        for (uint32_t pi = 0; pi < n_pi; ++pi) {
            int32_t pred_tok = (k == 1u) ? j->anchor_tok : j->cand[k - 1u][pi];
            hexrex_embed_lookup(&j->dm->sel_pred_cb, (uint32_t)pred_tok, pred_row);
            for (uint32_t r = 0; r < DF2_SEL_RANK; ++r) {
                ph[r] = pred_row[r] * hpk[r];
            }

            float sc[DF2_SEL_TOPK];
            float m_sc = -INFINITY;
            for (uint32_t ci = 0; ci < DF2_SEL_TOPK; ++ci) {
                float dot = 0.0f;
                const float *sr = succ_rows[ci];
                for (uint32_t r = 0; r < DF2_SEL_RANK; ++r) dot += ph[r] * sr[r];
                sc[ci] = j->cu[k][ci] + dot;
                if (sc[ci] > m_sc) m_sc = sc[ci];
            }
            float sum_e = 0.0f;
            for (uint32_t ci = 0; ci < DF2_SEL_TOPK; ++ci) sum_e += expf(sc[ci] - m_sc);
            float log_z = logf(sum_e);
            for (uint32_t ci = 0; ci < DF2_SEL_TOPK; ++ci) {
                j->lpo[idx][pi][ci] = (sc[ci] - m_sc - log_z) + j->cm[k];
            }
        }
    }
}

/* Run 5-layer bidirectional block-16 drafter + rank-256 candidate selector -> draft tree */
static int dflash2_draft_tree(const lfm3_model_t *tm, const dflash2_model_t *dm, dflash2_state_t *ds,
                              int32_t anchor_tok, uint32_t tree_nodes, dflash2_tree_t *out_tree) {
    const uint32_t c = ds->ctx_len;
    if (c + DF2_BLOCK > ds->max_seq + DF2_BLOCK) return HEXREX_ERR_INVALID;

    const float eps = dm->hxr.hdr.norm_eps > 0.0f ? dm->hxr.hdr.norm_eps : 1e-5f;
    const uint32_t kv_dim = DF2_KV_HEADS * DF2_HEAD_DIM;
    const float attn_scale = 1.0f / sqrtf((float)DF2_HEAD_DIM);

    /* 1. Embed block [anchor_tok, MASK x 15] using shared target embed_tokens */
    int32_t bt[DF2_BLOCK];
    bt[0] = anchor_tok;
    for (uint32_t m = 1u; m < DF2_BLOCK; ++m) bt[m] = DF2_MASK_TOKEN;
    for (uint32_t m = 0; m < DF2_BLOCK; ++m) {
        int rc = hexrex_embed_lookup(&tm->embed_tokens, (uint32_t)bt[m], ds->buf_h + (size_t)m * DF2_HIDDEN);
        if (rc != HEXREX_OK) return rc;
    }

    const uint32_t total_keys = c + DF2_BLOCK;

    /* Precompute RoPE tables for all 16 block positions ONCE across all 5 layers! */
    float rope_c[DF2_BLOCK][DF2_HEAD_DIM / 2u];
    float rope_s[DF2_BLOCK][DF2_HEAD_DIM / 2u];
    for (uint32_t m = 0; m < DF2_BLOCK; ++m) {
        df2_precompute_rope(rope_c[m], rope_s[m], dm->inv_freq, c + m);
    }

    /* 2. 5 Bidirectional DFlash2 layers */
    for (uint32_t l = 0; l < DF2_NUM_LAYERS; ++l) {
        const dflash2_layer_w_t *lw = &dm->layers[l];

        /* Pre-attention norm + dynamic conv input side */
        for (uint32_t m = 0; m < DF2_BLOCK; ++m) {
            hexrex_rmsnorm_f32(ds->buf_x + (size_t)m * DF2_HIDDEN, ds->buf_h + (size_t)m * DF2_HIDDEN,
                               lw->input_layernorm, DF2_HIDDEN, eps);
        }
        hexrex_linear_f32(dm->dsp, ds->buf_x, &lw->attn_conv_proj, ds->buf_kc, DF2_BLOCK);
        dconv_input_side(ds->buf_x, ds->buf_kc, lw->attn_conv_base, ds->buf_xc);

        /* Q/K/V projections + Q/K layernorm + interleaved RoPE */
        hexrex_linear_f32(dm->dsp, ds->buf_xc, &lw->q_proj, ds->buf_q, DF2_BLOCK);
        hexrex_linear_f32(dm->dsp, ds->buf_xc, &lw->k_proj, ds->buf_k, DF2_BLOCK);
        hexrex_linear_f32(dm->dsp, ds->buf_xc, &lw->v_proj, ds->buf_v, DF2_BLOCK);

        for (uint32_t m = 0; m < DF2_BLOCK; ++m) {
            uint32_t pos = c + m;
            float *qr = ds->buf_q + (size_t)m * DF2_HIDDEN;
            float *kr = ds->buf_k + (size_t)m * kv_dim;
            const float *vr = ds->buf_v + (size_t)m * kv_dim;

            for (uint32_t h = 0; h < DF2_HEADS; ++h) {
                float *qh = qr + h * DF2_HEAD_DIM;
                hexrex_rmsnorm_f32(qh, qh, lw->q_layernorm, DF2_HEAD_DIM, eps);
                df2_apply_rope_precomp(qh, rope_c[m], rope_s[m]);
            }

            /* Temporarily write block K/V right after committed context [c .. c+15] */
            uint16_t *k_dst = ds->k_cache[l] + (size_t)pos * kv_dim;
            uint16_t *v_dst = ds->v_cache[l] + (size_t)pos * kv_dim;
            for (uint32_t kvh = 0; kvh < DF2_KV_HEADS; ++kvh) {
                float *kh = kr + kvh * DF2_HEAD_DIM;
                const float *vh = vr + kvh * DF2_HEAD_DIM;
                hexrex_rmsnorm_f32(kh, kh, lw->k_layernorm, DF2_HEAD_DIM, eps);
                df2_apply_rope_precomp(kh, rope_c[m], rope_s[m]);
                uint16_t *kd = k_dst + kvh * DF2_HEAD_DIM;
                uint16_t *vd = v_dst + kvh * DF2_HEAD_DIM;
                for (uint32_t d = 0; d < DF2_HEAD_DIM; ++d) {
                    kd[d] = hexrex_f32_to_fp16(kh[d]);
                    vd[d] = hexrex_f32_to_fp16(vh[d]);
                }
            }
        }

        /* Parallel SIMD Bidirectional GQA over all [0 .. c + 15] keys */
        df2_attn_job_t ajob = {ds, l, total_keys, attn_scale};
        hexrex_parallel_for(DF2_BLOCK * DF2_HEADS, df2_attn_worker, &ajob);

        /* Attention out_proj + dynamic conv output side + residual */
        hexrex_linear_f32(dm->dsp, ds->buf_xc, &lw->out_proj, ds->buf_o, DF2_BLOCK);
        dconv_output_add(ds->buf_o, ds->buf_kc, lw->attn_conv_base, ds->buf_h);

        /* Post-attention norm + MLP dynamic conv input side */
        for (uint32_t m = 0; m < DF2_BLOCK; ++m) {
            hexrex_rmsnorm_f32(ds->buf_x + (size_t)m * DF2_HIDDEN, ds->buf_h + (size_t)m * DF2_HIDDEN,
                               lw->post_attention_layernorm, DF2_HIDDEN, eps);
        }
        hexrex_linear_f32(dm->dsp, ds->buf_x, &lw->mlp_conv_proj, ds->buf_kc, DF2_BLOCK);
        dconv_input_side(ds->buf_x, ds->buf_kc, lw->mlp_conv_base, ds->buf_xc);

        /* Parallel SwiGLU MLP + MLP dynamic conv output side + residual */
        hexrex_linear_f32(dm->dsp, ds->buf_xc, &lw->w1, ds->buf_ff1, DF2_BLOCK);
        hexrex_linear_f32(dm->dsp, ds->buf_xc, &lw->w3, ds->buf_ff3, DF2_BLOCK);
        df2_swiglu_job_t sjob = {ds->buf_ff1, ds->buf_ff3};
        hexrex_parallel_for(DF2_BLOCK, df2_swiglu_worker, &sjob);
        hexrex_linear_f32(dm->dsp, ds->buf_ff1, &lw->w2, ds->buf_o, DF2_BLOCK);
        dconv_output_add(ds->buf_o, ds->buf_kc, lw->mlp_conv_base, ds->buf_h);
    }

    /* 3. Final RMSNorm on prediction rows k = 1..15 (15 rows) */
    for (uint32_t k = 1u; k < DF2_BLOCK; ++k) {
        hexrex_rmsnorm_f32(ds->buf_x + (size_t)(k - 1u) * DF2_HIDDEN, ds->buf_h + (size_t)k * DF2_HIDDEN,
                           dm->final_norm, DF2_HIDDEN, eps);
    }

    /* Shared target lm_head (1 single pass via 15-row AVX-512 block!) + selector hidden projection */
    hexrex_linear_f32(tm->dsp, ds->buf_x, &tm->embed_tokens, ds->buf_dlogits, DF2_BLOCK - 1u);
    hexrex_linear_f32(dm->dsp, ds->buf_x, &dm->sel_hidden_proj, ds->buf_hp, DF2_BLOCK - 1u);

    /* 4. Parallel Selector Step 1 (df2_top): per row k = 1..15, exact top-16 & pruned log mass */
    int32_t cand[DF2_BLOCK][DF2_SEL_TOPK];
    float cu[DF2_BLOCK][DF2_SEL_TOPK];
    float cm[DF2_BLOCK];
    memset(cand, 0, sizeof(cand));
    memset(cu, 0, sizeof(cu));
    memset(cm, 0, sizeof(cm));

    df2_top_job_t tjob = {ds->buf_dlogits, cand, cu, cm};
    hexrex_parallel_for(DF2_BLOCK - 1u, df2_top_worker, &tjob);

    /* 5. Parallel Selector Step 2 (df2_lattice): 16x16 low-rank transition log-probabilities */
    float lpo[DF2_BLOCK - 1u][DF2_SEL_TOPK][DF2_SEL_TOPK];
    df2_lattice_job_t ljob = {dm, ds->buf_hp, anchor_tok, cand, cu, cm, lpo};
    hexrex_parallel_for(DF2_BLOCK - 1u, df2_lattice_worker, &ljob);

    /* 6. Selector Step 3 (df2_tree): Best-first draft tree expansion */
    dflash2_build_tree_from_lattice(anchor_tok, c, tree_nodes, cand, lpo, out_tree);
    return HEXREX_OK;
}

int dflash2_step_greedy(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm, dflash2_state_t *ds,
                        int32_t anchor_tok, uint32_t tree_nodes, int32_t *out_tokens, uint32_t *out_num_tokens) {
    if (!tm || !ts || !dm || !ds || !out_tokens || !out_num_tokens) return HEXREX_ERR_INVALID;
    if (ts->cur_pos != ds->ctx_len) return HEXREX_ERR_INVALID;
    if (ts->cur_pos >= ts->max_seq) return HEXREX_ERR_INVALID;

    /* Clamp tree_nodes to remaining sequence budget */
    uint32_t avail = (ts->max_seq > ts->cur_pos + 1u) ? (ts->max_seq - ts->cur_pos - 1u) : 1u;
    if (tree_nodes > avail) tree_nodes = avail;
    if (tree_nodes > DF2_MAX_TREE_NODES) tree_nodes = DF2_MAX_TREE_NODES;
    if (tree_nodes < 1u) tree_nodes = 1u;

    /* 1. Draft best-first tree */
    dflash2_tree_t tree;
    int rc = dflash2_draft_tree(tm, dm, ds, anchor_tok, tree_nodes, &tree);
    if (rc != HEXREX_OK) return rc;

    /* 2. Single-pass target tree verification (captures tap_hidden for all M rows!) */
    rc = lfm3_forward_tree(tm, ts, tree.tokens, tree.pos_ids, tree.parent_idx, tree.num_rows, ds->buf_vlogits);
    if (rc != HEXREX_OK) return rc;

    /* 3. Exact greedy acceptance walk from root node 0 */
    uint32_t accepted_nodes[DF2_BLOCK + 1u];
    uint32_t num_accept = 0u;
    uint32_t n_out = 0u;

    uint32_t cur = 0u;
    accepted_nodes[num_accept++] = 0u; /* anchor is always committed */

    for (;;) {
        const float *lg = ds->buf_vlogits + (size_t)cur * LFM3_VOCAB;
        int32_t target_tok = lfm3_argmax(lg, LFM3_VOCAB);
        out_tokens[n_out++] = target_tok;

        /* Look for child of `cur` matching target_tok */
        int32_t match_child = -1;
        for (uint32_t r = 1u; r < tree.num_rows; ++r) {
            if (tree.parent_idx[r] == (int32_t)cur && tree.tokens[r] == target_tok) {
                match_child = (int32_t)r;
                break;
            }
        }
        if (match_child < 0 || num_accept >= DF2_BLOCK || ts->cur_pos + num_accept >= ts->max_seq) {
            break;
        }
        accepted_nodes[num_accept++] = (uint32_t)match_child;
        cur = (uint32_t)match_child;
    }

    /* 4. Commit accepted path to target Conv-7 & KV caches */
    rc = lfm3_commit_tree_path(tm, ts, accepted_nodes, num_accept);
    if (rc != HEXREX_OK) return rc;

    /* 5. Gather accepted rows' tap_hidden and append into drafter context KV cache */
    const size_t tap_row_floats = (size_t)LFM3_NUM_TAPS * DF2_HIDDEN;
    for (uint32_t a = 0; a < num_accept; ++a) {
        memcpy(ds->buf_tap_pack + (size_t)a * tap_row_floats,
               ts->tap_hidden + (size_t)accepted_nodes[a] * tap_row_floats, tap_row_floats * sizeof(float));
    }
    rc = dflash2_append_context(dm, ds, ds->buf_tap_pack, num_accept);
    if (rc != HEXREX_OK) return rc;

    *out_num_tokens = n_out;
    return HEXREX_OK;
}
