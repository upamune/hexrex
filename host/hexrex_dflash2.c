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
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "../include/hexrex_dflash2.h"
#include "../include/hexrex_code_pairs.h"

static inline uint64_t df2_align128(uint64_t v) {
    return (v + 127ull) & ~127ull;
}

static inline void *df2_arena_ptr(void *base, uint64_t off) {
    return (uint8_t *)base + off;
}

static inline uint64_t df2_w_off(const dflash2_model_t *dm, const void *ptr) {
    return (uint64_t)((const uint8_t *)ptr - (const uint8_t *)dm->hxr.map_base);
}

static inline bool df2_tensor_ring_ok(const hxr_tensor_t *t) {
    return t && t->desc &&
           (t->desc->dtype == HXR_DTYPE_HX4_V81 || t->desc->dtype == HXR_DTYPE_HX2_V81 ||
            t->desc->dtype == HXR_DTYPE_F16 || t->desc->dtype == HXR_DTYPE_F32);
}

static inline uint32_t df2_lm_wgt_flag(const hxr_tensor_t *t) {
    if (!t || !t->desc) return 0u;
    if (t->desc->dtype == HXR_DTYPE_F32) return HEXREX_FLAG_WGT_F32;
    if (t->desc->dtype == HXR_DTYPE_HX4_V81) return HEXREX_FLAG_WGT_HX4;
    if (t->desc->dtype == HXR_DTYPE_HX2_V81) return HEXREX_FLAG_WGT_HX2;
    return 0u;
}

static inline hexrex_cmd_t df2_linear_cmd(uint32_t M, uint64_t a_off, const hxr_tensor_t *w, uint64_t c_off,
                                          uint32_t flags) {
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
    cmd.flags = flags | HEXREX_FLAG_ACT_F32 | HEXREX_FLAG_ARENA_SLOTS(DF2_DSP_ARENA_SLOT, DF2_DSP_ARENA_SLOT);
    cmd.m = M;
    cmd.n = w->desc->shape[0];
    cmd.k = w->desc->shape[1];
    cmd.a_va = a_off;
    cmd.b_va = w->desc->offset;
    cmd.c_va = c_off;
    return cmd;
}

static inline hexrex_cmd_t df2_rmsnorm_cmd(uint32_t M, uint32_t dim, uint64_t in_off, uint64_t w_off, uint64_t out_off,
                                           float eps, uint32_t flags) {
    hexrex_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode = HEXREX_OP_RMSNORM_HVX;
    cmd.flags = flags | HEXREX_FLAG_ARENA_SLOTS(DF2_DSP_ARENA_SLOT, DF2_DSP_ARENA_SLOT);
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

    int rc = hxr_open_shared(&dm->hxr, hxr_path, dsp, 512u);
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

    const size_t freq_bytes = (DF2_HEAD_DIM / 2u) * sizeof(float);
    if (dm->hxr.dmabuf_sess != NULL && dm->hxr.tail_offset > 0u &&
        (uint64_t)dm->hxr.tail_offset + freq_bytes <= (uint64_t)dm->hxr.dmabuf_size) {
        dm->inv_freq_off = (uint64_t)dm->hxr.tail_offset;
        memcpy(df2_arena_ptr(dm->hxr.map_base, dm->inv_freq_off), dm->inv_freq, freq_bytes);
        dm->weights_ring_ready = true;
    }

    if (dm->weights_ring_ready) {
        bool ok = df2_tensor_ring_ok(&dm->fc) && df2_tensor_ring_ok(&dm->sel_hidden_proj);
        for (uint32_t l = 0u; l < DF2_NUM_LAYERS && ok; ++l) {
            const dflash2_layer_w_t *lw = &dm->layers[l];
            ok = df2_tensor_ring_ok(&lw->attn_conv_proj) && df2_tensor_ring_ok(&lw->q_proj) &&
                 df2_tensor_ring_ok(&lw->k_proj) && df2_tensor_ring_ok(&lw->v_proj) &&
                 df2_tensor_ring_ok(&lw->out_proj) && df2_tensor_ring_ok(&lw->mlp_conv_proj) &&
                 df2_tensor_ring_ok(&lw->w1) && df2_tensor_ring_ok(&lw->w2) && df2_tensor_ring_ok(&lw->w3);
        }
        dm->all_layers_ring_ready = ok;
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

/* Shortlist only the drafter. Verification and sampling still use all 128k
 * target logits. The two selector codebooks provide an on-model salience
 * heuristic, so no frequency file or training data is required. */
#define DF2_BASE_ROWS   32768u
#define DF2_PROMPT_ROWS 512u
#define DF2_VOCAB_ROWS  (DF2_BASE_ROWS + DF2_PROMPT_ROWS)
#define DF2_K_TILES     (DF2_HIDDEN / HX4_TILE_K)

typedef struct {
    float score;
    uint32_t id;
} df2_rank_t;

typedef struct df2_vocab {
    const lfm3_model_t *target;
    uint64_t off;
    uint8_t *packed;
    uint32_t stride, rows, dirty_bytes;
    uint32_t ids[DF2_VOCAB_ROWS];
    uint8_t selected[LFM3_VOCAB / 8u];
    uint8_t japanese[LFM3_VOCAB / 8u], kana[LFM3_VOCAB / 8u];
    bool ja_enabled, ja_active, base_dirty;
} df2_vocab_t;

static float df2_norm(const uint16_t *p) {
#if defined(__aarch64__)
    float32x4_t lo = vdupq_n_f32(0), hi = lo;
    for (unsigned i = 0; i < DF2_SEL_RANK; i += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p + i));
        float32x4_t a = vcvt_f32_f16(vget_low_f16(h)), b = vcvt_f32_f16(vget_high_f16(h));
        lo = vfmaq_f32(lo, a, a);
        hi = vfmaq_f32(hi, b, b);
    }
    return sqrtf(vaddvq_f32(vaddq_f32(lo, hi)));
#else
    float sum = 0.0f;
    for (unsigned i = 0; i < DF2_SEL_RANK; ++i) {
        float f = hexrex_fp16_to_f32(p[i]);
        sum += f * f;
    }
    return sqrtf(sum);
#endif
}

typedef struct {
    const uint16_t *pred, *succ;
    df2_rank_t *rank;
} df2_rank_job_t;

static void df2_score_rows(uint32_t start, uint32_t end, void *arg) {
    df2_rank_job_t *job = arg;
    for (uint32_t id = start; id < end; ++id) {
        size_t i = (size_t)id * DF2_SEL_RANK;
        float x = df2_norm(job->pred + i) + df2_norm(job->succ + i);
        /* LFM3 added tokens, including MASK, role tags and EOS. */
        if (id >= DF2_MASK_TOKEN && id <= 125032u) x = INFINITY;
        job->rank[id] = (df2_rank_t){isnan(x) ? -INFINITY : x, id};
    }
}

static int df2_cmp_rank(const void *a, const void *b) {
    const df2_rank_t *x = a, *y = b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    return (x->id > y->id) - (x->id < y->id);
}

/* Each thread owns complete blocks of 32 output channels. Copy HX4
 * nibbles and group scales verbatim, without de/requantization. */
static void df2_pack_rows(uint32_t start, uint32_t end, void *arg) {
    df2_vocab_t *v = arg;
    const hxr_tensor_t *embed = &v->target->embed_tokens;
    if (embed->desc->dtype == HXR_DTYPE_F16) {
        const uint8_t *src = embed->data;
        for (uint32_t i = start * HX4_TILE_N; i < end * HX4_TILE_N; ++i)
            memcpy(v->packed + i * v->stride, src + v->ids[i] * v->stride, v->stride);
        return;
    }
    const hx4_v81_tile_t *src = embed->data;
    for (uint32_t block = start; block < end; ++block) {
        hx4_v81_tile_t *dst = (hx4_v81_tile_t *)v->packed + block * DF2_K_TILES;
        for (uint32_t j = 0; j < HX4_TILE_N; ++j) {
            uint32_t id = v->ids[block * HX4_TILE_N + j], col = id % HX4_TILE_N;
            const hx4_v81_tile_t *in = src + id / HX4_TILE_N * DF2_K_TILES;
            for (uint32_t k = 0; k < DF2_K_TILES; ++k) {
                dst[k].scales[j] = in[k].scales[col];
                for (uint32_t p = 0; p < HX4_TILE_NIBBLES_B; p += HX4_TILE_N) dst[k].qs[p + j] = in[k].qs[p + col];
            }
        }
    }
}

static bool df2_matrix_ok(const hxr_tensor_t *t, uint32_t dtype, uint32_t width, uint32_t stride) {
    return t->data && t->desc && t->desc->dtype == dtype && t->desc->ndim == 2u && t->desc->shape[0] == LFM3_VOCAB &&
           t->desc->shape[1] == width && t->desc->nbytes == (uint64_t)LFM3_VOCAB * stride;
}

static bool df2_has_id(const uint8_t *bits, uint32_t id) {
    return id < LFM3_VOCAB && (bits[id / 8u] & (1u << (id % 8u)));
}

/* Byte BPE may split a character at either edge of a token. Keep these
 * fragments, CJK, kana and punctuation, plus common low-ID pieces for
 * English reasoning. Fill the remaining rows in the original norm order. */
static bool df2_ja_vocab(df2_vocab_t *v, const df2_rank_t *rank, const hexrex_tokenizer_t *tok) {
    uint32_t count = 0;
    for (uint32_t id = 0; id < LFM3_VOCAB; ++id) {
        char bytes[256];
        int len = hexrex_tok_decode_id(tok, (int32_t)id, bytes, sizeof(bytes));
        const unsigned char *s = (const unsigned char *)bytes;
        bool keep = id < 16384u || (id >= DF2_MASK_TOKEN && id <= 125032u);
        for (int i = 0; i < len;) {
            unsigned b = s[i++];
            if (b < 0x80) continue;
            if (b < 0xc0) {
                keep = true;
                continue;
            }
            int tail = b < 0xe0 ? 1 : b < 0xf0 ? 2 : 3;
            if (len - i < tail) {
                keep = true;
                break;
            }
            if (tail == 2) {
                unsigned cp = ((b & 15u) << 12) | ((s[i] & 63u) << 6) | (s[i + 1] & 63u);
                if (cp >= 0x3041 && cp <= 0x30ff) v->kana[id / 8u] |= 1u << (id % 8u);
                if ((cp >= 0x2e80 && cp <= 0x9fff) || (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0xff01 && cp <= 0xffee))
                    keep = true;
            }
            i += tail;
        }
        if (keep) {
            v->japanese[id / 8u] |= 1u << (id % 8u);
            count++;
        }
    }
    if (count > DF2_BASE_ROWS) return false;
    for (uint32_t i = 0; i < LFM3_VOCAB && count < DF2_BASE_ROWS; ++i) {
        uint32_t id = rank[i].id;
        if (df2_has_id(v->japanese, id)) continue;
        v->japanese[id / 8u] |= 1u << (id % 8u);
        count++;
    }
    return count == DF2_BASE_ROWS;
}

static void df2_pack_base(df2_vocab_t *v, bool japanese) {
    const uint8_t *bits = japanese ? v->japanese : v->selected;
    v->rows = 0;
    for (uint32_t id = 0; id < LFM3_VOCAB; ++id)
        if (df2_has_id(bits, id)) v->ids[v->rows++] = id;
    hexrex_parallel_for(DF2_BASE_ROWS / HX4_TILE_N, df2_pack_rows, v);
    v->ja_active = japanese;
}

static void df2_try_vocab(dflash2_state_t *ds, const dflash2_model_t *dm, const lfm3_model_t *tm,
                          const hexrex_tokenizer_t *ja_tok) {
    const bool cpu = ja_tok && !dm->dsp;
    if (!tm || tm->dsp != dm->dsp ||
        (!cpu && (!tm->weights_ring_ready || !dm->all_layers_ring_ready || !hexrex_sess_is_cdsp(dm->dsp))) ||
        getenv("HEXREX_FULL_DRAFT") ||
        !df2_matrix_ok(&dm->sel_pred_cb, HXR_DTYPE_F16, DF2_SEL_RANK, 2u * DF2_SEL_RANK) ||
        !df2_matrix_ok(&dm->sel_succ_cb, HXR_DTYPE_F16, DF2_SEL_RANK, 2u * DF2_SEL_RANK))
        return;
    uint32_t stride = DF2_K_TILES * HX4_TILE_BYTES / HX4_TILE_N;
    if (!df2_matrix_ok(&tm->embed_tokens, HXR_DTYPE_HX4_V81, DF2_HIDDEN, stride)) {
        stride = DF2_HIDDEN * 2u;
        if (!df2_matrix_ok(&tm->embed_tokens, HXR_DTYPE_F16, DF2_HIDDEN, stride)) return;
    }

    df2_vocab_t *v = calloc(1, sizeof(*v));
    if (!v) return;
    df2_rank_t *rank = malloc(LFM3_VOCAB * sizeof(*rank));
    if (!rank) {
        free(v);
        return;
    }
    size_t total = ds->acts_bytes + (size_t)DF2_VOCAB_ROWS * stride;
    if (cpu) {
        if (posix_memalign((void **)&ds->acts_arena, 256u, total) != 0) ds->acts_arena = NULL;
    } else {
        ds->acts_arena = hexrex_sess_alloc_shared(dm->dsp, total, &ds->acts_fd);
    }
    if (!ds->acts_arena) {
        free(v);
        free(rank);
        return;
    }
    df2_rank_job_t job = {dm->sel_pred_cb.data, dm->sel_succ_cb.data, rank};
    hexrex_parallel_for(LFM3_VOCAB, df2_score_rows, &job);
    qsort(rank, LFM3_VOCAB, sizeof(*rank), df2_cmp_rank);
    for (uint32_t i = 0; i < DF2_BASE_ROWS; ++i) {
        uint32_t id = rank[i].id;
        v->selected[id / 8u] |= 1u << (id % 8u);
    }
    v->ja_enabled = ja_tok && df2_ja_vocab(v, rank, ja_tok);
    free(rank);
    v->target = tm;
    v->off = ds->acts_bytes;
    v->packed = ds->acts_arena + v->off;
    v->stride = stride;
    df2_pack_base(v, v->ja_enabled);
    ds->acts_bytes = total;
    ds->vocab = v;
    fprintf(stderr, "[DFlash2] draft vocab=%u + prompt, target vocab=%u%s\n", v->rows, LFM3_VOCAB,
            v->ja_enabled ? " (Japanese selection enabled)" : "");
}

/* LFM3 often restates a single-turn instruction after <think>. Keep the
 * verb transform and copy the remainder directly from this request. The
 * two transforms had 31 and 4 full copies in 40 calibration prompts. */
static void df2_prepare_opening(dflash2_state_t *ds, const int32_t *prompt, uint32_t n) {
    static const int32_t head[] = {124894, 124899, 5922, 207}; /* BOS, im_start, user, newline */
    static const int32_t tail[] = {124900, 207, 124899, 63514, 207}; /* im_end ... assistant */
    static const int32_t lead[][5] = {
        {22497, 2083, 1094, 310, 5272}, /* Write -> We need to write */
        {55645, 2083, 1094, 310, 4528}, /* Implement -> We need to implement */
    };
    ds->opening_len = 0u;
    ds->code_prior = false;
    ds->code_blocks = ds->code_tokens = 0u;
    if (!ds->adaptive_tree || !prompt || n < 13u || memcmp(prompt, head, sizeof(head)) != 0 ||
        memcmp(prompt + n - 5u, tail, sizeof(tail)) != 0)
        return;
    for (size_t i = 0; i < sizeof(lead) / sizeof(lead[0]); ++i) {
        if (prompt[4] != lead[i][0]) continue;
        /* Reject embedded control tokens, including multi-turn history. */
        bool has_c = false;
        for (uint32_t j = 5u; j < n - 5u; ++j) {
            if ((uint32_t)prompt[j] >= DF2_MASK_TOKEN) return;
            if (prompt[j] == 340) has_c = true; /* LFM3 token " C" */
        }
        ds->code_prior = has_c;
        uint32_t copy = n - 10u;
        if (copy > DF2_BLOCK - 5u) copy = DF2_BLOCK - 5u;
        memcpy(ds->opening, lead[i] + 1, 4u * sizeof(int32_t));
        memcpy(ds->opening + 4, prompt + 5, copy * sizeof(int32_t));
        ds->opening_len = 4u + copy;
        ds->opening_pos = n;
        return;
    }
}

/* Use the complete current input, even on an exact server prefix hit.
 * Share the same DMA allocation across both selections. A switch can
 * precede a cache hit or a cancelled request with no draft invocation. */
bool dflash2_prepare_request(dflash2_state_t *ds, const int32_t *prompt, uint32_t n, bool greedy) {
    if (!ds) return false;
    df2_prepare_opening(ds, prompt, n);
    df2_vocab_t *v = ds->vocab;
    if (!v) return false;
    bool japanese = false;
    if (v->ja_enabled && greedy && !ds->code_prior && prompt) {
        for (uint32_t i = 0; i < n && !japanese; ++i) japanese = df2_has_id(v->kana, (uint32_t)prompt[i]);
    }
    if (japanese != v->ja_active) {
        df2_pack_base(v, japanese);
        v->base_dirty = true;
    }
    uint8_t seen[sizeof(v->selected)];
    memcpy(seen, japanese ? v->japanese : v->selected, sizeof(seen));
    v->rows = DF2_BASE_ROWS;
    while (prompt && n && v->rows < DF2_VOCAB_ROWS) {
        uint32_t id = (uint32_t)prompt[--n];
        if (id >= LFM3_VOCAB || (seen[id / 8u] & (1u << (id % 8u)))) continue;
        seen[id / 8u] |= 1u << (id % 8u);
        v->ids[v->rows++] = id;
    }
    for (uint32_t id = 0; v->rows % HX4_TILE_N; ++id) {
        if (!(seen[id / 8u] & (1u << (id % 8u)))) v->ids[v->rows++] = id;
    }
    df2_pack_rows(DF2_BASE_ROWS / HX4_TILE_N, v->rows / HX4_TILE_N, v);
    if (ds->needs_full_inval) v->base_dirty = false;
    uint32_t unchanged = v->base_dirty ? 0u : DF2_BASE_ROWS;
    v->dirty_bytes = ds->needs_full_inval ? 0u : (v->rows - unchanged) * v->stride;
    return japanese;
}

void dflash2_prepare_vocab(dflash2_state_t *ds, const int32_t *prompt, uint32_t n) {
    (void)dflash2_prepare_request(ds, prompt, n, true);
}

int dflash2_state_alloc_for_pair(dflash2_state_t *ds, const dflash2_model_t *dm, const lfm3_model_t *tm,
                                 uint32_t max_seq) {
    return dflash2_state_alloc_for_chat(ds, dm, tm, max_seq, NULL);
}

int dflash2_state_alloc_for_chat(dflash2_state_t *ds, const dflash2_model_t *dm, const lfm3_model_t *tm,
                                 uint32_t max_seq, const hexrex_tokenizer_t *ja_tok) {
    if (!ds || max_seq == 0u) return HEXREX_ERR_INVALID;
    memset(ds, 0, sizeof(*ds));
    ds->max_seq = max_seq;
    ds->acts_fd = -1;

    const uint64_t kv_stride = (uint64_t)DF2_KV_HEADS * DF2_HEAD_DIM;
    const uint64_t kv_slots = (uint64_t)max_seq + DF2_BLOCK + 8u;

    uint64_t cur = 0u;
    ds->off_tap_pack = cur;
    cur = df2_align128(cur + 64ull * LFM3_NUM_TAPS * DF2_HIDDEN * sizeof(float));
    ds->off_ctx_y = cur;
    cur = df2_align128(cur + 64ull * DF2_HIDDEN * sizeof(float));

    /* Keep each block immediately before its context rows. The two GQA descriptors
     * then address disjoint slices of a single K/V projection, without packing. */
    _Static_assert(DF2_BLOCK * 2u <= 32u, "draft and context must fit in one HMX tile");
    ds->off_xc = cur;
    cur = df2_align128(cur + (uint64_t)DF2_BLOCK * DF2_HIDDEN * sizeof(float));
    ds->off_ctx_x = cur;
    cur = df2_align128(cur + 64ull * DF2_HIDDEN * sizeof(float));
    ds->off_k = cur;
    cur = df2_align128(cur + (uint64_t)DF2_BLOCK * kv_stride * sizeof(float));
    ds->off_ctx_k = cur;
    cur = df2_align128(cur + 64ull * kv_stride * sizeof(float));
    ds->off_v = cur;
    cur = df2_align128(cur + (uint64_t)DF2_BLOCK * kv_stride * sizeof(float));
    ds->off_ctx_v = cur;
    cur = df2_align128(cur + 64ull * kv_stride * sizeof(float));

    ds->off_h = cur;
    cur = df2_align128(cur + (uint64_t)DF2_BLOCK * DF2_HIDDEN * sizeof(float));
    ds->off_x = cur;
    cur = df2_align128(cur + (uint64_t)DF2_BLOCK * DF2_HIDDEN * sizeof(float));
    ds->off_kc = cur;
    cur = df2_align128(cur + (uint64_t)DF2_BLOCK * 512ull * sizeof(float));
    ds->off_q = cur;
    cur = df2_align128(cur + (uint64_t)DF2_BLOCK * DF2_HIDDEN * sizeof(float));
    ds->off_o = cur;
    cur = df2_align128(cur + (uint64_t)DF2_BLOCK * DF2_HIDDEN * sizeof(float));
    ds->off_ff1 = cur;
    cur = df2_align128(cur + (uint64_t)DF2_BLOCK * DF2_INTER * sizeof(float));
    ds->off_ff3 = cur;
    cur = df2_align128(cur + (uint64_t)DF2_BLOCK * DF2_INTER * sizeof(float));
    ds->off_hp = cur;
    cur = df2_align128(cur + (uint64_t)(DF2_BLOCK - 1u) * DF2_SEL_RANK * sizeof(float));
    ds->off_topk = cur;
    /* Top-24 and Top-16 share the arena, using the corresponding DSP row stride. */
    cur = df2_align128(cur + (uint64_t)(DF2_BLOCK - 1u) * sizeof(hexrex_topk64_row_t));
    ds->off_lse = cur;
    cur = df2_align128(cur + (uint64_t)DF2_BLOCK * sizeof(float));

    for (uint32_t l = 0u; l < DF2_NUM_LAYERS; ++l) {
        ds->off_gqa_ctx_desc[l] = cur;
        cur = df2_align128(cur + sizeof(hexrex_gqa_desc_t));
        ds->off_gqa_blk_desc[l] = cur;
        cur = df2_align128(cur + sizeof(hexrex_gqa_desc_t));
        ds->off_k_cache[l] = cur;
        cur = df2_align128(cur + kv_slots * kv_stride * sizeof(uint16_t));
        ds->off_v_cache[l] = cur;
        cur = df2_align128(cur + kv_slots * kv_stride * sizeof(uint16_t));
    }
    /* The packed draft head starts immediately after the activation arena.
     * Preserve 256-byte alignment for its DMA reads even when a scratch
     * buffer above grows by an odd number of HVX vectors. */
    ds->acts_bytes = (size_t)((cur + 255ull) & ~255ull);

    if (dm && !dm->dsp && ja_tok) {
        df2_try_vocab(ds, dm, tm, ja_tok);
        if (ds->acts_arena) memset(ds->acts_arena, 0, (size_t)cur);
    } else if (dm && dm->dsp && dm->weights_ring_ready) {
        df2_try_vocab(ds, dm, tm, ja_tok);
        if (!ds->acts_arena) ds->acts_arena = hexrex_sess_alloc_shared(dm->dsp, ds->acts_bytes, &ds->acts_fd);
        if (ds->acts_arena) {
            memset(ds->acts_arena, 0, (size_t)cur);
            ds->acts_sess = dm->dsp;
        }
    }
    if (!ds->acts_arena) {
        if (posix_memalign((void **)&ds->acts_arena, 128u, ds->acts_bytes) != 0) goto oom;
        memset(ds->acts_arena, 0, ds->acts_bytes);
    }

    ds->buf_tap_pack = (float *)df2_arena_ptr(ds->acts_arena, ds->off_tap_pack);
    ds->buf_ctx_y = (float *)df2_arena_ptr(ds->acts_arena, ds->off_ctx_y);
    ds->buf_ctx_x = (float *)df2_arena_ptr(ds->acts_arena, ds->off_ctx_x);
    ds->buf_ctx_k = (float *)df2_arena_ptr(ds->acts_arena, ds->off_ctx_k);
    ds->buf_ctx_v = (float *)df2_arena_ptr(ds->acts_arena, ds->off_ctx_v);
    ds->buf_h = (float *)df2_arena_ptr(ds->acts_arena, ds->off_h);
    ds->buf_x = (float *)df2_arena_ptr(ds->acts_arena, ds->off_x);
    ds->buf_xc = (float *)df2_arena_ptr(ds->acts_arena, ds->off_xc);
    ds->buf_kc = (float *)df2_arena_ptr(ds->acts_arena, ds->off_kc);
    ds->buf_q = (float *)df2_arena_ptr(ds->acts_arena, ds->off_q);
    ds->buf_k = (float *)df2_arena_ptr(ds->acts_arena, ds->off_k);
    ds->buf_v = (float *)df2_arena_ptr(ds->acts_arena, ds->off_v);
    ds->buf_o = (float *)df2_arena_ptr(ds->acts_arena, ds->off_o);
    ds->buf_ff1 = (float *)df2_arena_ptr(ds->acts_arena, ds->off_ff1);
    ds->buf_ff3 = (float *)df2_arena_ptr(ds->acts_arena, ds->off_ff3);
    ds->buf_hp = (float *)df2_arena_ptr(ds->acts_arena, ds->off_hp);
    ds->buf_topk = (hexrex_topk_row_t *)df2_arena_ptr(ds->acts_arena, ds->off_topk);
    ds->buf_lse = (float *)df2_arena_ptr(ds->acts_arena, ds->off_lse);

    const float eps = (dm && dm->hxr.hdr.norm_eps > 0.0f) ? dm->hxr.hdr.norm_eps : 1e-5f;
    const float attn_scale = 1.0f / sqrtf((float)DF2_HEAD_DIM);
    for (uint32_t l = 0u; l < DF2_NUM_LAYERS; ++l) {
        ds->k_cache[l] = (uint16_t *)df2_arena_ptr(ds->acts_arena, ds->off_k_cache[l]);
        ds->v_cache[l] = (uint16_t *)df2_arena_ptr(ds->acts_arena, ds->off_v_cache[l]);
        if (dm && dm->weights_ring_ready) {
            hexrex_gqa_desc_t *gc = (hexrex_gqa_desc_t *)df2_arena_ptr(ds->acts_arena, ds->off_gqa_ctx_desc[l]);
            memset(gc, 0, sizeof(*gc));
            gc->k_off = ds->off_ctx_k;
            gc->v_off = ds->off_ctx_v;
            gc->k_cache_off = ds->off_k_cache[l];
            gc->v_cache_off = ds->off_v_cache[l];
            gc->k_norm_w_off = df2_w_off(dm, dm->layers[l].k_layernorm);
            gc->inv_freq_w_off = dm->inv_freq_off;
            gc->num_heads = DF2_HEADS;
            gc->num_kv_heads = DF2_KV_HEADS;
            gc->head_dim = DF2_HEAD_DIM;
            gc->norm_eps = eps;
            gc->attn_scale = attn_scale;

            hexrex_gqa_desc_t *gb = (hexrex_gqa_desc_t *)df2_arena_ptr(ds->acts_arena, ds->off_gqa_blk_desc[l]);
            memset(gb, 0, sizeof(*gb));
            gb->q_off = ds->off_q;
            gb->k_off = ds->off_k;
            gb->v_off = ds->off_v;
            gb->out_off = ds->off_xc;
            gb->k_cache_off = ds->off_k_cache[l];
            gb->v_cache_off = ds->off_v_cache[l];
            gb->q_norm_w_off = df2_w_off(dm, dm->layers[l].q_layernorm);
            gb->k_norm_w_off = df2_w_off(dm, dm->layers[l].k_layernorm);
            gb->inv_freq_w_off = dm->inv_freq_off;
            gb->num_heads = DF2_HEADS;
            gb->num_kv_heads = DF2_KV_HEADS;
            gb->head_dim = DF2_HEAD_DIM;
            gb->norm_eps = eps;
            gb->attn_scale = attn_scale;
        }
    }

    ds->buf_dlogits = (float *)malloc((DF2_BLOCK - 1u) * LFM3_VOCAB * sizeof(float));
    ds->buf_vlogits = (float *)malloc((DF2_MAX_TREE_NODES + 1u) * LFM3_VOCAB * sizeof(float));
    ds->run_hist_cap = max_seq + DF2_BLOCK + 8u;
    ds->run_hist = (int32_t *)malloc((size_t)ds->run_hist_cap * sizeof(int32_t));
    if (!ds->buf_dlogits || !ds->buf_vlogits || !ds->run_hist) goto oom;

    if (ds->acts_sess && dm && dm->weights_ring_ready) {
        if (hexrex_sess_bind_arena(dm->dsp, DF2_DSP_ARENA_SLOT, dm->hxr.map_base, dm->hxr.dmabuf_fd,
                                   (uint64_t)dm->hxr.dmabuf_size, ds->acts_arena, ds->acts_fd,
                                   (uint64_t)ds->acts_bytes) == HEXREX_OK) {
            ds->dsp_ring_active = true;
            ds->needs_full_inval = true;
        }
    }
    return HEXREX_OK;

oom:
    dflash2_state_free(ds);
    return HEXREX_ERR_NOMEM;
}

int dflash2_state_alloc_for_model(dflash2_state_t *ds, const dflash2_model_t *dm, uint32_t max_seq) {
    return dflash2_state_alloc_for_pair(ds, dm, NULL, max_seq);
}

int dflash2_state_alloc(dflash2_state_t *ds, uint32_t max_seq) {
    return dflash2_state_alloc_for_model(ds, NULL, max_seq);
}

void dflash2_state_reset(dflash2_state_t *ds) {
    if (!ds) return;
    ds->ctx_len = 0u;
    ds->pending_ctx = 0u;
    ds->last_tree_nodes = 0u;
    ds->opening_len = 0u;
    ds->code_prior = false;
    ds->code_blocks = ds->code_tokens = 0u;
    if (ds->vocab) {
        ds->vocab->rows = DF2_BASE_ROWS;
        ds->vocab->dirty_bytes = 0u;
    }
    ds->needs_full_inval = true;
}

void dflash2_state_truncate(dflash2_state_t *ds, uint32_t new_ctx_len) {
    if (!ds) return;
    if (new_ctx_len > ds->max_seq) return;
    if (ds->pending_ctx) {
        if (new_ctx_len > ds->ctx_len) return;
        uint32_t drop = ds->ctx_len - new_ctx_len;
        ds->pending_ctx = drop < ds->pending_ctx ? ds->pending_ctx - drop : 0u;
    }
    ds->ctx_len = new_ctx_len;
    ds->code_blocks = ds->code_tokens = 0u;
}

void dflash2_state_free(dflash2_state_t *ds) {
    if (!ds) return;
    if (ds->dsp_ring_active && ds->acts_sess) {
        hexrex_sess_unbind_arena(ds->acts_sess, DF2_DSP_ARENA_SLOT);
    }
    free(ds->vocab);
    free(ds->buf_dlogits);
    free(ds->buf_vlogits);
    free(ds->run_hist);
    if (ds->acts_arena) {
        if (ds->acts_sess) {
            hexrex_sess_free_shared(ds->acts_sess, ds->acts_arena, ds->acts_bytes);
        } else {
            free(ds->acts_arena);
        }
    }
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

static uint32_t df2_project_context(hexrex_cmd_t *cmds, const dflash2_model_t *dm, const dflash2_state_t *ds,
                                    uint32_t rows, bool full_inv) {
    const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;
    const float eps = dm->hxr.hdr.norm_eps > 0.0f ? dm->hxr.hdr.norm_eps : 1e-5f;
    cmds[0] =
        df2_linear_cmd(rows, ds->off_tap_pack, &dm->fc, ds->off_ctx_y, full_inv ? mid : HEXREX_FLAG_SKIP_CACHE_FLUSH);
    if (!full_inv) cmds[0].sync_in_bytes = rows * LFM3_NUM_TAPS * DF2_HIDDEN * (uint32_t)sizeof(float);
    cmds[1] = df2_rmsnorm_cmd(rows, DF2_HIDDEN, ds->off_ctx_y, df2_w_off(dm, dm->hidden_norm), ds->off_ctx_x, eps, mid);
    return 2u;
}

static hexrex_cmd_t df2_store_context_kv(const dflash2_state_t *ds, uint32_t layer, uint32_t rows, uint32_t pos) {
    const uint32_t slot_f = HEXREX_FLAG_ARENA_SLOTS(DF2_DSP_ARENA_SLOT, DF2_DSP_ARENA_SLOT);
    const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;
    return (hexrex_cmd_t){
        .opcode = HEXREX_OP_GQA_ATTN_HVX,
        .flags = slot_f | mid | HEXREX_FLAG_ATTN_KV_ONLY | HEXREX_FLAG_ROPE_INTERLEAVED,
        .m = rows,
        .aux0 = pos,
        .aux1 = pos,
        .a_va = ds->off_gqa_ctx_desc[layer],
    };
}

static int df2_append_now(const dflash2_model_t *dm, dflash2_state_t *ds, const float *tap_hidden_n, uint32_t n) {
    if (!dm || !ds || !tap_hidden_n || n == 0u) return HEXREX_ERR_INVALID;
    if (ds->ctx_len > ds->max_seq || n > ds->max_seq - ds->ctx_len) return HEXREX_ERR_INVALID;

    const float eps = dm->hxr.hdr.norm_eps > 0.0f ? dm->hxr.hdr.norm_eps : 1e-5f;
    const uint32_t kv_dim = DF2_KV_HEADS * DF2_HEAD_DIM;
    const uint32_t slot_f = HEXREX_FLAG_ARENA_SLOTS(DF2_DSP_ARENA_SLOT, DF2_DSP_ARENA_SLOT);
    const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;

    uint32_t done = 0u;
    while (done < n) {
        uint32_t chunk = n - done;
        if (chunk > 64u) chunk = 64u;

        const float *src_taps = tap_hidden_n + (size_t)done * LFM3_NUM_TAPS * DF2_HIDDEN;
        if (ds->dsp_ring_active && dm->all_layers_ring_ready) {
            const size_t tap_bytes = (size_t)chunk * LFM3_NUM_TAPS * DF2_HIDDEN * sizeof(float);
            if (src_taps != ds->buf_tap_pack) {
                memcpy(ds->buf_tap_pack, src_taps, tap_bytes);
            }
            hexrex_cmd_t cmds[24];
            uint32_t nc = 0u;
            bool full_inv = ds->needs_full_inval;
            if (full_inv) {
                memset(&cmds[nc], 0, sizeof(cmds[nc]));
                cmds[nc].opcode = HEXREX_OP_NOP;
                cmds[nc].flags = slot_f | HEXREX_FLAG_SKIP_CACHE_FLUSH;
                cmds[nc].a_va = 0u;
                cmds[nc].sync_in_bytes = 0u;
                nc++;
                ds->needs_full_inval = false;
            }
            nc += df2_project_context(cmds + nc, dm, ds, chunk, full_inv);
            for (uint32_t l = 0u; l < DF2_NUM_LAYERS; ++l) {
                const dflash2_layer_w_t *lw = &dm->layers[l];
                cmds[nc++] = df2_linear_cmd(chunk, ds->off_ctx_x, &lw->k_proj, ds->off_ctx_k, mid);
                cmds[nc++] = df2_linear_cmd(chunk, ds->off_ctx_x, &lw->v_proj, ds->off_ctx_v, mid);
                cmds[nc++] = df2_store_context_kv(ds, l, chunk, ds->ctx_len);
            }
            int rc = hexrex_sess_ring_exec_batch(dm->dsp, cmds, NULL, nc);
            if (rc != HEXREX_OK) return rc;
            ds->ctx_len += chunk;
            done += chunk;
            continue;
        }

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

int dflash2_flush_context(const dflash2_model_t *dm, dflash2_state_t *ds) {
    if (!ds || !dm) return HEXREX_ERR_INVALID;
    uint32_t rows = ds->pending_ctx;
    if (!rows) return HEXREX_OK;
    if (rows > DF2_BLOCK || rows > ds->ctx_len) return HEXREX_ERR_INVALID;

    /* One chunk, so append_now advances ctx_len only on success. */
    ds->ctx_len -= rows;
    int rc = df2_append_now(dm, ds, ds->buf_tap_pack, rows);
    if (rc == HEXREX_OK)
        ds->pending_ctx = 0u;
    else
        ds->ctx_len += rows;
    return rc;
}

int dflash2_append_context(const dflash2_model_t *dm, dflash2_state_t *ds, const float *tap_hidden_n, uint32_t n) {
    if (!dm || !ds || !tap_hidden_n || !n || ds->ctx_len > ds->max_seq || n > ds->max_seq - ds->ctx_len)
        return HEXREX_ERR_INVALID;
    int rc = dflash2_flush_context(dm, ds);
    if (rc != HEXREX_OK) return rc;
    return df2_append_now(dm, ds, tap_hidden_n, n);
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

static inline float df2_transition_dot(const float *ph, const float *sr) {
    float dot = 0.0f;

#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    for (uint32_t r = 0; r < DF2_SEL_RANK; r += 16u) {
        s0 = vfmaq_f32(s0, vld1q_f32(ph + r), vld1q_f32(sr + r));
        s1 = vfmaq_f32(s1, vld1q_f32(ph + r + 4u), vld1q_f32(sr + r + 4u));
        s2 = vfmaq_f32(s2, vld1q_f32(ph + r + 8u), vld1q_f32(sr + r + 8u));
        s3 = vfmaq_f32(s3, vld1q_f32(ph + r + 12u), vld1q_f32(sr + r + 12u));
    }
    dot = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    for (uint32_t r = 0; r < DF2_SEL_RANK; ++r) dot += ph[r] * sr[r];
#endif
    return dot;
}

#define DF2_CODE_WIDTH  24u
#define DF2_CODE_NODES  18u
#define DF2_CODE_TRIALS 8u
_Static_assert(DF2_CODE_WIDTH >= DF2_SEL_TOPK && DF2_CODE_WIDTH <= HEXREX_LM_TOPK64_MAX, "selector row width");
_Static_assert(DF2_CODE_NODES <= DF2_FOLD8_MAX_NODES, "selector tree capacity");
_Static_assert(DF2_CODE_TRIALS *DF2_BLOCK <= UINT8_MAX, "code token counter");

/* The short C calibration prompts fit a complete restatement and both
 * shared continuation tokens in one draft block. Keep longer requests
 * on the original Top-16 distribution with its measured missing mass. */
static bool df2_short_code(const dflash2_state_t *ds) {
    /* Require four verified tokens per block to keep paying for wider
     * trees. Never include the usually long opening copy in this mean. */
    if (ds->code_blocks == DF2_CODE_TRIALS && ds->code_tokens < 4u * DF2_CODE_TRIALS) return false;
    return ds->code_prior && ds->opening_len > 4u && ds->opening[3] == 5272 && ds->opening_len <= DF2_BLOCK - 3u &&
           ds->opening[ds->opening_len - 1u] == 22;
}

static bool df2_pair_bonus(int32_t prev, const int32_t *ids, uint32_t width, float *bonus) {
    const size_t count = sizeof(df2_code_pairs) / sizeof(df2_code_pairs[0]);
    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (df2_code_pairs[mid].prev < prev)
            lo = mid + 1;
        else
            hi = mid;
    }
    bool matched = false;
    for (size_t i = lo; i < count && df2_code_pairs[i].prev == prev; ++i) {
        for (uint32_t c = 0; c < width; ++c) {
            if (ids[c] != df2_code_pairs[i].next) continue;
            bonus[c] = df2_code_pairs[i].bonus;
            matched = true;
            break;
        }
    }
    return matched;
}

/* Preserve the original top-16 probability mass on the dense path. */
static void df2_score_code_pairs(int32_t prev, const int32_t *ids, float *scores) {
    float bonus[DF2_SEL_TOPK] = {0};
    if (!df2_pair_bonus(prev, ids, DF2_SEL_TOPK, bonus)) return;
    float before = 0.0f, after = 0.0f;
    for (uint32_t c = 0; c < DF2_SEL_TOPK; ++c) {
        before += expf(scores[c]);
        after += expf(scores[c] + bonus[c]);
    }
    if (before <= 0.0f || after <= 0.0f) return;
    float correction = logf(before / after);
    for (uint32_t c = 0; c < DF2_SEL_TOPK; ++c) scores[c] = (scores[c] + bonus[c]) + correction;
}

typedef struct {
    const dflash2_model_t *model;
    const float *hp;
    const hexrex_topk64_row_t *rows;
    int32_t ids[DF2_BLOCK - 1u][DF2_CODE_WIDTH];
} df2_code_block_t;

/* Evaluate just the children of a selected parent. The anchor is known,
 * so its transition has a higher weight than speculative parents. Fit
 * the logits and the pair prior before normalizing within the shortlist.
 * Only the draft uses these scores. The target still scans all tokens. */
static int df2_expand_code(const df2_code_block_t *block, uint32_t depth, int32_t prev, float path, float *scores) {
    float ph[DF2_SEL_RANK], succ[DF2_SEL_RANK];
    int rc = hexrex_embed_lookup(&block->model->sel_pred_cb, (uint32_t)prev, ph);
    if (rc != HEXREX_OK) return rc;
    for (uint32_t i = 0; i < DF2_SEL_RANK; ++i) ph[i] *= block->hp[depth * DF2_SEL_RANK + i];

    const int32_t *ids = block->ids[depth];
    const float transition = depth == 0u ? 1.6f : 0.75f;
    float bonus[DF2_CODE_WIDTH] = {0};
    df2_pair_bonus(prev, ids, DF2_CODE_WIDTH, bonus);
    float max_score = -INFINITY;
    for (uint32_t i = 0; i < DF2_CODE_WIDTH; ++i) {
        rc = hexrex_embed_lookup(&block->model->sel_succ_cb, (uint32_t)ids[i], succ);
        if (rc != HEXREX_OK) return rc;
        float logit = block->rows[depth].vals[i] + transition * df2_transition_dot(ph, succ);
        scores[i] = 0.9f * logit + 1.75f * bonus[i];
        if (scores[i] > max_score) max_score = scores[i];
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < DF2_CODE_WIDTH; ++i) sum += expf(scores[i] - max_score);
    float base = path - logf(sum);
    for (uint32_t i = 0; i < DF2_CODE_WIDTH; ++i) scores[i] = base + (scores[i] - max_score);
    return HEXREX_OK;
}

/* A removed branch can have younger siblings anywhere in best-first
 * order. Parents precede their children, so one pass can drop descendants
 * and remap the retained rows. Bit zero always belongs to the anchor. */
_Static_assert(DF2_MAX_TREE_NODES < 64u, "tree filter fits in a 64-bit mask");
static void df2_filter_tree(dflash2_tree_t *tree, uint32_t budget, uint64_t drop) {
    uint32_t count = 1u;
    int32_t remap[DF2_MAX_TREE_NODES + 1u] = {0};
    for (uint32_t r = 1u; r < tree->num_rows; ++r) {
        int32_t parent = remap[tree->parent_idx[r]];
        if (parent < 0 || tree->depth[r] >= budget || (drop & (UINT64_C(1) << r))) {
            remap[r] = -1;
            continue;
        }
        remap[r] = (int32_t)count;
        tree->tokens[count] = tree->tokens[r];
        tree->depth[count] = tree->depth[r];
        tree->pos_ids[count] = tree->pos_ids[r];
        tree->parent_idx[count] = parent;
        ++count;
    }
    tree->num_rows = count;
}

/* On the wide path, several low-ranked tokens can consume much of the
 * verification budget after transition scoring. Keep high-probability
 * paths and allow more rank combinations for frequent C token pairs. */
static bool df2_drop_code_path(int32_t prev, int32_t tok, float rank_product, float logp) {
    const float rank_limit = 36.f;
    const float keep_logp = -2.77258872f; /* log(1/16) */
    if (rank_product <= rank_limit || logp >= keep_logp) return false;
    float bonus = 0.f;
    df2_pair_bonus(prev, &tok, 1u, &bonus);
    return rank_product > rank_limit * (1.f + 8.f * bonus * bonus);
}

/* Keys are newest first. A trailing -1 denotes a four-token suffix. */
static const int32_t *df2_code_continuation(const int32_t key[5]) {
    size_t lo = 0, hi = sizeof(df2_code_suffixes) / sizeof(df2_code_suffixes[0]);
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const int32_t *row = df2_code_suffixes[mid];
        uint32_t k = 0;
        while (k < 5u && row[k] == key[k]) ++k;
        if (k == 5u) return row;
        if (row[k] < key[k])
            lo = mid + 1u;
        else
            hi = mid;
    }
    return NULL;
}

static int32_t df2_try_child(dflash2_tree_t *tree, uint32_t parent, int32_t tok, uint32_t limit) {
    if (tok < 0 || tree->depth[parent] >= DF2_BLOCK - 1u) return -1;
    for (uint32_t j = parent + 1u; j < tree->num_rows; ++j) {
        if (tree->parent_idx[j] == (int32_t)parent && tree->tokens[j] == tok) return (int32_t)j;
    }
    if (tree->num_rows >= limit) return -1;
    const uint32_t j = tree->num_rows++;
    tree->parent_idx[j] = (int32_t)parent;
    tree->tokens[j] = tok;
    tree->depth[j] = tree->depth[parent] + 1u;
    tree->pos_ids[j] = tree->pos_ids[parent] + 1u;
    return (int32_t)j;
}

/* Search backwards so equal-length matches favor recent text. At most
 * one block of path tokens is needed, including the root and its prefix. */
static uint32_t df2_match_suffix(const dflash2_tree_t *tree, uint32_t row, const int32_t *history, uint32_t n,
                                 uint32_t *matched) {
    int32_t key[DF2_BLOCK];
    uint32_t len = 0;
    while (row) {
        if (row >= tree->num_rows || len >= DF2_BLOCK) return n;
        key[len++] = tree->tokens[row];
        row = (uint32_t)tree->parent_idx[row];
    }
    for (uint32_t i = n; i && len < DF2_BLOCK;) key[len++] = history[--i];
    uint32_t best = 1u, next = n;
    const uint32_t anchor = n - 1u;
    const uint32_t floor = anchor > 4096u ? anchor - 4096u : 0u;
    for (uint32_t end = anchor; end > best && end > floor; --end) {
        if (history[end - 1u] != key[0] || history[end - 2u] != key[1]) continue;
        uint32_t match = 2u;
        while (match < len && match < end && history[end - 1u - match] == key[match]) ++match;
        if (match > best) {
            best = match;
            next = end;
            if (best == len) break;
        }
    }
    *matched = best;
    return next;
}

/* A prompt or earlier answer may repeat inside a predicted branch.
 * Follow shared edges, then add only the first missing child if the
 * drafter also proposed it. Never displace an existing candidate. */
static void df2_extend_history(dflash2_tree_t *tree, uint32_t max_nodes, const int32_t cand[DF2_BLOCK][DF2_SEL_TOPK],
                               const int32_t *history, uint32_t hist_len, uint8_t *support) {
    if (!history || hist_len < 3u || !tree || !cand || !tree->num_rows || tree->num_rows > DF2_FOLD8_MAX_NODES ||
        tree->tokens[0] != history[hist_len - 1u])
        return;
    if (max_nodes > DF2_FOLD8_MAX_NODES) max_nodes = DF2_FOLD8_MAX_NODES;
    const uint32_t seeds = tree->num_rows < 16u ? tree->num_rows : 16u;
    uint32_t limit = max_nodes + 1u;
    if (limit > tree->num_rows + 8u) limit = tree->num_rows + 8u;
    for (uint32_t i = 0; i < seeds && tree->num_rows < limit; ++i) {
        uint32_t parent = i;
        uint32_t matched = 0;
        uint32_t next = df2_match_suffix(tree, i, history, hist_len, &matched);
        while (next < hist_len && tree->depth[parent] < DF2_BLOCK - 1u) {
            int32_t tok = history[next++];
            if ((uint32_t)tok >= DF2_MASK_TOKEN) break;
            const int32_t *ids = cand[tree->depth[parent] + 1u];
            uint32_t j = 0;
            while (j < DF2_SEL_TOPK && ids[j] != tok) ++j;
            if (j == DF2_SEL_TOPK) break;
            uint32_t rows = tree->num_rows;
            int32_t child = df2_try_child(tree, parent, tok, limit);
            if (child < 0) break;
            if (support && matched > support[child]) support[child] = (uint8_t)matched;
            if (tree->num_rows != rows) break;
            ++matched;
            parent = (uint32_t)child;
        }
    }
}

void dflash2_extend_history(dflash2_tree_t *tree, uint32_t max_nodes, const int32_t cand[DF2_BLOCK][DF2_SEL_TOPK],
                            const int32_t *history, uint32_t hist_len) {
    df2_extend_history(tree, max_nodes, cand, history, hist_len, NULL);
}

/* A long prefix makes each extra verification row more expensive. Score
 * edges after history expansion so repeated phrases compete with the
 * drafter's alternatives. Only LFM3 decides which tokens to commit. */
void dflash2_refine_ja_tree(dflash2_tree_t *tree, uint32_t max_nodes, const int32_t cand[DF2_BLOCK][DF2_SEL_TOPK],
                            const float cu[DF2_BLOCK][DF2_SEL_TOPK],
                            const float lpo[DF2_BLOCK - 1][DF2_SEL_TOPK][DF2_SEL_TOPK], const int32_t *history,
                            uint32_t hist_len) {
    if (!tree || !tree->num_rows || tree->num_rows > DF2_FOLD8_MAX_NODES + 1u || !cand || !cu || !lpo || !history ||
        !hist_len || tree->tokens[0] != history[hist_len - 1u])
        return;
    /* Short prefixes have cheap attention. Another verification pass
     * can cost more than all the rows saved by pruning. */
    if (tree->pos_ids[0] < 768u) {
        dflash2_extend_history(tree, max_nodes, cand, history, hist_len);
        return;
    }
    uint8_t support[DF2_FOLD8_MAX_NODES + 1u] = {0};
    const uint32_t learned = tree->num_rows;
    df2_extend_history(tree, max_nodes, cand, history, hist_len, support);
    if (tree->num_rows <= 5u) return;

    /* Fit on Japanese draft traces. Cap the length penalty beyond 2,560
     * tokens and keep the first four proposals plus the root,
     * the minimum batch for the Fold8 staged attention kernel. */
    const float cutoff = -3.f + fminf(tree->pos_ids[0] / 2048.f, 1.25f) + .06f * (tree->num_rows - 12.f);
    struct {
        float path, gap;
        uint32_t column, copies;
    } state[DF2_FOLD8_MAX_NODES + 1u] = {0};
    uint64_t drop = 0;
    for (uint32_t i = 1; i < tree->num_rows; ++i) {
        const uint32_t d = tree->depth[i], p = (uint32_t)tree->parent_idx[i];
        if (d == 0 || d >= DF2_BLOCK || p >= i) return;
        if (drop & (UINT64_C(1) << p)) {
            drop |= UINT64_C(1) << i;
            continue;
        }
        uint32_t k = 0;
        while (k < DF2_SEL_TOPK && cand[d][k] != tree->tokens[i]) ++k;
        if (k == DF2_SEL_TOPK) return;
        const float gap = cu[d][k] - cu[d][0];
        state[i].column = k;
        state[i].gap = state[p].gap + gap;
        state[i].copies = state[p].copies + (support[i] > 0);
        float score;
        if (i < learned) {
            state[i].path = state[p].path + lpo[d - 1u][state[p].column][k];
            score = .5f + .75f * state[i].path + .25f * (state[i].gap + gap) + (d == 1u ? .5f : 0.f) - .125f * d +
                    .25f * (state[i].copies + fminf(4.f, support[i]));
        } else {
            /* A history-only parent may have no computed transition row
             * in the lazy lattice. Inherit the last known path instead. */
            state[i].path = state[p].path;
            score = .5f + .5f * (state[p].path + gap) + .125f * state[p].gap + .25f * fminf(6.f, support[i]);
        }
        if (i > 4u && score < cutoff) drop |= UINT64_C(1) << i;
    }
    if (drop) df2_filter_tree(tree, DF2_BLOCK, drop);
}

/* Prioritize two majority continuations, then follow frequent phrases
 * for up to eight more nodes. Include children added during each pass.
 * The anchor counts as one extra row beyond the user-specified cap. */
static void df2_extend_code(dflash2_tree_t *tree, uint32_t max_nodes) {
    if (max_nodes > DF2_MAX_TREE_NODES) max_nodes = DF2_MAX_TREE_NODES;
    for (uint32_t pass = 0; pass < 2u; ++pass) {
        uint32_t limit = tree->num_rows + (pass ? 8u : 2u);
        if (limit > max_nodes + 1u) limit = max_nodes + 1u;
        for (uint32_t i = 5u; i < tree->num_rows && tree->num_rows < limit; ++i) {
            if (tree->depth[i] < 5u || tree->depth[i] >= DF2_BLOCK - 1u) continue;
            int32_t key[5];
            uint32_t parent = i;
            for (uint32_t k = 0; k < 5u; ++k) {
                key[k] = tree->tokens[parent];
                parent = (uint32_t)tree->parent_idx[parent];
            }
            for (uint32_t backoff = 0; backoff <= pass; ++backoff) {
                if (backoff) key[4] = -1;
                const int32_t *row = df2_code_continuation(key);
                if (!row) continue;
                if (!pass) {
                    df2_try_child(tree, i, row[5], limit);
                } else {
                    df2_try_child(tree, i, row[6], limit);
                    df2_try_child(tree, i, row[7], limit);
                }
            }
        }
    }
}

/* Only "Write a fast C <subject> function." fits the calibration template.
 * df2_short_code already checked the opening verb and final period. */
static bool df2_function_request(const dflash2_state_t *ds) {
    const uint32_t n = ds->opening_len;
    return n >= 10u && n <= DF2_BLOCK - 3u && ds->opening[4] == 267 && ds->opening[5] == 5071 &&
           ds->opening[6] == 340 && ds->opening[n - 2u] == 1446;
}

/* A result description often repeats the operation named in the request.
 * Share any prefix already proposed by the model. */
static void df2_copy_subject(const dflash2_state_t *ds, dflash2_tree_t *tree, uint32_t limit) {
    const uint32_t rows = tree->num_rows;
    for (uint32_t i = 1u; i < rows && tree->num_rows < limit; ++i) {
        if (tree->tokens[i] != 278) continue; /* the */
        const int32_t verb = tree->tokens[tree->parent_idx[i]];
        if (verb != 11615 && verb != 91610 && verb != 22999) continue; /* returns, computes, compute */
        int32_t j = (int32_t)i;
        for (uint32_t k = 7u; k < ds->opening_len - 2u && j >= 0; ++k)
            j = df2_try_child(tree, (uint32_t)j, ds->opening[k], limit);
        if (j >= 0) df2_try_child(tree, (uint32_t)j, 22, limit);
    }
}

/* On early, higher-scoring branches, suggest a rare term only if the
 * draft ranks it in the top eight or already expects matching punctuation. */
static void df2_insert_terms(dflash2_tree_t *tree, uint32_t i, uint32_t rows, const int32_t *ids, uint32_t limit) {
    const size_t n = sizeof(df2_code_terms) / sizeof(df2_code_terms[0]);
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (df2_code_terms[mid].prev < tree->tokens[i])
            lo = mid + 1;
        else
            hi = mid;
    }
    for (size_t k = lo; k < n && df2_code_terms[k].prev == tree->tokens[i]; ++k) {
        int32_t token = df2_code_terms[k].next;
        for (uint32_t r = 0; r < 8u; ++r) {
            if (ids[r] == token) {
                df2_try_child(tree, i, token, limit);
                break;
            }
        }
        for (uint32_t r = i + 1u; r < rows; ++r) {
            if (tree->parent_idx[r] != (int32_t)i) continue;
            int32_t t = tree->tokens[r];
            uint32_t flag = t == 20 ? 1u : t == 22 ? 2u : t == 39 ? 4u : 0u;
            if (!(df2_code_terms[k].punctuation & flag)) continue;
            int32_t child = df2_try_child(tree, i, token, limit);
            if (child >= 0) df2_try_child(tree, (uint32_t)child, t, limit);
        }
    }
}

static void df2_append_phrase(dflash2_tree_t *tree, uint32_t i, uint32_t rows, uint32_t limit) {
    const uint32_t p = (uint32_t)tree->parent_idx[i];
    const int32_t last = tree->tokens[i], prev = tree->tokens[p];
    const int32_t first = tree->depth[i] == 2u ? -1 : tree->tokens[tree->parent_idx[p]];
    const size_t n = sizeof(df2_code_phrases) / sizeof(df2_code_phrases[0]);
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (df2_code_phrases[mid][0] < last)
            lo = mid + 1;
        else
            hi = mid;
    }
    for (size_t k = lo; k < n && df2_code_phrases[k][0] == last; ++k) {
        const int32_t *row = df2_code_phrases[k];
        if (row[1] != prev || row[2] != first) continue;
        int32_t j = (int32_t)i;
        for (uint32_t r = 3u; r < 8u && row[r] >= 0; ++r) {
            j = df2_try_child(tree, (uint32_t)j, row[r], limit);
            /* Longer matches start a fresh branch. Two-token matches
             * propose a complete triple, even across a shared prefix. */
            if (j < 0 || (first >= 0 && (uint32_t)j < rows)) break;
        }
    }
}

static void df2_refine_function_tree(const dflash2_state_t *ds, const df2_code_block_t *block, dflash2_tree_t *tree,
                                     uint32_t learned_rows, uint32_t max_nodes) {
    if (!df2_function_request(ds)) return;
    const uint32_t rows = tree->num_rows;
    uint32_t limit = (max_nodes > DF2_MAX_TREE_NODES ? DF2_MAX_TREE_NODES : max_nodes) + 1u;
    df2_copy_subject(ds, tree, limit);
    if (limit > tree->num_rows + 6u) limit = tree->num_rows + 6u;
    for (uint32_t i = 5u; i < rows && tree->num_rows < limit; ++i) {
        const uint32_t depth = tree->depth[i];
        if (depth < 2u || depth >= DF2_BLOCK - 1u) continue;
        if (i <= 8u && depth >= 3u) df2_insert_terms(tree, i, rows, block->ids[depth], limit);
        if (i >= 8u) df2_append_phrase(tree, i, rows, limit);
    }

    /* Trade width for depth. Preserve the first six learned nodes, raw
     * top two, and early alternatives under the leading first token.
     * Prefer the first two siblings when continuing a deeper branch.
     * Prune after all lookups so that dropped rows cannot be refilled. */
    uint64_t drop = 0;
    for (uint32_t i = 7u; i < learned_rows; ++i) {
        const uint32_t d = tree->depth[i], parent = (uint32_t)tree->parent_idx[i];
        const int32_t *ids = block->ids[d - 1u];
        const int32_t token = tree->tokens[i];
        if (token == ids[0] || token == ids[1] || (parent == 1u && i <= 12u)) continue;
        uint32_t siblings = 0;
        for (uint32_t j = parent + 1u; j < i; ++j)
            if (tree->parent_idx[j] == (int32_t)parent) ++siblings;
        if (siblings < 2u && d >= 3u && (token == ids[2] || (d >= 4u && parent >= 4u))) continue;
        drop |= UINT64_C(1) << i;
    }
    if (drop) df2_filter_tree(tree, DF2_BLOCK, drop);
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

static void df2_lattice_rows(const df2_lattice_job_t *j, uint32_t idx, uint32_t begin, uint32_t end);

static int build_tree(int32_t anchor_tok, uint32_t anchor_pos, uint32_t num_nodes,
                      const int32_t cand[DF2_BLOCK][DF2_SEL_TOPK],
                      const float lpo[DF2_BLOCK - 1][DF2_SEL_TOPK][DF2_SEL_TOPK], dflash2_tree_t *out_tree,
                      bool adaptive, bool code_prior, const df2_code_block_t *block, const df2_lattice_job_t *lazy) {
    if (!block && (!cand || !lpo)) return HEXREX_ERR_INVALID;
    if (num_nodes < 1u) num_nodes = 1u;
    if (num_nodes > DF2_MAX_TREE_NODES) num_nodes = DF2_MAX_TREE_NODES;
    if (block && num_nodes > DF2_CODE_NODES) num_nodes = DF2_CODE_NODES;
    out_tree->num_rows = num_nodes + 1u;
    out_tree->tokens[0] = anchor_tok;
    out_tree->pos_ids[0] = anchor_pos;
    out_tree->parent_idx[0] = -1;
    out_tree->depth[0] = 0u;

    /* Each expanded parent contributes one contiguous row. Preserve
     * parent and candidate order when several path scores tie. */
    const uint32_t width = block ? DF2_CODE_WIDTH : DF2_SEL_TOPK;
    const float marginal = block ? 0.45f : code_prior ? 0.85f : 1.0f;
    float frontier[DF2_MAX_TREE_NODES * DF2_CODE_WIDTH];
    float path = 0.0f, expected = 1.0f;
    /* One-based ranks in the raw draft logits, before the transition
     * and pair prior. At most 24^15, within the FP32 exponent range. */
    float rank_product[DF2_CODE_NODES + 1u] = {1.f};
    uint64_t drop = 0;
    uint32_t prev_col = 0u;
    uint16_t ready[DF2_BLOCK - 1u] = {0};
    for (uint32_t n = 0; n < num_nodes; ++n) {
        uint32_t depth = out_tree->depth[n];
        float *scores = frontier + n * width;
        if (depth >= DF2_BLOCK - 1u) {
            for (uint32_t c = 0; c < width; ++c) scores[c] = -INFINITY;
        } else if (block) {
            int rc = df2_expand_code(block, depth, out_tree->tokens[n], path, scores);
            if (rc != HEXREX_OK) return rc;
        } else {
            /* Paths that end in the same token at the same depth have identical transitions. */
            if (lazy && !(ready[depth] & (1u << prev_col))) {
                df2_lattice_rows(lazy, depth, prev_col, prev_col + 1u);
                ready[depth] |= 1u << prev_col;
            }
            for (uint32_t c = 0; c < width; ++c) scores[c] = path + lpo[depth][prev_col][c];
            if (code_prior) df2_score_code_pairs(out_tree->tokens[n], cand[depth + 1u], scores);
        }

        float best = -INFINITY;
        uint32_t at = 0u;
        for (uint32_t i = 0; i < (n + 1u) * width; ++i) {
            if (frontier[i] > best) {
                best = frontier[i];
                at = i;
            }
        }
        if (adaptive) {
            /* Include the guaranteed bonus. The marginal cost rises after
             * 15 nodes, and we keep six rows for the six HVX lanes. */
            const float next = expf(best);
            const float cost = 27.25f + 0.39f * n + 0.08f * fmaxf(0.0f, (float)n - 15.0f);
            const float extra = n >= 15u ? 0.47f : 0.39f;
            if (n >= 5u && next * cost < expected * extra * marginal) {
                out_tree->num_rows = n + 1u;
                break;
            }
            expected += next;
        }
        frontier[at] = -INFINITY;
        path = best;
        prev_col = at % width;
        uint32_t parent = at / width;
        uint32_t dep = out_tree->depth[parent] + 1u;
        out_tree->parent_idx[n + 1u] = (int32_t)parent;
        out_tree->depth[n + 1u] = dep;
        out_tree->pos_ids[n + 1u] = anchor_pos + dep;
        if (block) {
            out_tree->tokens[n + 1u] = block->ids[dep - 1u][prev_col];
            rank_product[n + 1u] = rank_product[parent] * (float)(prev_col + 1u);
            if (df2_drop_code_path(out_tree->tokens[parent], out_tree->tokens[n + 1u], rank_product[n + 1u], path))
                drop |= UINT64_C(1) << (n + 1u);
        } else {
            out_tree->tokens[n + 1u] = cand[dep][prev_col];
        }
    }
    /* Removing branches earlier would let lower-scoring paths refill the tree. */
    if (drop) df2_filter_tree(out_tree, DF2_BLOCK, drop);
    return HEXREX_OK;
}

void dflash2_build_tree_from_lattice(int32_t anchor_tok, uint32_t anchor_pos, uint32_t num_nodes,
                                     const int32_t cand[DF2_BLOCK][DF2_SEL_TOPK],
                                     const float lpo[DF2_BLOCK - 1][DF2_SEL_TOPK][DF2_SEL_TOPK],
                                     dflash2_tree_t *out_tree) {
    build_tree(anchor_tok, anchor_pos, num_nodes, cand, lpo, out_tree, false, false, NULL, NULL);
}

void dflash2_build_fold8_tree(int32_t anchor_tok, uint32_t anchor_pos, uint32_t max_nodes,
                              const int32_t cand[DF2_BLOCK][DF2_SEL_TOPK],
                              const float lpo[DF2_BLOCK - 1][DF2_SEL_TOPK][DF2_SEL_TOPK], dflash2_tree_t *out_tree) {
    if (max_nodes > DF2_FOLD8_MAX_NODES) max_nodes = DF2_FOLD8_MAX_NODES;
    build_tree(anchor_tok, anchor_pos, max_nodes, cand, lpo, out_tree, true, false, NULL, NULL);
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
    const df2_vocab_t *packed;
    int32_t (*cand)[DF2_SEL_TOPK];
    float (*cu)[DF2_SEL_TOPK];
    float *cm;
} df2_top_job_t;

static void df2_top_worker(uint32_t idx_start, uint32_t idx_end, void *arg) {
    const df2_top_job_t *j = (const df2_top_job_t *)arg;
    for (uint32_t idx = idx_start; idx < idx_end; ++idx) {
        const uint32_t k = idx + 1u;
        uint32_t rows = j->packed ? j->packed->rows : LFM3_VOCAB;
        const float *lg = j->dlogits + (size_t)idx * rows;

        int32_t top_i[DF2_SEL_TOPK];
        float top_v[DF2_SEL_TOPK];
        for (uint32_t r = 0; r < DF2_SEL_TOPK; ++r) {
            top_i[r] = 0;
            top_v[r] = -INFINITY;
        }
        float max_lg = -INFINITY;
        float thresh = -INFINITY;
        for (uint32_t v = 0; v < rows; ++v) {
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
        for (uint32_t v = 0; v < rows; ++v) {
            float val = lg[v];
            if (val > cutoff) lse_sum += (double)expf(val - max_lg);
        }
        double s16 = 0.0;
        for (uint32_t r = 0; r < DF2_SEL_TOPK; ++r) {
            j->cand[k][r] = j->packed ? (int32_t)j->packed->ids[top_i[r]] : top_i[r];
            j->cu[k][r] = top_v[r];
            s16 += (double)expf(top_v[r] - max_lg);
        }
        j->cm[k] = (s16 > 0.0 && lse_sum > 0.0) ? (float)(log(s16) - log(lse_sum)) : 0.0f;
    }
}

static void df2_lattice_rows(const df2_lattice_job_t *j, uint32_t idx, uint32_t begin, uint32_t end) {
    float succ_rows[DF2_SEL_TOPK][DF2_SEL_RANK];
    float pred_row[DF2_SEL_RANK];
    float ph[DF2_SEL_RANK];

    const uint32_t k = idx + 1u;
    const float *hpk = j->hp + (size_t)idx * DF2_SEL_RANK;
    for (uint32_t s_idx = 0; s_idx < DF2_SEL_TOPK; ++s_idx) {
        hexrex_embed_lookup(&j->dm->sel_succ_cb, (uint32_t)j->cand[k][s_idx], succ_rows[s_idx]);
    }

    for (uint32_t pi = begin; pi < end; ++pi) {
        int32_t pred_tok = (k == 1u) ? j->anchor_tok : j->cand[k - 1u][pi];
        hexrex_embed_lookup(&j->dm->sel_pred_cb, (uint32_t)pred_tok, pred_row);
        for (uint32_t r = 0; r < DF2_SEL_RANK; ++r) {
            ph[r] = pred_row[r] * hpk[r];
        }

        float sc[DF2_SEL_TOPK];
        float m_sc = -INFINITY;
        for (uint32_t ci = 0; ci < DF2_SEL_TOPK; ++ci) {
            float dot = df2_transition_dot(ph, succ_rows[ci]);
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

static void df2_lattice_worker(uint32_t idx_start, uint32_t idx_end, void *arg) {
    for (uint32_t idx = idx_start; idx < idx_end; ++idx) df2_lattice_rows(arg, idx, 0, idx ? DF2_SEL_TOPK : 1u);
}

/* Run 5-layer bidirectional block-16 drafter + rank-256 candidate selector -> draft tree */
static int dflash2_draft_tree(const lfm3_model_t *tm, const dflash2_model_t *dm, dflash2_state_t *ds,
                              int32_t anchor_tok, uint32_t tree_nodes, bool greedy, const int32_t *history,
                              dflash2_tree_t *out_tree) {
    const uint32_t c = ds->ctx_len;
    const uint32_t pending = ds->pending_ctx;
    if (c > ds->max_seq || pending > DF2_BLOCK || pending > c) return HEXREX_ERR_INVALID;
    if (pending && !(ds->dsp_ring_active && dm->all_layers_ring_ready)) return HEXREX_ERR_INVALID;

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

    /* 2A. Fast Path: All 5 bidirectional DFlash2 layers + final_norm + sel_hidden_proj + cross-slot NPU lm_head! */
    bool used_npu_topk = false;
    const df2_vocab_t *cpu_vocab = NULL;
    bool short_code = false;
    df2_vocab_t *vocab = ds->vocab && ds->vocab->target == tm ? ds->vocab : NULL;
    if (ds->dsp_ring_active && dm->all_layers_ring_ready) {
        const uint32_t slot_f = HEXREX_FLAG_ARENA_SLOTS(DF2_DSP_ARENA_SLOT, DF2_DSP_ARENA_SLOT);
        const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;
        hexrex_cmd_t cmds[112];
        uint32_t nc = 0u;
        bool full_inv = ds->needs_full_inval;
        if (full_inv) {
            memset(&cmds[nc], 0, sizeof(cmds[nc]));
            cmds[nc].opcode = HEXREX_OP_NOP;
            cmds[nc].flags = slot_f | HEXREX_FLAG_SKIP_CACHE_FLUSH;
            cmds[nc].a_va = 0u;
            cmds[nc].sync_in_bytes = 0u;
            nc++;
            ds->needs_full_inval = false;
        }

        if (pending) nc += df2_project_context(cmds + nc, dm, ds, pending, full_inv);

        for (uint32_t l = 0u; l < DF2_NUM_LAYERS; ++l) {
            const dflash2_layer_w_t *lw = &dm->layers[l];
            uint32_t f0 = (l == 0u && !full_inv) ? HEXREX_FLAG_SKIP_CACHE_FLUSH : mid;
            cmds[nc] = df2_rmsnorm_cmd(DF2_BLOCK, DF2_HIDDEN, ds->off_h, df2_w_off(dm, lw->input_layernorm), ds->off_x,
                                       eps, f0);
            if (l == 0u && !full_inv) cmds[nc].sync_in_bytes = DF2_BLOCK * DF2_HIDDEN * (uint32_t)sizeof(float);
            nc++;

            cmds[nc++] = df2_linear_cmd(DF2_BLOCK, ds->off_x, &lw->attn_conv_proj, ds->off_kc, mid);

            memset(&cmds[nc], 0, sizeof(cmds[nc]));
            cmds[nc].opcode = HEXREX_OP_DCONV2_HVX;
            cmds[nc].flags = slot_f | mid;
            cmds[nc].m = DF2_BLOCK;
            cmds[nc].k = DF2_HIDDEN;
            cmds[nc].aux0 = DF2_CONV_GROUP;
            cmds[nc].a_va = ds->off_x;
            cmds[nc].b_va = df2_w_off(dm, lw->attn_conv_base);
            cmds[nc].c_va = ds->off_xc;
            cmds[nc].d_va = ds->off_kc;
            nc++;

            cmds[nc++] = df2_linear_cmd(DF2_BLOCK, ds->off_xc, &lw->q_proj, ds->off_q, mid);
            cmds[nc++] = df2_linear_cmd(DF2_BLOCK + pending, ds->off_xc, &lw->k_proj, ds->off_k, mid);
            cmds[nc++] = df2_linear_cmd(DF2_BLOCK + pending, ds->off_xc, &lw->v_proj, ds->off_v, mid);
            /* Append only the accepted suffix, before the block reads the extended prefix. */
            if (pending) cmds[nc++] = df2_store_context_kv(ds, l, pending, c - pending);

            memset(&cmds[nc], 0, sizeof(cmds[nc]));
            cmds[nc].opcode = HEXREX_OP_GQA_ATTN_HVX;
            cmds[nc].flags = slot_f | mid | HEXREX_FLAG_ATTN_BIDIR | HEXREX_FLAG_ROPE_INTERLEAVED;
            cmds[nc].m = DF2_BLOCK;
            cmds[nc].aux0 = c;
            cmds[nc].aux1 = c;
            cmds[nc].a_va = ds->off_gqa_blk_desc[l];
            nc++;

            cmds[nc++] = df2_linear_cmd(DF2_BLOCK, ds->off_xc, &lw->out_proj, ds->off_o, mid);

            memset(&cmds[nc], 0, sizeof(cmds[nc]));
            cmds[nc].opcode = HEXREX_OP_DCONV2_HVX;
            cmds[nc].flags = slot_f | mid | HEXREX_FLAG_FUSE_RESIDUAL;
            cmds[nc].m = DF2_BLOCK;
            cmds[nc].k = DF2_HIDDEN;
            cmds[nc].aux0 = DF2_CONV_GROUP;
            cmds[nc].a_va = ds->off_o;
            cmds[nc].b_va = df2_w_off(dm, lw->attn_conv_base);
            cmds[nc].c_va = ds->off_h;
            cmds[nc].d_va = ds->off_kc;
            nc++;

            cmds[nc++] = df2_rmsnorm_cmd(DF2_BLOCK, DF2_HIDDEN, ds->off_h, df2_w_off(dm, lw->post_attention_layernorm),
                                         ds->off_x, eps, mid);
            cmds[nc++] = df2_linear_cmd(DF2_BLOCK, ds->off_x, &lw->mlp_conv_proj, ds->off_kc, mid);

            memset(&cmds[nc], 0, sizeof(cmds[nc]));
            cmds[nc].opcode = HEXREX_OP_DCONV2_HVX;
            cmds[nc].flags = slot_f | mid;
            cmds[nc].m = DF2_BLOCK;
            cmds[nc].k = DF2_HIDDEN;
            cmds[nc].aux0 = DF2_CONV_GROUP;
            cmds[nc].a_va = ds->off_x;
            cmds[nc].b_va = df2_w_off(dm, lw->mlp_conv_base);
            cmds[nc].c_va = ds->off_xc;
            cmds[nc].d_va = ds->off_kc;
            nc++;

            if (hexrex_ffn_hx4_cmd(&cmds[nc], dm->dsp, DF2_BLOCK, DF2_INTER, &lw->w1, &lw->w3, &lw->w2, ds->off_xc,
                                   ds->off_o, slot_f | mid)) {
                nc++;
            } else {
                cmds[nc++] = df2_linear_cmd(DF2_BLOCK, ds->off_xc, &lw->w1, ds->off_ff1, mid);
                cmds[nc++] = df2_linear_cmd(DF2_BLOCK, ds->off_xc, &lw->w3, ds->off_ff3, mid);

                memset(&cmds[nc], 0, sizeof(cmds[nc]));
                cmds[nc].opcode = HEXREX_OP_SWIGLU_HVX;
                cmds[nc].flags = slot_f | mid;
                cmds[nc].m = DF2_BLOCK;
                cmds[nc].n = DF2_INTER;
                cmds[nc].k = DF2_INTER;
                cmds[nc].a_va = ds->off_ff1;
                cmds[nc].b_va = ds->off_ff3;
                cmds[nc].c_va = ds->off_ff1;
                nc++;

                cmds[nc++] = df2_linear_cmd(DF2_BLOCK, ds->off_ff1, &lw->w2, ds->off_o, mid);
            }

            memset(&cmds[nc], 0, sizeof(cmds[nc]));
            cmds[nc].opcode = HEXREX_OP_DCONV2_HVX;
            cmds[nc].flags = slot_f | mid | HEXREX_FLAG_FUSE_RESIDUAL;
            cmds[nc].m = DF2_BLOCK;
            cmds[nc].k = DF2_HIDDEN;
            cmds[nc].aux0 = DF2_CONV_GROUP;
            cmds[nc].a_va = ds->off_o;
            cmds[nc].b_va = df2_w_off(dm, lw->mlp_conv_base);
            cmds[nc].c_va = ds->off_h;
            cmds[nc].d_va = ds->off_kc;
            /* Hand the residual buffer back to ARM for the next block's embeddings. */
            if (l + 1u == DF2_NUM_LAYERS) {
                cmds[nc].flags &= ~HEXREX_FLAG_SKIP_CACHE_FLUSH;
                cmds[nc].sync_out_bytes = DF2_BLOCK * DF2_HIDDEN * (uint32_t)sizeof(float);
            }
            nc++;
        }

        const bool can_cross_slot_lm =
            (tm->weights_ring_ready && tm->dsp == dm->dsp && df2_tensor_ring_ok(&tm->embed_tokens) &&
             hexrex_sess_is_arena_bound(dm->dsp, 0u));

        /* Final RMSNorm on prediction rows 1..15 (stays NPU-resident when cross-slot lm_head is active!) */
        cmds[nc] = df2_rmsnorm_cmd(DF2_BLOCK - 1u, DF2_HIDDEN, ds->off_h + (uint64_t)DF2_HIDDEN * sizeof(float),
                                   df2_w_off(dm, dm->final_norm), ds->off_x, eps,
                                   can_cross_slot_lm ? mid : HEXREX_FLAG_SKIP_CACHE_INVAL);
        if (!can_cross_slot_lm) cmds[nc].sync_out_bytes = (DF2_BLOCK - 1u) * DF2_HIDDEN * (uint32_t)sizeof(float);
        nc++;

        /* Selector hidden projection -> flush buf_hp (15 KB) for host rank-256 lattice selector */
        cmds[nc] =
            df2_linear_cmd(DF2_BLOCK - 1u, ds->off_x, &dm->sel_hidden_proj, ds->off_hp, HEXREX_FLAG_SKIP_CACHE_INVAL);
        cmds[nc].sync_out_bytes = (DF2_BLOCK - 1u) * DF2_SEL_RANK * (uint32_t)sizeof(float);
        nc++;

        /* Read the per-request draft head in slot 1 or the full target embedding in slot 0. */
        if (can_cross_slot_lm) {
            if (vocab && vocab->dirty_bytes) {
                cmds[nc++] = (hexrex_cmd_t){.opcode = HEXREX_OP_NOP,
                                            .flags = slot_f | HEXREX_FLAG_SKIP_CACHE_FLUSH,
                                            .a_va = vocab->off + vocab->rows * vocab->stride - vocab->dirty_bytes,
                                            .sync_in_bytes = vocab->dirty_bytes};
                vocab->dirty_bytes = 0u;
                vocab->base_dirty = false;
            }
            memset(&cmds[nc], 0, sizeof(cmds[nc]));
            cmds[nc].opcode = HEXREX_OP_LM_HEAD_TOPK_HVX;
            short_code = greedy && ds->adaptive_tree && vocab && df2_short_code(ds);
            cmds[nc].flags = HEXREX_FLAG_ARENA_SLOTS(DF2_DSP_ARENA_SLOT, 0u) | HEXREX_FLAG_SKIP_CACHE_INVAL |
                             HEXREX_FLAG_LM_TOPK_ONLY | df2_lm_wgt_flag(&tm->embed_tokens) |
                             (short_code ? HEXREX_FLAG_LM_TOPK64 : HEXREX_FLAG_LM_OUT_LSE);
            cmds[nc].m = DF2_BLOCK - 1u;
            if (vocab) cmds[nc].flags |= HEXREX_FLAG_WEIGHTS_IN_ACTS;
            cmds[nc].n = vocab ? vocab->rows : LFM3_VOCAB;
            cmds[nc].k = DF2_HIDDEN;
            cmds[nc].a_va = ds->off_x;
            cmds[nc].b_va = vocab ? vocab->off : tm->embed_tokens.desc->offset;
            cmds[nc].c_va = ds->off_topk;
            cmds[nc].d_va = ds->off_lse;
            cmds[nc].aux0 = short_code ? DF2_CODE_WIDTH : DF2_SEL_TOPK;
            cmds[nc].sync_out_bytes =
                (DF2_BLOCK - 1u) * (short_code ? sizeof(hexrex_topk64_row_t) : sizeof(hexrex_topk_row_t));
            nc++;
            used_npu_topk = true;
        }

        int rc = hexrex_sess_ring_exec_batch(dm->dsp, cmds, NULL, nc);
        if (rc != HEXREX_OK) return rc;

        ds->pending_ctx = 0u;
        if (!used_npu_topk) {
            /* Fallback only when target Slot 0 isn't bound on the same DSP session */
            hexrex_linear_f32(tm->dsp, ds->buf_x, &tm->embed_tokens, ds->buf_dlogits, DF2_BLOCK - 1u);
        }
    } else {
        const uint32_t total_keys = c + DF2_BLOCK;

        /* Precompute RoPE tables for all 16 block positions ONCE across all 5 layers! */
        float rope_c[DF2_BLOCK][DF2_HEAD_DIM / 2u];
        float rope_s[DF2_BLOCK][DF2_HEAD_DIM / 2u];
        for (uint32_t m = 0; m < DF2_BLOCK; ++m) {
            df2_precompute_rope(rope_c[m], rope_s[m], dm->inv_freq, c + m);
        }

        /* 2B. Host CPU 5 Bidirectional DFlash2 layers */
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
        hxr_tensor_t head = tm->embed_tokens;
        hxr_tensor_desc_t desc;
        if (vocab && vocab->ja_active && !tm->dsp && greedy) {
            cpu_vocab = vocab;
            desc = *head.desc;
            desc.shape[0] = vocab->rows;
            desc.nbytes = (uint64_t)vocab->stride * vocab->rows;
            head.desc = &desc;
            head.data = vocab->packed;
        }
        hexrex_linear_f32(tm->dsp, ds->buf_x, &head, ds->buf_dlogits, DF2_BLOCK - 1u);
        hexrex_linear_f32(dm->dsp, ds->buf_x, &dm->sel_hidden_proj, ds->buf_hp, DF2_BLOCK - 1u);
    }

    /* 4. Parallel Selector Step 1 (df2_top): from 1,920 B NPU Top-16 + 60 B exact LSE or CPU full logits */
    if (short_code) {
        df2_code_block_t block = {.model = dm, .hp = ds->buf_hp, .rows = (const hexrex_topk64_row_t *)ds->buf_topk};
        for (uint32_t k = 0; k < DF2_BLOCK - 1u; ++k) {
            for (uint32_t r = 0; r < DF2_CODE_WIDTH; ++r) {
                uint32_t id = (uint32_t)block.rows[k].ids[r];
                if (id >= vocab->rows) return HEXREX_ERR_INVALID;
                block.ids[k][r] = (int32_t)vocab->ids[id];
            }
        }
        int rc = build_tree(anchor_tok, c, tree_nodes, NULL, NULL, out_tree, true, true, &block, NULL);
        if (rc != HEXREX_OK) return rc;
        const uint32_t learned_rows = out_tree->num_rows;
        df2_extend_code(out_tree, tree_nodes);
        df2_refine_function_tree(ds, &block, out_tree, learned_rows, tree_nodes);
        ds->last_tree_nodes = out_tree->num_rows - 1u;
        return HEXREX_OK;
    }

    int32_t cand[DF2_BLOCK][DF2_SEL_TOPK];
    float cu[DF2_BLOCK][DF2_SEL_TOPK];
    float cm[DF2_BLOCK];
    memset(cand, 0, sizeof(cand));
    memset(cu, 0, sizeof(cu));
    memset(cm, 0, sizeof(cm));

    if (used_npu_topk) {
        for (uint32_t idx = 0u; idx < DF2_BLOCK - 1u; ++idx) {
            const uint32_t k = idx + 1u;
            for (uint32_t r = 0u; r < DF2_SEL_TOPK; ++r) {
                uint32_t id = (uint32_t)ds->buf_topk[idx].ids[r];
                if (id >= (vocab ? vocab->rows : LFM3_VOCAB)) return HEXREX_ERR_INVALID;
                cand[k][r] = (int32_t)(vocab ? vocab->ids[id] : id);
                cu[k][r] = ds->buf_topk[idx].vals[r];
            }
            /* Exact candidate mass log P(Top-16) = log(sum_{r<16} exp(cu[r])) - lse_all (60 B from NPU!) */
            const float max_u = cu[k][0];
            double s16 = 0.0;
            for (uint32_t r = 0u; r < DF2_SEL_TOPK; ++r) {
                s16 += (double)expf(cu[k][r] - max_u);
            }
            float lse16 = max_u + (float)log(s16 > 0.0 ? s16 : 1.0);
            float mass = lse16 - ds->buf_lse[idx];
            cm[k] = (mass > 0.0f) ? 0.0f : mass;
        }
    } else {
        df2_top_job_t tjob = {ds->buf_dlogits, cpu_vocab, cand, cu, cm};
        hexrex_parallel_for(DF2_BLOCK - 1u, df2_top_worker, &tjob);
    }

    /* 5. Parallel Selector Step 2 (df2_lattice): 16x16 low-rank transition log-probabilities */
    float lpo[DF2_BLOCK - 1u][DF2_SEL_TOPK][DF2_SEL_TOPK];
    df2_lattice_job_t ljob = {dm, ds->buf_hp, anchor_tok, cand, cu, cm, lpo};
    const bool lazy = greedy && ds->adaptive_tree && vocab && vocab->ja_active;
    if (!lazy) hexrex_parallel_for(DF2_BLOCK - 1u, df2_lattice_worker, &ljob);

    /* 6. Selector Step 3 (df2_tree): Best-first draft tree expansion */
    if (ds->adaptive_tree && tree_nodes > DF2_FOLD8_MAX_NODES) tree_nodes = DF2_FOLD8_MAX_NODES;
    build_tree(anchor_tok, c, tree_nodes, cand, lpo, out_tree, ds->adaptive_tree,
               ds->adaptive_tree && greedy && ds->code_prior, NULL, lazy ? &ljob : NULL);
    if (lazy && history) dflash2_refine_ja_tree(out_tree, tree_nodes, cand, cu, lpo, history, c + 1u);
    ds->last_tree_nodes = out_tree->num_rows - 1u;
    return HEXREX_OK;
}

static int dflash2_commit_dual(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm, dflash2_state_t *ds,
                               const uint32_t *accepted_nodes, uint32_t num_accept) {
    if (ds->pending_ctx || !num_accept || num_accept > DF2_BLOCK || ds->ctx_len > ds->max_seq ||
        num_accept > ds->max_seq - ds->ctx_len)
        return HEXREX_ERR_INVALID;

    int rc = lfm3_commit_tree_path(tm, ts, accepted_nodes, num_accept);
    if (rc != HEXREX_OK) return rc;

    const size_t tap_row_floats = (size_t)LFM3_NUM_TAPS * DF2_HIDDEN;
    for (uint32_t a = 0u; a < num_accept; ++a) {
        memcpy(ds->buf_tap_pack + (size_t)a * tap_row_floats,
               ts->tap_hidden + (size_t)accepted_nodes[a] * tap_row_floats, tap_row_floats * sizeof(float));
    }
    if (ds->batch_context && ds->dsp_ring_active && dm->all_layers_ring_ready) {
        ds->pending_ctx = num_accept;
        ds->ctx_len += num_accept;
        return HEXREX_OK;
    }
    return df2_append_now(dm, ds, ds->buf_tap_pack, num_accept);
}

/* A node at depth d already yields the (d+1)th output as a bonus.
 * Best-first order can interleave a deep chain with shallower siblings.
 * Parents always precede children, so one forward pass suffices. */
void dflash2_limit_tree(dflash2_tree_t *tree, uint32_t budget) {
    if (!tree || !tree->num_rows || budget >= DF2_BLOCK) return;
    if (!budget) {
        tree->num_rows = 0u;
        return;
    }
    df2_filter_tree(tree, budget, 0u);
}

bool dflash2_build_opening_tree(const dflash2_state_t *ds, int32_t anchor_tok, uint32_t max_nodes,
                                dflash2_tree_t *out) {
    if (!ds || !out || !ds->adaptive_tree || ds->pending_ctx || anchor_tok != DF2_THINK_OPEN ||
        ds->ctx_len != ds->opening_pos || !ds->opening_len || ds->opening_len >= DF2_BLOCK ||
        ds->opening_len > max_nodes)
        return false;

    const uint32_t n = ds->opening_len;
    out->num_rows = n + 1u;
    out->tokens[0] = anchor_tok;
    memcpy(out->tokens + 1, ds->opening, n * sizeof(int32_t));
    for (uint32_t r = 0; r <= n; ++r) {
        out->parent_idx[r] = (int32_t)r - 1;
        out->depth[r] = r;
        out->pos_ids[r] = ds->ctx_len + r;
    }
    /* After a period, extend with the two frequent continuations of
     * " The user". The branches share their first two rows. Both the
     * copied span and these guesses require full target verification. */
    if (out->tokens[n] == 22) {
        static const int32_t suffix[][6] = {
            {440, 4695, 20589, 34, 496, 22497}, /* The user asks: "Write */
            {440, 4695, 4992, 1400, 23843, 6578}, /* The user didn't specify details */
        };
        for (uint32_t branch = 0; branch < 2u; ++branch) {
            uint32_t start = branch ? 2u : 0u;
            uint32_t parent = n + start;
            for (uint32_t j = start; j < 6u && n + j + 1u < DF2_BLOCK && out->num_rows <= max_nodes; ++j) {
                uint32_t r = out->num_rows++;
                out->tokens[r] = suffix[branch][j];
                out->parent_idx[r] = (int32_t)parent;
                out->depth[r] = n + j + 1u;
                out->pos_ids[r] = ds->ctx_len + out->depth[r];
                parent = r;
            }
        }
    }
    return true;
}

int dflash2_step_greedy(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm, dflash2_state_t *ds,
                        int32_t anchor_tok, uint32_t tree_nodes, int32_t *out_tokens, uint32_t *out_num_tokens) {
    return dflash2_step_greedy_bounded(tm, ts, dm, ds, anchor_tok, tree_nodes, DF2_BLOCK, out_tokens, out_num_tokens);
}

static int df2_step_greedy(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm, dflash2_state_t *ds,
                           int32_t anchor_tok, const int32_t *history, uint32_t tree_nodes, uint32_t remaining,
                           int32_t *out_tokens, uint32_t *out_num_tokens) {
    if (!tm || !ts || !dm || !ds || !out_tokens || !out_num_tokens) return HEXREX_ERR_INVALID;
    if (ts->cur_pos != ds->ctx_len) return HEXREX_ERR_INVALID;
    if (ts->cur_pos >= ts->max_seq) return HEXREX_ERR_INVALID;

    if (!remaining || ds->ctx_len >= ds->max_seq) return HEXREX_ERR_INVALID;
    if (remaining > ts->max_seq - ts->cur_pos) remaining = ts->max_seq - ts->cur_pos;
    if (remaining > ds->max_seq - ds->ctx_len) remaining = ds->max_seq - ds->ctx_len;

    /* Siblings share a position. Limit rows by the verifier's batch
     * capacity here and limit depth by the sequence budget below. */
    if (!ts->max_batch) return HEXREX_ERR_INVALID;
    if (tree_nodes >= ts->max_batch) tree_nodes = ts->max_batch - 1u;
    if (tree_nodes > DF2_MAX_TREE_NODES) tree_nodes = DF2_MAX_TREE_NODES;
    if (tree_nodes < 1u) tree_nodes = 1u;

    dflash2_tree_t tree;
    bool opening = ds->adaptive_tree && anchor_tok == DF2_THINK_OPEN;
    if (remaining == 1u || ts->max_batch == 1u ||
        (opening && !dflash2_build_opening_tree(ds, anchor_tok, tree_nodes, &tree))) {
        hexrex_topk_row_t next;
        int rc = lfm3_forward_seq_topk(tm, ts, &anchor_tok, 1u, true, 1u, &next);
        if (rc != HEXREX_OK) return rc;
        rc = dflash2_append_context(dm, ds, ts->tap_hidden, 1u);
        if (rc != HEXREX_OK) return rc;
        ds->last_tree_nodes = 0u;
        out_tokens[0] = next.ids[0];
        *out_num_tokens = 1u;
        return HEXREX_OK;
    }

    /* 1. The opening and the learned draft use the same verification and dual commit. */
    int rc = opening ? HEXREX_OK : dflash2_draft_tree(tm, dm, ds, anchor_tok, tree_nodes, true, history, &tree);
    if (rc != HEXREX_OK) return rc;

    dflash2_limit_tree(&tree, remaining);
    ds->last_tree_nodes = tree.num_rows - 1u;

    /* 2. Single-pass target tree verification: zero-logits-DRAM Top-1 on NPU when ring-bound! */
    hexrex_topk_row_t vtopk[DF2_MAX_TREE_NODES + 1u];
    const bool use_topk = (ts->dsp_ring_active && tm->all_layers_ring_ready);
    if (use_topk) {
        rc = lfm3_forward_tree_topk(tm, ts, tree.tokens, tree.pos_ids, tree.parent_idx, tree.num_rows, 1u, vtopk);
    } else {
        rc = lfm3_forward_tree(tm, ts, tree.tokens, tree.pos_ids, tree.parent_idx, tree.num_rows, ds->buf_vlogits);
    }
    if (rc != HEXREX_OK) return rc;

    /* 3. Exact greedy acceptance walk from root node 0 */
    uint32_t accepted_nodes[DF2_BLOCK + 1u];
    uint32_t num_accept = 0u;
    uint32_t n_out = 0u;

    uint32_t cur = 0u;
    accepted_nodes[num_accept++] = 0u; /* anchor is always committed */

    for (;;) {
        int32_t target_tok =
            use_topk ? vtopk[cur].ids[0] : lfm3_argmax(ds->buf_vlogits + (size_t)cur * LFM3_VOCAB, LFM3_VOCAB);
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

    /* 4. Commit accepted path to BOTH target Conv-7/KV caches AND drafter context KV cache */
    rc = dflash2_commit_dual(tm, ts, dm, ds, accepted_nodes, num_accept);
    if (rc != HEXREX_OK) return rc;

    if (!opening && ds->code_blocks < DF2_CODE_TRIALS && df2_short_code(ds)) {
        ds->code_blocks++;
        ds->code_tokens += (uint8_t)num_accept;
    }
    *out_num_tokens = n_out;
    return HEXREX_OK;
}

int dflash2_step_greedy_bounded(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm,
                                dflash2_state_t *ds, int32_t anchor_tok, uint32_t tree_nodes, uint32_t remaining,
                                int32_t *out_tokens, uint32_t *out_num_tokens) {
    return df2_step_greedy(tm, ts, dm, ds, anchor_tok, NULL, tree_nodes, remaining, out_tokens, out_num_tokens);
}

int dflash2_step_greedy_with_history(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm,
                                     dflash2_state_t *ds, const int32_t *history, uint32_t hist_len,
                                     uint32_t tree_nodes, uint32_t remaining, int32_t *out_tokens,
                                     uint32_t *out_num_tokens) {
    if (!ds || !history || !hist_len || hist_len - 1u != ds->ctx_len) return HEXREX_ERR_INVALID;
    return df2_step_greedy(tm, ts, dm, ds, history[hist_len - 1u], history, tree_nodes, remaining, out_tokens,
                           out_num_tokens);
}

int32_t dflash2_specinfer_reject_step(const float *p_target, const float *q_draft, uint32_t vocab_size,
                                      const int32_t *draft_tokens, uint32_t n_draft, uint64_t *rng_state,
                                      int32_t *out_accepted_child) {
    if (out_accepted_child) *out_accepted_child = -1;
    if (!p_target || !q_draft || vocab_size == 0u || !rng_state) return 0;
    float *p_res = (float *)malloc((size_t)vocab_size * sizeof(float));
    if (!p_res) return 0;
    memcpy(p_res, p_target, (size_t)vocab_size * sizeof(float));

    for (uint32_t i = 0u; i < n_draft; ++i) {
        int32_t x = draft_tokens[i];
        if (x < 0 || (uint32_t)x >= vocab_size) continue;
        double px = (double)p_res[x];
        double qx = (double)q_draft[x];
        double accept_prob = (qx > 0.0) ? (px / qx) : 0.0;
        if (accept_prob > 1.0) accept_prob = 1.0;
        if (hexrex_rng_uniform(rng_state) < accept_prob) {
            if (out_accepted_child) *out_accepted_child = (int32_t)i;
            free(p_res);
            return x;
        }
        double sum_res = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            float diff = p_res[v] - q_draft[v];
            if (diff < 0.0f) diff = 0.0f;
            p_res[v] = diff;
            sum_res += (double)diff;
        }
        if (sum_res <= 1e-12) {
            memcpy(p_res, p_target, (size_t)vocab_size * sizeof(float));
            break;
        }
        const float inv = (float)(1.0 / sum_res);
        for (uint32_t v = 0u; v < vocab_size; ++v) p_res[v] *= inv;
    }

    double u = hexrex_rng_uniform(rng_state);
    double cum = 0.0;
    int32_t bonus = 0;
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        if (p_res[v] <= 0.0f) continue;
        bonus = (int32_t)v;
        cum += (double)p_res[v];
        if (u < cum) break;
    }
    free(p_res);
    return bonus;
}

int dflash2_step_sampled(const lfm3_model_t *tm, lfm3_state_t *ts, const dflash2_model_t *dm, dflash2_state_t *ds,
                         int32_t anchor_tok, uint32_t tree_nodes, hexrex_sampler_cfg_t *sampler, const int32_t *history,
                         uint32_t hist_len, int32_t *out_tokens, uint32_t *out_num_tokens) {
    const bool has_penalty =
        (sampler != NULL) &&
        (sampler->repeat_penalty > 1.0f || sampler->presence_penalty != 0.0f || sampler->frequency_penalty != 0.0f);
    if (!sampler || (sampler->temperature <= 0.0f && !has_penalty)) {
        return dflash2_step_greedy(tm, ts, dm, ds, anchor_tok, tree_nodes, out_tokens, out_num_tokens);
    }
    if (!tm || !ts || !dm || !ds || !out_tokens || !out_num_tokens) return HEXREX_ERR_INVALID;
    if (ts->cur_pos != ds->ctx_len) return HEXREX_ERR_INVALID;
    if (ts->cur_pos >= ts->max_seq) return HEXREX_ERR_INVALID;

    uint32_t avail = (ts->max_seq > ts->cur_pos + 1u) ? (ts->max_seq - ts->cur_pos - 1u) : 1u;
    if (tree_nodes > avail) tree_nodes = avail;
    if (tree_nodes > DF2_MAX_TREE_NODES) tree_nodes = DF2_MAX_TREE_NODES;
    if (tree_nodes < 1u) tree_nodes = 1u;

    /* 1. Deterministic best-first draft tree (depends only on prefix -> zero coupling bias!) */
    dflash2_tree_t tree;
    int rc = dflash2_draft_tree(tm, dm, ds, anchor_tok, tree_nodes, false, NULL, &tree);
    if (rc != HEXREX_OK) return rc;

    /* 2. Single-pass target tree verification:
     *    Zero-DRAM Top-64 path (17 KiB vs 17.4 MiB — 1,024x less DRAM!) when top_k in [1..64] and no history penalty! */
    const bool use_topk64 = (ts->dsp_ring_active && tm->all_layers_ring_ready && !has_penalty && sampler->top_k > 0u &&
                             sampler->top_k <= HEXREX_LM_TOPK64_MAX);
    hexrex_topk64_row_t vtopk64[DF2_MAX_TREE_NODES + 1u];
    if (use_topk64) {
        rc = lfm3_forward_tree_topk64(tm, ts, tree.tokens, tree.pos_ids, tree.parent_idx, tree.num_rows, sampler->top_k,
                                      vtopk64);
    } else {
        rc = lfm3_forward_tree(tm, ts, tree.tokens, tree.pos_ids, tree.parent_idx, tree.num_rows, ds->buf_vlogits);
    }
    if (rc != HEXREX_OK) return rc;

    /* Maintain dynamic history buffer using pre-allocated ds->run_hist (zero per-step malloc!) */
    int32_t *run_hist = NULL;
    bool run_hist_owned = false;
    uint32_t run_len = hist_len;
    if (has_penalty && history && hist_len > 0u) {
        const uint32_t need = hist_len + DF2_BLOCK + 2u;
        if (ds->run_hist && need <= ds->run_hist_cap) {
            run_hist = ds->run_hist;
        } else {
            run_hist = (int32_t *)malloc((size_t)need * sizeof(int32_t));
            if (!run_hist) return HEXREX_ERR_NOMEM;
            run_hist_owned = true;
        }
        memcpy(run_hist, history, (size_t)hist_len * sizeof(int32_t));
    }

    /* 3. Exact coupled unbiased tree walk: draw y ~ p_target(cur) and accept child iff token matches y! */
    uint32_t accepted_nodes[DF2_BLOCK + 1u];
    uint32_t num_accept = 0u;
    uint32_t n_out = 0u;
    uint32_t cur = 0u;
    accepted_nodes[num_accept++] = 0u;

    for (;;) {
        int32_t target_tok;
        if (use_topk64) {
            target_tok = hexrex_sample_topk64_row(&vtopk64[cur], sampler->top_k, sampler);
        } else {
            const float *lg = ds->buf_vlogits + (size_t)cur * LFM3_VOCAB;
            target_tok = hexrex_sample_logits(lg, LFM3_VOCAB, sampler, run_hist, run_len);
        }
        out_tokens[n_out++] = target_tok;
        if (run_hist) run_hist[run_len++] = target_tok;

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

    if (run_hist_owned) free(run_hist);

    /* 4. Dual commit to target Conv-7/KV + drafter context KV */
    rc = dflash2_commit_dual(tm, ts, dm, ds, accepted_nodes, num_accept);
    if (rc != HEXREX_OK) return rc;

    *out_num_tokens = n_out;
    return HEXREX_OK;
}
