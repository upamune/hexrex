/*
 * hexrex_server.c — Standalone Pure-C11 Local HTTP/1.1 + SSE API Server & Embedded UI
 *
 * Targets Samsung Galaxy Z Fold8 Ultra (on-device 127.0.0.1) & Linux Host:
 *   - Zero external dependencies (pure POSIX sockets + C11 <stdatomic.h>)
 *   - Lock-free C11 SPSC ring buffer (include/hexrex_ring.h) bridging HTTP I/O
 *     and the dedicated LFM3-1.7B + DFlash2 / Hexagon v81 inference worker thread
 *   - OpenAI-compatible API for coding agents (pi, OpenCode, curl):
 *       * GET  /health
 *       * GET  /v1/models
 *       * GET  /metrics
 *       * POST /v1/chat/completions  (stream: true SSE & stream: false JSON)
 *           - Native LFM3 ChatML formatting (<|im_start|> / <|im_end|>)
 *           - <think>...</think> -> reasoning_content extraction
 *           - <tool_call><function=name><parameter=k>v</parameter></function></tool_call>
 *             -> OpenAI tool_calls JSON parsing
 *       * GET  /                     (Embedded dark-mode Chat + Live NPU Telemetry UI)
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include <signal.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#ifdef __ANDROID__
/* NDK r27 thermal.h uses the C++ short names in its C declarations. */
typedef enum AThermalStatus AThermalStatus;
typedef struct AThermalHeadroomThreshold AThermalHeadroomThreshold;
#include <android/thermal.h>
#endif
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#ifdef HEXREX_APP
#include <sys/un.h>
#endif
#include <sys/select.h>

#include "../include/hexrex_types.h"
#include "../include/hexrex_ring.h"
#include "../include/hexrex_fastrpc.h"
#include "../include/hexrex_tokenizer.h"
#include "../include/hexrex_lfm3.h"
#include "../include/hexrex_dflash2.h"
#include "../include/hexrex_qwen4.h"

#define SRV_MAX_REQ_BYTES (4 * 1024 * 1024)
#define SRV_MAX_GEN_TOKS  2048
#define SRV_MAX_STOPS     8
#define SRV_MAX_STOP_LEN  128
#define SRV_MAX_CLIENTS   32

#include "../include/hexrex_chat_ui.h"
#include "../include/hexrex_decode_stats.h"

/* ============================================================================
 * Server State + Lock-Free C11 SPSC Ring Worker + Multi-Turn Prefix Cache
 * ============================================================================ */
typedef struct {
    int count;
    char seq[SRV_MAX_STOPS][SRV_MAX_STOP_LEN];
    size_t len[SRV_MAX_STOPS];
} srv_stops_t;

typedef struct {
    int32_t *prompt_ids; /* Borrowed from srv_ctx_t.job_prompt_ids (cap = max_seq) */
    int n_prompt;
    int sys_prefix_toks;
    int max_tokens;
    int tree_nodes;
    bool cache_prompt;
    hexrex_sampler_cfg_t sampler;
    double prefill_tok_s;
    double decode_tok_s;
    double decode_cooling_s;
    double dflash2_accept;
    bool ja_draft;
    hexrex_answer_stats_t answer;
    int gen_count;
    int prefix_reused;
} srv_job_t;

typedef struct {
    hexrex_dsp_session_t *dsp;
    hexrex_tokenizer_t *tok;
    bool is_qwen4;
    lfm3_model_t model;
    lfm3_state_t state;
    dflash2_model_t draft;
    dflash2_state_t dstate;
    qwen4_model_t qmodel;
    qwen4_state_t qstate;
    bool use_draft;
    int tree_nodes;
    int max_seq;
    const char *model_id;

    /* Worker-exclusive exact KV + ShortConv-7 / GDN prefix cache (3 slots) */
    int32_t *kv_tokens;
    uint32_t kv_len;
    lfm3_prefix_snap_t snap_sys;
    lfm3_prefix_snap_t snap_turn;
    lfm3_prefix_snap_t snap_post;
    qwen4_prefix_snap_t qsnap_sys;
    qwen4_prefix_snap_t qsnap_turn;
    qwen4_prefix_snap_t qsnap_post;

    /* Lock-free C11 SPSC ring buffer (HTTP handler <-> Inference Worker) */
    hexrex_ring_shm_t *ring;
    int32_t *job_prompt_ids;  /* Dynamic [max_seq] buffer owned by ctx, guarded by req_mu */
    srv_job_t cur_job;
    pthread_mutex_t req_mu;   /* Serializes concurrent POST /chat/completions onto the SPSC ring */
    pthread_mutex_t stats_mu; /* Protects floating-point telemetry snapshots */
    pthread_mutex_t cli_mu;   /* Tracks detached HTTP client threads for clean shutdown */
    pthread_cond_t cli_cv;
    int active_clients;
    pthread_t worker_tid;
    _Atomic uint32_t prefilled;
    _Atomic bool cooling;
#ifdef __ANDROID__
    AThermalManager *thermal;
    double thermal_check;
#endif
    _Atomic int req_cancel; /* Set by HTTP thread if client disconnects or stop sequence triggers */

    /* Telemetry (atomic counters + mutex-guarded float rates for TSan-clean GET /metrics) */
    double last_prefill_tps;
    double last_decode_tps;
    double last_accept;
    _Atomic uint64_t total_requests;
    _Atomic uint64_t total_tokens;
    _Atomic uint64_t ring_ops;
    _Atomic uint64_t prefix_cache_hits;
    _Atomic uint64_t prefix_tokens_reused;
} srv_ctx_t;

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static bool ring_push_token(srv_ctx_t *ctx, uint32_t seq, int32_t tok_id, int32_t status) {
    hexrex_cpl_t cpl;
    memset(&cpl, 0, sizeof(cpl));
    cpl.seq = seq;
    cpl.status = status; /* 0 = token, 1 = EOF, -1 = error/cancelled */
    cpl.checksum = (uint32_t)tok_id;
    while (!hexrex_ring_cq_push(ctx->ring, &cpl)) {
        if (atomic_load_explicit(&ctx->ring->shutdown, memory_order_acquire) != 0u ||
            (status == 0 && atomic_load_explicit(&ctx->req_cancel, memory_order_acquire) != 0)) {
            return false;
        }
        struct timespec ts = {0, 50000}; /* 50 us backoff if ring full */
        nanosleep(&ts, NULL);
    }
    atomic_fetch_add_explicit(&ctx->ring_ops, 1u, memory_order_relaxed);
    return true;
}

static uint32_t srv_snap_match_len(const lfm3_prefix_snap_t *s, const int32_t *kv_tokens, uint32_t kv_len,
                                   const int32_t *prompt, uint32_t n_prompt, bool allow_exact) {
    if (!s || !s->valid || !s->tokens || s->cur_pos == 0u || s->cur_pos > kv_len || s->cur_pos > n_prompt) return 0u;
    if (s->cur_pos == n_prompt && (!allow_exact || !s->has_last_logits || !s->last_logits)) return 0u;
    if (memcmp(kv_tokens, s->tokens, (size_t)s->cur_pos * sizeof(int32_t)) != 0) return 0u;
    if (memcmp(prompt, s->tokens, (size_t)s->cur_pos * sizeof(int32_t)) != 0) return 0u;
    return s->cur_pos;
}

static uint32_t srv_qsnap_match_len(const qwen4_prefix_snap_t *s, const int32_t *kv_tokens, uint32_t kv_len,
                                    const int32_t *prompt, uint32_t n_prompt, bool allow_exact) {
    if (!s || !s->valid || !s->tokens || s->cur_pos == 0u || s->cur_pos > kv_len || s->cur_pos > n_prompt) return 0u;
    if (s->cur_pos == n_prompt && (!allow_exact || !s->has_last_logits || !s->last_logits)) return 0u;
    if (memcmp(kv_tokens, s->tokens, (size_t)s->cur_pos * sizeof(int32_t)) != 0) return 0u;
    if (memcmp(prompt, s->tokens, (size_t)s->cur_pos * sizeof(int32_t)) != 0) return 0u;
    return s->cur_pos;
}

/* Keep a long prefill interruptible, including while Android requests cooling. */
static bool srv_can_run(srv_ctx_t *ctx) {
    while (!g_stop && !atomic_load_explicit(&ctx->req_cancel, memory_order_acquire) &&
           !atomic_load_explicit(&ctx->ring->shutdown, memory_order_acquire)) {
#ifdef __ANDROID__
        if (ctx->thermal && hexrex_now_sec() >= ctx->thermal_check) {
            bool hot = AThermal_getCurrentThermalStatus(ctx->thermal) >= ATHERMAL_STATUS_SEVERE;
#ifdef HEXREX_APP
            /* The UI and engine are separate processes. Recheck the private
             * flag even during a pause so the switch takes effect in flight. */
            if (hot && access("thermal-pause.disabled", F_OK) == 0) hot = false;
#endif
            atomic_store(&ctx->cooling, hot);
            ctx->thermal_check = hexrex_now_sec() + 1.0;
        }
        if (atomic_load(&ctx->cooling)) {
            struct timespec ts = {0, 100000000};
            double before = hexrex_now_sec();
            nanosleep(&ts, NULL);
            ctx->cur_job.decode_cooling_s += hexrex_now_sec() - before;
            continue;
        }
#endif
        return true;
    }
    return false;
}

static int srv_lfm3_prefill_range(srv_ctx_t *ctx, const int32_t *ids, uint32_t start, uint32_t count,
                                  float *out_logits) {
    const uint32_t end = start + count;
    const bool resident = end <= ctx->state.resident_seq;
    for (uint32_t pos = start; pos < end;) {
        if (!srv_can_run(ctx)) return HEXREX_ERR_INVALID;
        if (pos == ctx->state.max_seq) {
            int rc = lfm3_state_page_kv(&ctx->state, (uint32_t)ctx->max_seq);
            if (rc != HEXREX_OK) return rc;
        }
        uint32_t n = end - pos;
        if (n > ctx->state.max_batch) n = ctx->state.max_batch;
        if (n > ctx->state.max_seq - pos) n = ctx->state.max_seq - pos;
        float *dst = pos + n == end ? out_logits : NULL;
        int rc;
        if (resident && ctx->use_draft) {
            rc = dflash2_prefill_and_prime(&ctx->model, &ctx->state, &ctx->draft, &ctx->dstate, ids + pos, n, dst);
        } else {
            rc = lfm3_forward_seq(&ctx->model, &ctx->state, ids + pos, n, false, false, dst);
        }
        if (rc != HEXREX_OK) return rc;
        pos += n;
        atomic_store(&ctx->prefilled, pos);
    }
    if (resident && ctx->kv_tokens) {
        memcpy(ctx->kv_tokens + start, ids + start, (size_t)count * sizeof(int32_t));
        ctx->kv_len = end;
    }
    return HEXREX_OK;
}

static int srv_qwen4_prefill_range(srv_ctx_t *ctx, const int32_t *ids, uint32_t start, uint32_t count,
                                   float *out_logits) {
    if (count == 0u) return HEXREX_OK;
    int rc = qwen4_forward_seq(&ctx->qmodel, &ctx->qstate, ids + start, count, out_logits);
    if (rc != HEXREX_OK) return rc;
    if (ctx->kv_tokens && start + count <= (uint32_t)ctx->max_seq) {
        memcpy(ctx->kv_tokens + start, ids + start, (size_t)count * sizeof(int32_t));
        ctx->kv_len = start + count;
    }
    return HEXREX_OK;
}

static void *inference_worker_main(void *arg) {
    srv_ctx_t *ctx = (srv_ctx_t *)arg;
    const uint32_t vocab_sz = ctx->is_qwen4 ? ctx->qmodel.vocab_size : LFM3_VOCAB;
    const size_t hist_cap = (size_t)ctx->max_seq * 2u + 64u;
    float *logits = (float *)malloc((size_t)vocab_sz * sizeof(float));
    int32_t *hist = (int32_t *)malloc(hist_cap * sizeof(int32_t));
    int32_t eos_id = hexrex_tok_eos_id(ctx->tok);
    const int32_t think_open = hexrex_tok_find_id(ctx->tok, "<think>");
    const int32_t think_close = hexrex_tok_find_id(ctx->tok, "</think>");
    atomic_store_explicit(&ctx->ring->dsp_ready, 1u, memory_order_release);

    while (!atomic_load_explicit(&ctx->ring->shutdown, memory_order_acquire)) {
        hexrex_cmd_t cmd;
        if (!hexrex_ring_sq_pop(ctx->ring, &cmd)) {
            struct timespec ts = {0, 200000}; /* 200 us idle poll */
            nanosleep(&ts, NULL);
            continue;
        }
        atomic_fetch_add_explicit(&ctx->ring_ops, 1u, memory_order_relaxed);
        srv_job_t *job = &ctx->cur_job;
        if (!logits || !hist || !job->prompt_ids) {
            ring_push_token(ctx, cmd.seq, 0, -1);
            continue;
        }

        const bool has_penalty = (job->sampler.repeat_penalty > 1.0f || job->sampler.presence_penalty != 0.0f ||
                                  job->sampler.frequency_penalty != 0.0f);
        job->ja_draft = false;
        const bool greedy = (job->sampler.temperature <= 0.0f && !has_penalty);
        uint32_t hist_len = (uint32_t)job->n_prompt;
        if (hist_len > hist_cap) hist_len = (uint32_t)hist_cap;
        memcpy(hist, job->prompt_ids, (size_t)hist_len * sizeof(int32_t));

        double t_pre0 = hexrex_now_sec();
        int rc = HEXREX_OK;
        int32_t next_tok = 0;

        if (ctx->is_qwen4) {
            /* Exact Multi-Turn GDN + Full-Attn KV Prefix Cache lookup for Qwen4 */
            const qwen4_prefix_snap_t *qbest = NULL;
            uint32_t matched = 0u;
            if (job->cache_prompt && ctx->kv_tokens) {
                const qwen4_prefix_snap_t *qcands[3] = {&ctx->qsnap_sys, &ctx->qsnap_turn, &ctx->qsnap_post};
                for (int ci = 0; ci < 3; ++ci) {
                    uint32_t ml = srv_qsnap_match_len(qcands[ci], ctx->kv_tokens, ctx->kv_len, job->prompt_ids,
                                                      (uint32_t)job->n_prompt, true);
                    if (ml > matched) {
                        matched = ml;
                        qbest = qcands[ci];
                    }
                }
            }
            if (qbest && matched > 0u) {
                const bool exact_hit = (matched == (uint32_t)job->n_prompt);
                (void)qwen4_state_restore_snap(&ctx->qmodel, &ctx->qstate, qbest);
                if (exact_hit && qbest->has_last_logits && qbest->last_logits) {
                    memcpy(logits, qbest->last_logits, (size_t)vocab_sz * sizeof(float));
                }
                ctx->kv_len = matched;
                job->prefix_reused = (int)matched;
                atomic_fetch_add_explicit(&ctx->prefix_cache_hits, 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&ctx->prefix_tokens_reused, (uint64_t)matched, memory_order_relaxed);
            } else {
                qwen4_state_reset(&ctx->qstate, &ctx->qmodel);
                ctx->kv_len = 0u;
                matched = 0u;
            }

            uint32_t cur = matched;
            const uint32_t n_prompt = (uint32_t)job->n_prompt;
            if (job->cache_prompt && job->sys_prefix_toks > 0 && (uint32_t)job->sys_prefix_toks > cur &&
                (uint32_t)job->sys_prefix_toks < n_prompt) {
                uint32_t sys_len = (uint32_t)job->sys_prefix_toks;
                rc = srv_qwen4_prefill_range(ctx, job->prompt_ids, cur, sys_len - cur, NULL);
                if (rc == HEXREX_OK) {
                    (void)qwen4_state_save_snap(&ctx->qmodel, &ctx->qstate, job->prompt_ids, sys_len, NULL,
                                                &ctx->qsnap_sys);
                    cur = sys_len;
                }
            }
            if (rc == HEXREX_OK && cur < n_prompt) {
                if (greedy && !job->cache_prompt) {
                    hexrex_topk_row_t tk;
                    rc = qwen4_forward_seq_topk(&ctx->qmodel, &ctx->qstate, job->prompt_ids + cur, n_prompt - cur, 1u,
                                                &tk);
                    if (rc == HEXREX_OK) {
                        if (ctx->kv_tokens && n_prompt <= (uint32_t)ctx->max_seq) {
                            memcpy(ctx->kv_tokens + cur, job->prompt_ids + cur, (size_t)(n_prompt - cur) * 4u);
                            ctx->kv_len = n_prompt;
                        }
                        next_tok = tk.ids[0];
                    }
                } else {
                    rc = srv_qwen4_prefill_range(ctx, job->prompt_ids, cur, n_prompt - cur, logits);
                    if (rc == HEXREX_OK && job->cache_prompt) {
                        (void)qwen4_state_save_snap(&ctx->qmodel, &ctx->qstate, job->prompt_ids, n_prompt, logits,
                                                    &ctx->qsnap_turn);
                    }
                    if (rc == HEXREX_OK) {
                        next_tok = greedy ? lfm3_argmax(logits, vocab_sz)
                                          : hexrex_sample_logits(logits, vocab_sz, &job->sampler, hist, hist_len);
                    }
                }
            } else if (rc == HEXREX_OK) {
                next_tok = greedy ? lfm3_argmax(logits, vocab_sz)
                                  : hexrex_sample_logits(logits, vocab_sz, &job->sampler, hist, hist_len);
            }
        } else if (hist_len > ctx->state.resident_seq) {
            /* Use the target alone for long prompts. Fill the resident prefix
             * in ordinary batches before paging the same FP16 rows. */
            ctx->kv_len = 0;
            lfm3_state_reset(&ctx->state);
            if (ctx->use_draft) dflash2_state_reset(&ctx->dstate);
            rc = srv_lfm3_prefill_range(ctx, hist, 0u, hist_len, logits);
            if (rc == HEXREX_OK)
                next_tok = greedy ? lfm3_argmax(logits, vocab_sz)
                                  : hexrex_sample_logits(logits, vocab_sz, &job->sampler, hist, hist_len);
        } else {
            /* Exact Multi-Turn KV + ShortConv-7 Prefix Cache lookup (zero stale KV!) */
            const lfm3_prefix_snap_t *best = NULL;
            uint32_t matched = 0u;
            if (job->cache_prompt && ctx->kv_tokens) {
                const lfm3_prefix_snap_t *cands[3] = {&ctx->snap_sys, &ctx->snap_turn, &ctx->snap_post};
                for (int ci = 0; ci < 3; ++ci) {
                    uint32_t ml = srv_snap_match_len(cands[ci], ctx->kv_tokens, ctx->kv_len, job->prompt_ids,
                                                     (uint32_t)job->n_prompt, true);
                    if (ml > matched) {
                        matched = ml;
                        best = cands[ci];
                    }
                }
            }

            if (best && matched > 0u) {
                const bool exact_hit = (matched == (uint32_t)job->n_prompt);
                (void)lfm3_state_restore_snap(&ctx->model, &ctx->state, best);
                if (exact_hit && best->has_last_logits && best->last_logits) {
                    memcpy(logits, best->last_logits, LFM3_VOCAB * sizeof(float));
                }
                if (ctx->use_draft) dflash2_state_truncate(&ctx->dstate, matched);
                ctx->kv_len = matched;
                job->prefix_reused = (int)matched;
                atomic_fetch_add_explicit(&ctx->prefix_cache_hits, 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&ctx->prefix_tokens_reused, (uint64_t)matched, memory_order_relaxed);
            } else {
                lfm3_state_reset(&ctx->state);
                if (ctx->use_draft) dflash2_state_reset(&ctx->dstate);
                ctx->kv_len = 0u;
                matched = 0u;
            }

            uint32_t cur = matched;
            const uint32_t n_prompt = (uint32_t)job->n_prompt;
            if (ctx->use_draft)
                job->ja_draft = dflash2_prepare_request(&ctx->dstate, job->prompt_ids, n_prompt, greedy);
            if (job->cache_prompt && job->sys_prefix_toks > 0 && (uint32_t)job->sys_prefix_toks > cur &&
                (uint32_t)job->sys_prefix_toks < n_prompt) {
                uint32_t sys_len = (uint32_t)job->sys_prefix_toks;
                rc = srv_lfm3_prefill_range(ctx, job->prompt_ids, cur, sys_len - cur, NULL);
                if (rc == HEXREX_OK) {
                    (void)lfm3_state_save_snap(&ctx->model, &ctx->state, job->prompt_ids, sys_len, NULL,
                                               &ctx->snap_sys);
                    cur = sys_len;
                }
            }
            if (rc == HEXREX_OK && cur < n_prompt) {
                rc = srv_lfm3_prefill_range(ctx, job->prompt_ids, cur, n_prompt - cur, logits);
                if (rc == HEXREX_OK && job->cache_prompt) {
                    (void)lfm3_state_save_snap(&ctx->model, &ctx->state, job->prompt_ids, n_prompt, logits,
                                               &ctx->snap_turn);
                }
            }
            if (rc == HEXREX_OK) {
                next_tok = greedy ? lfm3_argmax(logits, LFM3_VOCAB)
                                  : hexrex_sample_logits(logits, LFM3_VOCAB, &job->sampler, hist, hist_len);
            }
        }

        double pre_sec = hexrex_now_sec() - t_pre0;
        job->prefill_tok_s = (job->n_prompt - job->prefix_reused) / (pre_sec > 1e-9 ? pre_sec : 1e-9);

        if (rc != HEXREX_OK) {
            if (ctx->state.paged) lfm3_state_reset(&ctx->state);
            ctx->kv_len = 0;
            ring_push_token(ctx, cmd.seq, 0, -1);
            continue;
        }

        int n_gen = 0;
        bool cancelled = atomic_load_explicit(&ctx->req_cancel, memory_order_acquire) != 0;
        if (!cancelled && next_tok != eos_id && job->max_tokens > 0) {
            if (!ring_push_token(ctx, cmd.seq, next_tok, 0)) {
                cancelled = true;
            } else {
                if (hist_len < hist_cap) hist[hist_len++] = next_tok;
                n_gen++;
            }
        }

        hexrex_answer_clock_t answer = {.thinking = next_tok == think_open};
        /* Exclude prefill pauses from this counter. Decode throughput
         * always includes wall time spent waiting for Android to cool. */
        job->decode_cooling_s = 0;
        double t_dec0 = hexrex_now_sec(), step_begin = t_dec0;
        uint32_t cycles = 0u, accepted = 0u;
        while (!cancelled && n_gen < job->max_tokens && next_tok != eos_id) {
            uint32_t before = hist_len;
            if (!srv_can_run(ctx)) {
                cancelled = true;
                break;
            }
            if (!ctx->is_qwen4 && ctx->state.cur_pos == ctx->state.max_seq) {
                rc = lfm3_state_page_kv(&ctx->state, (uint32_t)ctx->max_seq);
                if (rc != HEXREX_OK) break;
            }
            if (ctx->is_qwen4) {
                uint32_t pos_before = ctx->qstate.cur_pos;
                int32_t fed = next_tok;
                if (greedy) {
                    hexrex_topk_row_t tk;
                    rc = qwen4_forward_seq_topk(&ctx->qmodel, &ctx->qstate, &fed, 1u, 1u, &tk);
                    next_tok = tk.ids[0];
                } else {
                    rc = qwen4_forward_seq(&ctx->qmodel, &ctx->qstate, &fed, 1u, logits);
                    if (rc == HEXREX_OK) {
                        next_tok = hexrex_sample_logits(logits, vocab_sz, &job->sampler, hist, hist_len);
                    }
                }
                if (rc != HEXREX_OK) break;
                if (ctx->kv_tokens && pos_before < (uint32_t)ctx->max_seq) {
                    ctx->kv_tokens[pos_before] = fed;
                    ctx->kv_len = ctx->qstate.cur_pos;
                }
                if (next_tok == eos_id) break;
                if (!ring_push_token(ctx, cmd.seq, next_tok, 0)) {
                    cancelled = true;
                    break;
                }
                if (hist_len < hist_cap) hist[hist_len++] = next_tok;
                n_gen++;
            } else if (ctx->use_draft && !ctx->state.paged) {
                int32_t chunk[32];
                uint32_t n_acc = 0u;
                uint32_t pos_before = ctx->state.cur_pos;
                int32_t anchor = next_tok;
                if (greedy) {
                    rc = dflash2_step_greedy_with_history(&ctx->model, &ctx->state, &ctx->draft, &ctx->dstate, hist,
                                                          hist_len, (uint32_t)job->tree_nodes,
                                                          (uint32_t)(job->max_tokens - n_gen), chunk, &n_acc);
                } else {
                    rc = dflash2_step_sampled(&ctx->model, &ctx->state, &ctx->draft, &ctx->dstate, anchor,
                                              (uint32_t)job->tree_nodes, &job->sampler, hist, hist_len, chunk, &n_acc);
                }
                if (rc == HEXREX_OK && !n_acc) rc = HEXREX_ERR_INVALID;
                if (rc != HEXREX_OK) break;
                uint32_t n_comm = (ctx->state.cur_pos > pos_before) ? (ctx->state.cur_pos - pos_before) : 0u;
                if (ctx->kv_tokens && n_comm > 0u) {
                    if (pos_before < (uint32_t)ctx->max_seq) ctx->kv_tokens[pos_before] = anchor;
                    for (uint32_t ci = 1u; ci < n_comm && (pos_before + ci) < (uint32_t)ctx->max_seq; ++ci) {
                        ctx->kv_tokens[pos_before + ci] = chunk[ci - 1u];
                    }
                    ctx->kv_len = ctx->state.cur_pos;
                }
                cycles++;
                for (uint32_t a = 0u; a < n_acc && n_gen < job->max_tokens; ++a) {
                    next_tok = chunk[a];
                    if (next_tok == eos_id) break;
                    if (!ring_push_token(ctx, cmd.seq, next_tok, 0)) {
                        cancelled = true;
                        break;
                    }
                    if (hist_len < hist_cap) hist[hist_len++] = next_tok;
                    n_gen++;
                    accepted++;
                }
            } else {
                uint32_t pos_before = ctx->state.cur_pos;
                int32_t fed = next_tok;
                if (greedy) {
                    hexrex_topk_row_t tk;
                    rc = lfm3_forward_seq_topk(&ctx->model, &ctx->state, &fed, 1u, false, 1u, &tk);
                    next_tok = tk.ids[0];
                } else {
                    rc = lfm3_forward_seq(&ctx->model, &ctx->state, &fed, 1u, false, false, logits);
                    if (rc == HEXREX_OK) {
                        next_tok = hexrex_sample_logits(logits, LFM3_VOCAB, &job->sampler, hist, hist_len);
                    }
                }
                if (rc != HEXREX_OK) break;
                if (ctx->kv_tokens && pos_before < (uint32_t)ctx->max_seq) {
                    ctx->kv_tokens[pos_before] = fed;
                    ctx->kv_len = ctx->state.cur_pos;
                }
                if (next_tok == eos_id) break;
                if (!ring_push_token(ctx, cmd.seq, next_tok, 0)) {
                    cancelled = true;
                    break;
                }
                if (hist_len < hist_cap) hist[hist_len++] = next_tok;
                n_gen++;
            }
            double step_end = hexrex_now_sec();
            hexrex_answer_step(&answer, hist + before, hist_len - before, think_open, think_close, step_begin,
                               step_end);
            step_begin = step_end;
        }

        /* Keep the drafter's physical KV up to date even if generation was cancelled. */
        if (ctx->state.paged) {
            lfm3_state_reset(&ctx->state);
            if (ctx->use_draft) dflash2_state_reset(&ctx->dstate);
            ctx->kv_len = 0;
        } else if (!ctx->is_qwen4 && ctx->use_draft && rc == HEXREX_OK) {
            rc = dflash2_flush_context(&ctx->draft, &ctx->dstate);
        }
        if (rc != HEXREX_OK) {
            ctx->kv_len = 0u;
            ring_push_token(ctx, cmd.seq, 0, -1);
            continue;
        }
        if (!cancelled && job->cache_prompt && ctx->kv_tokens) {
            if (ctx->is_qwen4) {
                if (ctx->kv_len > (uint32_t)job->n_prompt && ctx->kv_len == ctx->qstate.cur_pos) {
                    (void)qwen4_state_save_snap(&ctx->qmodel, &ctx->qstate, ctx->kv_tokens, ctx->kv_len, NULL,
                                                &ctx->qsnap_post);
                }
            } else {
                if (ctx->kv_len > (uint32_t)job->n_prompt && ctx->kv_len == ctx->state.cur_pos) {
                    (void)lfm3_state_save_snap(&ctx->model, &ctx->state, ctx->kv_tokens, ctx->kv_len, NULL,
                                               &ctx->snap_post);
                }
            }
        }

        double end = hexrex_now_sec();
        double dec_sec = end - t_dec0;
        job->answer = hexrex_answer_finish(&answer, end);
        job->gen_count = n_gen;
        job->decode_tok_s = (n_gen > 1 ? (n_gen - 1) : 0) / (dec_sec > 1e-9 ? dec_sec : 1e-9);
        job->dflash2_accept = cycles ? ((double)accepted / (double)cycles) : 1.0;

        pthread_mutex_lock(&ctx->stats_mu);
        ctx->last_prefill_tps = job->prefill_tok_s;
        ctx->last_decode_tps = job->decode_tok_s;
        ctx->last_accept = job->dflash2_accept;
        pthread_mutex_unlock(&ctx->stats_mu);
        atomic_fetch_add_explicit(&ctx->total_requests, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&ctx->total_tokens, (uint64_t)n_gen, memory_order_relaxed);

        /* Signal completion (status = 1) */
        ring_push_token(ctx, cmd.seq, next_tok == eos_id ? 1 : 0, 1);
    }
    free(hist);
    free(logits);
    return NULL;
}

/* ============================================================================
 * Dynamic String Builder & Hardened JSON Helpers
 * ============================================================================ */
typedef struct {
    char *data;
    size_t len;
    size_t cap;
} sbuf_t;

static void sb_init(sbuf_t *b, size_t cap) {
    b->cap = cap < 256u ? 256u : cap;
    b->data = (char *)malloc(b->cap);
    b->len = 0u;
    if (b->data)
        b->data[0] = '\0';
    else
        b->cap = 0u;
}

static void sb_append_n(sbuf_t *b, const char *s, size_t n) {
    if (!b->data || !s || n == 0u) return;
    if (b->len + n + 1u > b->cap) {
        size_t ncap = b->cap * 2u;
        while (ncap < b->len + n + 1u) {
            if (ncap > (SIZE_MAX / 2u)) return;
            ncap *= 2u;
        }
        char *p = (char *)realloc(b->data, ncap);
        if (!p) return;
        b->data = p;
        b->cap = ncap;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void sb_append(sbuf_t *b, const char *s) {
    if (s) sb_append_n(b, s, strlen(s));
}

static void sb_append_utf8(sbuf_t *b, uint32_t cp) {
    char u[4];
    if (cp < 0x80u) {
        u[0] = (char)cp;
        sb_append_n(b, u, 1u);
    } else if (cp < 0x800u) {
        u[0] = (char)(0xC0u | (cp >> 6));
        u[1] = (char)(0x80u | (cp & 0x3Fu));
        sb_append_n(b, u, 2u);
    } else if (cp < 0x10000u) {
        u[0] = (char)(0xE0u | (cp >> 12));
        u[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        u[2] = (char)(0x80u | (cp & 0x3Fu));
        sb_append_n(b, u, 3u);
    } else if (cp <= 0x10FFFFu) {
        u[0] = (char)(0xF0u | (cp >> 18));
        u[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        u[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        u[3] = (char)(0x80u | (cp & 0x3Fu));
        sb_append_n(b, u, 4u);
    }
}

static void sb_append_json_escaped(sbuf_t *b, const char *s, size_t n) {
    if (!s) return;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"')
            sb_append_n(b, "\\\"", 2);
        else if (c == '\\')
            sb_append_n(b, "\\\\", 2);
        else if (c == '\n')
            sb_append_n(b, "\\n", 2);
        else if (c == '\r')
            sb_append_n(b, "\\r", 2);
        else if (c == '\t')
            sb_append_n(b, "\\t", 2);
        else if (c < 0x20) {
            char tmp[8];
            int k = snprintf(tmp, sizeof(tmp), "\\u%04x", c);
            sb_append_n(b, tmp, (size_t)k);
        } else {
            sb_append_n(b, (const char *)&c, 1);
        }
    }
}

static void sb_free(sbuf_t *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0u;
}

static int json_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Minimal hardened JSON string scanner & RFC 8259 unescaper (incl. \uXXXX + UTF-16 surrogates) */
static const char *skip_ws(const char *p) {
    if (!p) return NULL;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static const char *parse_json_str(const char *p, sbuf_t *out) {
    p = skip_ws(p);
    if (!p || *p != '"') return NULL;
    p++;
    while (*p && *p != '"') {
        if (*p == '\\') {
            p++;
            if (!*p) return NULL;
            char c = *p++;
            if (c == 'n') {
                char ch = '\n';
                if (out) sb_append_n(out, &ch, 1);
            } else if (c == 'r') {
                char ch = '\r';
                if (out) sb_append_n(out, &ch, 1);
            } else if (c == 't') {
                char ch = '\t';
                if (out) sb_append_n(out, &ch, 1);
            } else if (c == 'b') {
                char ch = '\b';
                if (out) sb_append_n(out, &ch, 1);
            } else if (c == 'f') {
                char ch = '\f';
                if (out) sb_append_n(out, &ch, 1);
            } else if (c == 'u') {
                uint32_t cp = 0u;
                for (int i = 0; i < 4; ++i) {
                    int hv = json_hex_val(p[i]);
                    if (hv < 0) return NULL;
                    cp = (cp << 4) | (uint32_t)hv;
                }
                p += 4;
                /* UTF-16 surrogate pair -> Unicode scalar value */
                if (cp >= 0xD800u && cp <= 0xDBFFu && p[0] == '\\' && p[1] == 'u') {
                    int h0 = json_hex_val(p[2]), h1 = json_hex_val(p[3]), h2 = json_hex_val(p[4]),
                        h3 = json_hex_val(p[5]);
                    if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                        uint32_t lo = ((uint32_t)h0 << 12) | ((uint32_t)h1 << 8) | ((uint32_t)h2 << 4) | (uint32_t)h3;
                        if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            p += 6;
                        }
                    }
                }
                if (out) sb_append_utf8(out, cp);
            } else {
                if (out) sb_append_n(out, &c, 1);
            }
        } else {
            if (out) sb_append_n(out, p, 1);
            p++;
        }
    }
    if (*p != '"') return NULL;
    return p + 1;
}

/* Guaranteed strict forward progress: returns NULL on malformed syntax so callers never spin */
static const char *skip_json_val(const char *p) {
    p = skip_ws(p);
    if (!p || *p == '\0') return NULL;
    if (*p == '"') return parse_json_str(p, NULL);
    if (*p == '{' || *p == '[') {
        char oc = *p, cc = (*p == '{') ? '}' : ']';
        int dep = 1;
        p++;
        while (*p && dep > 0) {
            if (*p == '"') {
                const char *np = parse_json_str(p, NULL);
                if (!np) return NULL;
                p = np;
                continue;
            }
            if (*p == oc)
                dep++;
            else if (*p == cc)
                dep--;
            p++;
        }
        return (dep == 0) ? p : NULL;
    }
    const char *start = p;
    while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ':' && !isspace((unsigned char)*p)) p++;
    return (p > start) ? p : NULL;
}

/* Parse OpenAI multi-part content array: [{"type":"text","text":"..."}, ...] */
static const char *parse_multipart_content(const char *p, sbuf_t *out_content) {
    if (!p || *p != '[') return NULL;
    p++;
    while (p && *p) {
        p = skip_ws(p);
        if (*p == ']') return p + 1;
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p != '{') {
            const char *np = skip_json_val(p);
            if (!np) return NULL;
            p = np;
            continue;
        }
        p++;
        while (p && *p) {
            p = skip_ws(p);
            if (*p == '}') {
                p++;
                break;
            }
            if (*p == ',') {
                p++;
                continue;
            }
            sbuf_t pk;
            sb_init(&pk, 32);
            p = parse_json_str(p, &pk);
            if (!p || !pk.data) {
                sb_free(&pk);
                return NULL;
            }
            p = skip_ws(p);
            if (*p != ':') {
                sb_free(&pk);
                return NULL;
            }
            p = skip_ws(p + 1);
            if (strcmp(pk.data, "text") == 0 && *p == '"') {
                p = parse_json_str(p, out_content);
            } else {
                p = skip_json_val(p);
            }
            sb_free(&pk);
            if (!p) return NULL;
        }
    }
    return NULL;
}

/* Parse a JSON object {"k1":"v1","k2":42} into LFM3 <parameter=k>v</parameter> blocks */
static void parse_args_json_to_params(const char *json_obj, sbuf_t *out_params) {
    const char *p = skip_ws(json_obj);
    if (!p || *p != '{') {
        if (json_obj && *json_obj) {
            sb_append(out_params, "<parameter=arguments>");
            sb_append(out_params, json_obj);
            sb_append(out_params, "</parameter>");
        }
        return;
    }
    p++;
    while (p && *p) {
        p = skip_ws(p);
        if (*p == '}') break;
        if (*p == ',') {
            p++;
            continue;
        }
        sbuf_t k, v;
        sb_init(&k, 64);
        sb_init(&v, 128);
        p = parse_json_str(p, &k);
        if (!p || !k.data) {
            sb_free(&k);
            sb_free(&v);
            break;
        }
        p = skip_ws(p);
        if (*p != ':') {
            sb_free(&k);
            sb_free(&v);
            break;
        }
        p = skip_ws(p + 1);
        if (*p == '"') {
            p = parse_json_str(p, &v);
        } else {
            const char *vs = p;
            const char *ve = skip_json_val(p);
            if (ve && ve > vs) sb_append_n(&v, vs, (size_t)(ve - vs));
            p = ve;
        }
        if (k.len > 0) {
            sb_append(out_params, "<parameter=");
            sb_append_n(out_params, k.data, k.len);
            sb_append(out_params, ">");
            if (v.data && v.len > 0) sb_append_n(out_params, v.data, v.len);
            sb_append(out_params, "</parameter>");
        }
        sb_free(&k);
        sb_free(&v);
        if (!p) break;
    }
}

/* Parse OpenAI assistant message tool_calls array into native <tool_call>...</tool_call> ChatML history */
static const char *parse_msg_tool_calls(const char *p, sbuf_t *out_tc) {
    if (!p || *p != '[') return NULL;
    p++;
    while (p && *p) {
        p = skip_ws(p);
        if (*p == ']') return p + 1;
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p != '{') {
            const char *np = skip_json_val(p);
            if (!np) return NULL;
            p = np;
            continue;
        }
        p++;
        sbuf_t fn_name, fn_args;
        sb_init(&fn_name, 64);
        sb_init(&fn_args, 256);
        while (p && *p) {
            p = skip_ws(p);
            if (*p == '}') {
                p++;
                break;
            }
            if (*p == ',') {
                p++;
                continue;
            }
            sbuf_t tk;
            sb_init(&tk, 32);
            p = parse_json_str(p, &tk);
            if (!p || !tk.data) {
                sb_free(&tk);
                sb_free(&fn_name);
                sb_free(&fn_args);
                return NULL;
            }
            p = skip_ws(p);
            if (*p != ':') {
                sb_free(&tk);
                sb_free(&fn_name);
                sb_free(&fn_args);
                return NULL;
            }
            p = skip_ws(p + 1);
            if (strcmp(tk.data, "function") == 0 && *p == '{') {
                p++;
                while (p && *p) {
                    p = skip_ws(p);
                    if (*p == '}') {
                        p++;
                        break;
                    }
                    if (*p == ',') {
                        p++;
                        continue;
                    }
                    sbuf_t fk;
                    sb_init(&fk, 32);
                    p = parse_json_str(p, &fk);
                    if (!p || !fk.data) {
                        sb_free(&fk);
                        break;
                    }
                    p = skip_ws(p);
                    if (*p != ':') {
                        sb_free(&fk);
                        p = NULL;
                        break;
                    }
                    p = skip_ws(p + 1);
                    if (strcmp(fk.data, "name") == 0 && *p == '"') {
                        p = parse_json_str(p, &fn_name);
                    } else if (strcmp(fk.data, "arguments") == 0 && *p == '"') {
                        p = parse_json_str(p, &fn_args);
                    } else if (strcmp(fk.data, "arguments") == 0 && *p == '{') {
                        const char *as = p;
                        p = skip_json_val(p);
                        if (p && p > as) sb_append_n(&fn_args, as, (size_t)(p - as));
                    } else {
                        p = skip_json_val(p);
                    }
                    sb_free(&fk);
                    if (!p) break;
                }
            } else {
                p = skip_json_val(p);
            }
            sb_free(&tk);
            if (!p) {
                sb_free(&fn_name);
                sb_free(&fn_args);
                return NULL;
            }
        }
        if (fn_name.data && fn_name.len > 0) {
            if (out_tc->len > 0) sb_append(out_tc, "\n");
            sb_append(out_tc, "<tool_call><function=");
            sb_append_n(out_tc, fn_name.data, fn_name.len);
            sb_append(out_tc, ">");
            if (fn_args.data && fn_args.len > 0) {
                parse_args_json_to_params(fn_args.data, out_tc);
            }
            sb_append(out_tc, "</function></tool_call>");
        }
        sb_free(&fn_name);
        sb_free(&fn_args);
    }
    return NULL;
}

/* Parse OpenAI "stop" parameter (either a single JSON string or array of strings, max SRV_MAX_STOPS) */
static const char *parse_stop_sequences(const char *p, srv_stops_t *stops) {
    p = skip_ws(p);
    if (!p || !*p) return NULL;
    if (*p == '"') {
        sbuf_t s;
        sb_init(&s, 64);
        p = parse_json_str(p, &s);
        if (stops && s.data && s.len > 0u && stops->count < SRV_MAX_STOPS) {
            size_t n = (s.len < SRV_MAX_STOP_LEN - 1u) ? s.len : (SRV_MAX_STOP_LEN - 1u);
            memcpy(stops->seq[stops->count], s.data, n);
            stops->seq[stops->count][n] = '\0';
            stops->len[stops->count] = n;
            stops->count++;
        }
        sb_free(&s);
        return p;
    }
    if (*p == '[') {
        p++;
        while (p && *p) {
            p = skip_ws(p);
            if (*p == ']') return p + 1;
            if (*p == ',') {
                p++;
                continue;
            }
            if (*p == '"') {
                sbuf_t s;
                sb_init(&s, 64);
                p = parse_json_str(p, &s);
                if (stops && s.data && s.len > 0u && stops->count < SRV_MAX_STOPS) {
                    size_t n = (s.len < SRV_MAX_STOP_LEN - 1u) ? s.len : (SRV_MAX_STOP_LEN - 1u);
                    memcpy(stops->seq[stops->count], s.data, n);
                    stops->seq[stops->count][n] = '\0';
                    stops->len[stops->count] = n;
                    stops->count++;
                }
                sb_free(&s);
            } else {
                p = skip_json_val(p);
            }
            if (!p) return NULL;
        }
        return NULL;
    }
    return skip_json_val(p);
}

/* Parse POST /v1/chat/completions body -> ChatML prompt + sampling + stops + system prefix length + stream flag */
static int parse_chat_request_ex(const char *body, sbuf_t *out_prompt, int *out_max_tokens, bool *out_stream,
                                 hexrex_sampler_cfg_t *out_sampler, size_t *out_sys_prefix_bytes,
                                 bool *out_cache_prompt, srv_stops_t *out_stops, int max_gen_limit) {
    if (!body || !out_prompt || !out_prompt->data || !out_max_tokens || !out_stream) return -1;
    if (max_gen_limit <= 0) max_gen_limit = SRV_MAX_GEN_TOKS;
    *out_max_tokens = max_gen_limit;
    *out_stream = false;
    if (out_sampler) hexrex_sampler_init(out_sampler, 0.0f, 0u, 1.0f, 0.0f, 1.0f, 42ull);
    if (out_sys_prefix_bytes) *out_sys_prefix_bytes = 0u;
    if (out_cache_prompt) *out_cache_prompt = true;
    if (out_stops) memset(out_stops, 0, sizeof(*out_stops));

    sbuf_t tools_doc, msgs_buf;
    sb_init(&tools_doc, 512);
    sb_init(&msgs_buf, 2048);
    if (!tools_doc.data || !msgs_buf.data) {
        sb_free(&tools_doc);
        sb_free(&msgs_buf);
        return -1;
    }
    bool has_tools = false;
    bool has_system = false;
    size_t first_sys_insert_off = 0u;
    size_t first_sys_end = 0u;
    int msg_count = 0;

    const char *p = skip_ws(body);
    if (!p || *p != '{') {
        sb_free(&tools_doc);
        sb_free(&msgs_buf);
        return -1;
    }
    p++;

    while (p && *p) {
        p = skip_ws(p);
        if (*p == '}' || *p == '\0') break;
        if (*p == ',') {
            p++;
            continue;
        }

        sbuf_t key;
        sb_init(&key, 64);
        p = parse_json_str(p, &key);
        if (!p || !key.data) {
            sb_free(&key);
            break;
        }
        p = skip_ws(p);
        if (*p != ':') {
            sb_free(&key);
            break;
        }
        p = skip_ws(p + 1);

        if (strcmp(key.data, "max_tokens") == 0 || strcmp(key.data, "max_completion_tokens") == 0) {
            long mt = strtol(p, NULL, 10);
            if (mt <= 0) {
                sb_free(&key);
                sb_free(&tools_doc);
                sb_free(&msgs_buf);
                return -1;
            }
            *out_max_tokens = mt > max_gen_limit ? max_gen_limit : (int)mt;
            p = skip_json_val(p);
        } else if (strcmp(key.data, "stream") == 0) {
            if (strncmp(p, "true", 4) == 0) *out_stream = true;
            p = skip_json_val(p);
        } else if (strcmp(key.data, "cache_prompt") == 0) {
            if (out_cache_prompt && strncmp(p, "false", 5) == 0) *out_cache_prompt = false;
            p = skip_json_val(p);
        } else if (strcmp(key.data, "temperature") == 0) {
            if (out_sampler) {
                double v = strtod(p, NULL);
                if (v >= 0.0 && v <= 10.0) out_sampler->temperature = (float)v;
            }
            p = skip_json_val(p);
        } else if (strcmp(key.data, "top_p") == 0) {
            if (out_sampler) {
                double v = strtod(p, NULL);
                if (v > 0.0 && v <= 1.0) out_sampler->top_p = (float)v;
            }
            p = skip_json_val(p);
        } else if (strcmp(key.data, "top_k") == 0) {
            if (out_sampler) {
                long v = strtol(p, NULL, 10);
                if (v >= 0 && v <= 128000) out_sampler->top_k = (uint32_t)v;
            }
            p = skip_json_val(p);
        } else if (strcmp(key.data, "min_p") == 0) {
            if (out_sampler) {
                double v = strtod(p, NULL);
                if (v >= 0.0 && v < 1.0) out_sampler->min_p = (float)v;
            }
            p = skip_json_val(p);
        } else if (strcmp(key.data, "repeat_penalty") == 0 || strcmp(key.data, "repetition_penalty") == 0) {
            if (out_sampler) {
                double v = strtod(p, NULL);
                if (v >= 1.0 && v <= 4.0) out_sampler->repeat_penalty = (float)v;
            }
            p = skip_json_val(p);
        } else if (strcmp(key.data, "presence_penalty") == 0) {
            if (out_sampler) {
                double v = strtod(p, NULL);
                if (v >= -2.0 && v <= 2.0) out_sampler->presence_penalty = (float)v;
            }
            p = skip_json_val(p);
        } else if (strcmp(key.data, "frequency_penalty") == 0) {
            if (out_sampler) {
                double v = strtod(p, NULL);
                if (v >= -2.0 && v <= 2.0) out_sampler->frequency_penalty = (float)v;
            }
            p = skip_json_val(p);
        } else if (strcmp(key.data, "seed") == 0) {
            if (out_sampler) {
                unsigned long long v = strtoull(p, NULL, 10);
                out_sampler->rng_state = (v != 0ull) ? (uint64_t)v : 0x9E3779B97F4A7C15ull;
            }
            p = skip_json_val(p);
        } else if (strcmp(key.data, "stop") == 0) {
            p = parse_stop_sequences(p, out_stops);
        } else if (strcmp(key.data, "tools") == 0 && *p == '[') {
            const char *t_start = p;
            p = skip_json_val(p);
            if (p && p > t_start + 2) {
                has_tools = true;
                sb_append(&tools_doc,
                          "You have access to tools. To call a tool, emit:\n"
                          "<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>\n"
                          "Available tools (JSON schema):\n");
                sb_append_n(&tools_doc, t_start, (size_t)(p - t_start));
                sb_append(&tools_doc, "\n");
            }
        } else if (strcmp(key.data, "messages") == 0 && *p == '[') {
            p++;
            while (p && *p) {
                p = skip_ws(p);
                if (*p == ']') {
                    p++;
                    break;
                }
                if (*p == ',') {
                    p++;
                    continue;
                }
                if (*p != '{') {
                    const char *np = skip_json_val(p);
                    if (!np) {
                        p = NULL;
                        break;
                    }
                    p = np;
                    continue;
                }
                p++;
                sbuf_t role, content, tc_buf;
                sb_init(&role, 32);
                sb_init(&content, 512);
                sb_init(&tc_buf, 256);
                while (p && *p) {
                    p = skip_ws(p);
                    if (*p == '}') {
                        p++;
                        break;
                    }
                    if (*p == ',') {
                        p++;
                        continue;
                    }
                    sbuf_t mk;
                    sb_init(&mk, 32);
                    p = parse_json_str(p, &mk);
                    if (!p || !mk.data) {
                        sb_free(&mk);
                        break;
                    }
                    p = skip_ws(p);
                    if (*p != ':') {
                        sb_free(&mk);
                        p = NULL;
                        break;
                    }
                    p = skip_ws(p + 1);
                    if (strcmp(mk.data, "role") == 0 && *p == '"') {
                        p = parse_json_str(p, &role);
                    } else if (strcmp(mk.data, "content") == 0 && *p == '"') {
                        p = parse_json_str(p, &content);
                    } else if (strcmp(mk.data, "content") == 0 && *p == '[') {
                        p = parse_multipart_content(p, &content);
                    } else if (strcmp(mk.data, "tool_calls") == 0 && *p == '[') {
                        p = parse_msg_tool_calls(p, &tc_buf);
                    } else {
                        p = skip_json_val(p);
                    }
                    sb_free(&mk);
                    if (!p) break;
                }
                if (role.data && role.len > 0) {
                    bool is_sys = (strcmp(role.data, "system") == 0);
                    bool is_tool = (strcmp(role.data, "tool") == 0);
                    sb_append(&msgs_buf, "<|im_start|>");
                    sb_append(&msgs_buf, role.data);
                    sb_append(&msgs_buf, "\n");
                    if (is_tool && content.data && content.len > 0) {
                        if (strstr(content.data, "<tool_response>") == NULL) {
                            sb_append(&msgs_buf, "<tool_response>\n");
                            sb_append_n(&msgs_buf, content.data, content.len);
                            sb_append(&msgs_buf, "\n</tool_response>");
                        } else {
                            sb_append_n(&msgs_buf, content.data, content.len);
                        }
                    } else if (content.data && content.len > 0) {
                        sb_append_n(&msgs_buf, content.data, content.len);
                    }
                    if (tc_buf.data && tc_buf.len > 0) {
                        if (content.len > 0) sb_append(&msgs_buf, "\n");
                        sb_append_n(&msgs_buf, tc_buf.data, tc_buf.len);
                    }
                    if (is_sys && !has_system) {
                        has_system = true;
                        first_sys_insert_off = msgs_buf.len;
                    }
                    sb_append(&msgs_buf, "<|im_end|>\n");
                    if (is_sys && msg_count == 0) first_sys_end = msgs_buf.len;
                    msg_count++;
                }
                sb_free(&role);
                sb_free(&content);
                sb_free(&tc_buf);
                if (!p) break;
            }
        } else {
            p = skip_json_val(p);
        }
        sb_free(&key);
        if (!p) break;
    }

    if (msg_count == 0) {
        sb_free(&tools_doc);
        sb_free(&msgs_buf);
        return -1;
    }

    size_t sys_bytes = 0u;
    if (has_tools && !has_system) {
        sb_append(out_prompt, "<|im_start|>system\n");
        sb_append_n(out_prompt, tools_doc.data, tools_doc.len);
        sb_append(out_prompt, "<|im_end|>\n");
        sys_bytes = out_prompt->len;
        sb_append_n(out_prompt, msgs_buf.data, msgs_buf.len);
    } else if (has_tools && has_system && first_sys_insert_off <= msgs_buf.len) {
        /* Inject tools_doc INSIDE existing system block right before <|im_end|>! */
        sb_append_n(out_prompt, msgs_buf.data, first_sys_insert_off);
        sb_append(out_prompt, "\n\n");
        sb_append_n(out_prompt, tools_doc.data, tools_doc.len);
        sb_append_n(out_prompt, msgs_buf.data + first_sys_insert_off, msgs_buf.len - first_sys_insert_off);
        if (first_sys_end > 0u) sys_bytes = first_sys_end + 2u + tools_doc.len;
    } else {
        if (first_sys_end > 0u) sys_bytes = first_sys_end;
        sb_append_n(out_prompt, msgs_buf.data, msgs_buf.len);
    }
    if (out_sys_prefix_bytes) *out_sys_prefix_bytes = sys_bytes;

    sb_append(out_prompt, "<|im_start|>assistant\n");

    sb_free(&tools_doc);
    sb_free(&msgs_buf);
    return (out_prompt->len > 0) ? 0 : -1;
}

/* Backwards-compatible wrapper used by Hypothesis PBT shim (tests/pbt/pbt_server_shim.c) */
static int __attribute__((unused)) parse_chat_request(const char *body, sbuf_t *out_prompt, int *out_max_tokens,
                                                      bool *out_stream) {
    return parse_chat_request_ex(body, out_prompt, out_max_tokens, out_stream, NULL, NULL, NULL, NULL,
                                 SRV_MAX_GEN_TOKS);
}

/* Parse a single <function=NAME><parameter=K>V</parameter></function> block into OpenAI tool_call JSON */
static bool parse_single_tool_call_json(const char *block, size_t block_len, int call_idx, bool include_index,
                                        sbuf_t *out_obj) {
    if (!block || block_len == 0u || !out_obj) return false;
    sbuf_t copy;
    sb_init(&copy, block_len + 1u);
    if (!copy.data) return false;
    sb_append_n(&copy, block, block_len);

    const char *fn_open = strstr(copy.data, "<function=");
    if (!fn_open) {
        sb_free(&copy);
        return false;
    }
    const char *fn_gt = strchr(fn_open + 10, '>');
    if (!fn_gt) {
        sb_free(&copy);
        return false;
    }

    sbuf_t fn_name;
    sb_init(&fn_name, 64);
    sb_append_n(&fn_name, fn_open + 10, (size_t)(fn_gt - (fn_open + 10)));

    const char *fn_close = strstr(fn_gt + 1, "</function>");
    const char *scan_end = fn_close ? fn_close : (copy.data + copy.len);

    sbuf_t args_json;
    sb_init(&args_json, 256);
    sb_append(&args_json, "{");
    int n_params = 0;
    const char *q = fn_gt + 1;
    while (q < scan_end) {
        const char *po = strstr(q, "<parameter=");
        if (!po || po >= scan_end) break;
        const char *pgt = strchr(po + 11, '>');
        if (!pgt || pgt >= scan_end) break;
        const char *pc = strstr(pgt + 1, "</parameter>");
        if (!pc || pc > scan_end) break;

        const char *vstart = pgt + 1;
        const char *vend = pc;
        if (vstart < vend && *vstart == '\n') vstart++;
        if (vend > vstart && vend[-1] == '\n') vend--;

        if (n_params > 0) sb_append(&args_json, ",");
        sb_append(&args_json, "\"");
        sb_append_json_escaped(&args_json, po + 11, (size_t)(pgt - (po + 11)));
        sb_append(&args_json, "\":\"");
        sb_append_json_escaped(&args_json, vstart, (size_t)(vend - vstart));
        sb_append(&args_json, "\"");
        n_params++;
        q = pc + 12;
    }
    sb_append(&args_json, "}");

    char idbuf[96];
    if (include_index) {
        snprintf(idbuf, sizeof(idbuf),
                 "{\"index\":%d,\"id\":\"call_%d\",\"type\":\"function\",\"function\":{\"name\":\"", call_idx,
                 call_idx);
    } else {
        snprintf(idbuf, sizeof(idbuf), "{\"id\":\"call_%d\",\"type\":\"function\",\"function\":{\"name\":\"", call_idx);
    }
    sb_append(out_obj, idbuf);
    sb_append_json_escaped(out_obj, fn_name.data, fn_name.len);
    sb_append(out_obj, "\",\"arguments\":\"");
    sb_append_json_escaped(out_obj, args_json.data, args_json.len);
    sb_append(out_obj, "\"}}");

    sb_free(&fn_name);
    sb_free(&args_json);
    sb_free(&copy);
    return true;
}

/* Parse LFM3 <think>...</think> and <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call> */
static void extract_lfm3_structured_response(const char *raw_text, sbuf_t *out_reasoning, sbuf_t *out_content,
                                             sbuf_t *out_tool_calls_json, int *out_num_tool_calls) {
    *out_num_tool_calls = 0;
    const char *p = raw_text ? raw_text : "";

    /* 1. Extract <think>...</think> */
    const char *th_open = strstr(p, "<think>");
    if (th_open) {
        const char *body = th_open + 7;
        if (*body == '\n') body++;
        const char *th_close = strstr(body, "</think>");
        if (th_close) {
            sb_append_n(out_reasoning, body, (size_t)(th_close - body));
            p = th_close + 8;
            while (*p == ' ' || *p == '\n' || *p == '\r') p++;
        } else {
            /* Unclosed think block (hit max_tokens inside reasoning) */
            sb_append(out_reasoning, body);
            return;
        }
    }

    /* 2. Extract any <tool_call>...</tool_call> blocks and collect remaining visible text */
    sb_append(out_tool_calls_json, "[");
    while (*p) {
        const char *tc_open = strstr(p, "<tool_call>");
        if (!tc_open) {
            sb_append(out_content, p);
            break;
        }
        if (tc_open > p) {
            sb_append_n(out_content, p, (size_t)(tc_open - p));
        }
        const char *tc_body = tc_open + 11;
        const char *tc_end = strstr(tc_body, "</tool_call>");
        size_t blen = tc_end ? (size_t)(tc_end - tc_body) : strlen(tc_body);

        sbuf_t obj;
        sb_init(&obj, 256);
        if (parse_single_tool_call_json(tc_body, blen, *out_num_tool_calls, false, &obj)) {
            if (*out_num_tool_calls > 0) sb_append(out_tool_calls_json, ",");
            sb_append_n(out_tool_calls_json, obj.data, obj.len);
            (*out_num_tool_calls)++;
        }
        sb_free(&obj);
        p = tc_end ? (tc_end + 12) : (tc_body + blen);
        while (*p == ' ' || *p == '\n' || *p == '\r') p++;
    }
    sb_append(out_tool_calls_json, "]");
}

/* ============================================================================
 * HTTP Socket Helpers & Live Structured SSE Parser
 * ============================================================================ */
static bool send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

static void send_http_response(int fd, const char *status, const char *ctype, const char *body, size_t body_len) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %s\r\n"
                        "Content-Type: %s\r\n"
                        "Content-Length: %zu\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                        "Connection: close\r\n\r\n",
                        status, ctype, body_len);
    if (!send_all(fd, hdr, (size_t)hlen)) return;
    if (body && body_len > 0) (void)send_all(fd, body, body_len);
}

static void sb_erase_prefix(sbuf_t *b, size_t n) {
    if (!b || !b->data || n == 0u) return;
    if (n >= b->len) {
        b->len = 0u;
        b->data[0] = '\0';
        return;
    }
    memmove(b->data, b->data + n, b->len - n + 1u);
    b->len -= n;
}

static size_t sse_partial_suffix(const char *s, size_t len, const char *const *tags, size_t ntags) {
    size_t best = 0u;
    for (size_t i = 0u; i < ntags; ++i) {
        size_t tlen = strlen(tags[i]);
        size_t max_k = (len < tlen - 1u) ? len : (tlen - 1u);
        for (size_t k = max_k; k > best; --k) {
            if (memcmp(s + (len - k), tags[i], k) == 0) {
                best = k;
                break;
            }
        }
    }
    return best;
}

typedef enum { SSE_MODE_START = 0, SSE_MODE_THINK = 1, SSE_MODE_CONTENT = 2, SSE_MODE_TOOL = 3 } sse_mode_t;

typedef struct {
    int cfd;
    const char *cid;
    const char *model_id;
    bool alive;
    sse_mode_t mode;
    bool strip_leading_ws;
    int num_tool_calls;
    unsigned received;
    double first_token, last_update;
    sbuf_t pend;
} sse_stream_t;

static void sse_emit_text(sse_stream_t *st, const char *field, const char *txt, size_t len) {
    if (!st->alive || !txt || len == 0u) return;
    sbuf_t chunk;
    sb_init(&chunk, len + 256u);
    sb_append(&chunk, "data: {\"id\":\"");
    sb_append(&chunk, st->cid);
    sb_append(&chunk, "\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    sb_append(&chunk, st->model_id);
    sb_append(&chunk, "\",\"choices\":[{\"index\":0,\"delta\":{\"");
    sb_append(&chunk, field);
    sb_append(&chunk, "\":\"");
    sb_append_json_escaped(&chunk, txt, len);
    sb_append(&chunk, "\"},\"finish_reason\":null}]");
    /* Count model tokens at the ring, since one text delta may combine
     * several tokens or only part of a token. Rate-limit live updates. */
    if (st->received > 1u) {
        double now = hexrex_now_sec();
        if (now - st->last_update >= 0.15) {
            char live[144];
            snprintf(live, sizeof(live), ",\"hexrex_progress\":{\"tokens\":%u,\"decode_tok_s\":%.2f}", st->received,
                     (st->received - 1u) / (now - st->first_token));
            sb_append(&chunk, live);
            st->last_update = now;
        }
    }
    sb_append(&chunk, "}\n\n");
    if (!send_all(st->cfd, chunk.data, chunk.len)) st->alive = false;
    sb_free(&chunk);
}

static void sse_emit_tool_call(sse_stream_t *st, const char *tc_obj, size_t len) {
    if (!st->alive || !tc_obj || len == 0u) return;
    sbuf_t chunk;
    sb_init(&chunk, len + 256u);
    sb_append(&chunk, "data: {\"id\":\"");
    sb_append(&chunk, st->cid);
    sb_append(&chunk, "\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    sb_append(&chunk, st->model_id);
    sb_append(&chunk, "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[");
    sb_append_n(&chunk, tc_obj, len);
    sb_append(&chunk, "]},\"finish_reason\":null}]}\n\n");
    if (!send_all(st->cfd, chunk.data, chunk.len)) st->alive = false;
    sb_free(&chunk);
}

/* Byte-level BPE can split a UTF-8 code point across model tokens.
 * Keep its leading bytes in pend until a complete JSON string can be sent. */
static size_t sse_complete_prefix(const char *s, size_t n) {
    if (!n) return 0;
    size_t i = n - 1;
    while (i && ((unsigned char)s[i] & 0xc0) == 0x80) --i;
    unsigned char lead = (unsigned char)s[i];
    size_t need = lead >= 0xf0 ? 4 : lead >= 0xe0 ? 3 : lead >= 0xc0 ? 2 : 1;
    return n - i < need ? i : n;
}

static void sse_feed_piece(sse_stream_t *st, const char *piece, size_t plen) {
    static const char *const k_think_close[] = {"</think>"};
    static const char *const k_content_tags[] = {"<tool_call>", "<think>"};
    if (!st->alive || !piece || plen == 0u) return;
    sb_append_n(&st->pend, piece, plen);

    while (st->alive && st->pend.len > 0u) {
        if (st->mode == SSE_MODE_START) {
            if (st->pend.len >= 7u && memcmp(st->pend.data, "<think>", 7u) == 0) {
                size_t drop = (st->pend.len >= 8u && st->pend.data[7] == '\n') ? 8u : 7u;
                sb_erase_prefix(&st->pend, drop);
                st->mode = SSE_MODE_THINK;
                continue;
            }
            if (st->pend.len >= 11u && memcmp(st->pend.data, "<tool_call>", 11u) == 0) {
                sb_erase_prefix(&st->pend, 11u);
                st->mode = SSE_MODE_TOOL;
                continue;
            }
            bool maybe_tag = (st->pend.len < 7u && memcmp(st->pend.data, "<think>", st->pend.len) == 0) ||
                             (st->pend.len < 11u && memcmp(st->pend.data, "<tool_call>", st->pend.len) == 0);
            if (maybe_tag) break;
            st->mode = SSE_MODE_CONTENT;
        }

        if (st->mode == SSE_MODE_THINK) {
            const char *cl = strstr(st->pend.data, "</think>");
            if (cl) {
                size_t pos = (size_t)(cl - st->pend.data);
                if (pos > 0u) sse_emit_text(st, "reasoning_content", st->pend.data, pos);
                sb_erase_prefix(&st->pend, pos + 8u);
                st->strip_leading_ws = true;
                st->mode = SSE_MODE_CONTENT;
                continue;
            }
            size_t hold = sse_partial_suffix(st->pend.data, st->pend.len, k_think_close, 1u);
            if (st->pend.len > hold) {
                size_t emit = sse_complete_prefix(st->pend.data, st->pend.len - hold);
                sse_emit_text(st, "reasoning_content", st->pend.data, emit);
                sb_erase_prefix(&st->pend, emit);
            }
            break;
        }

        if (st->mode == SSE_MODE_TOOL) {
            const char *cl = strstr(st->pend.data, "</tool_call>");
            if (!cl) break;
            size_t pos = (size_t)(cl - st->pend.data);
            sbuf_t obj;
            sb_init(&obj, 256);
            if (parse_single_tool_call_json(st->pend.data, pos, st->num_tool_calls, true, &obj)) {
                sse_emit_tool_call(st, obj.data, obj.len);
                st->num_tool_calls++;
            }
            sb_free(&obj);
            sb_erase_prefix(&st->pend, pos + 12u);
            st->strip_leading_ws = true;
            st->mode = SSE_MODE_CONTENT;
            continue;
        }

        /* SSE_MODE_CONTENT */
        if (st->strip_leading_ws) {
            size_t ws = 0u;
            while (ws < st->pend.len &&
                   (st->pend.data[ws] == ' ' || st->pend.data[ws] == '\n' || st->pend.data[ws] == '\r')) {
                ws++;
            }
            if (ws > 0u) sb_erase_prefix(&st->pend, ws);
            if (st->pend.len == 0u) break;
            st->strip_leading_ws = false;
        }

        const char *tc = strstr(st->pend.data, "<tool_call>");
        const char *th = strstr(st->pend.data, "<think>");
        if (tc && (!th || tc < th)) {
            size_t pos = (size_t)(tc - st->pend.data);
            if (pos > 0u) sse_emit_text(st, "content", st->pend.data, pos);
            sb_erase_prefix(&st->pend, pos + 11u);
            st->mode = SSE_MODE_TOOL;
            continue;
        }
        if (th) {
            size_t pos = (size_t)(th - st->pend.data);
            if (pos > 0u) sse_emit_text(st, "content", st->pend.data, pos);
            size_t drop = (pos + 7u < st->pend.len && st->pend.data[pos + 7u] == '\n') ? (pos + 8u) : (pos + 7u);
            sb_erase_prefix(&st->pend, drop);
            st->mode = SSE_MODE_THINK;
            continue;
        }

        size_t hold = sse_partial_suffix(st->pend.data, st->pend.len, k_content_tags, 2u);
        if (st->pend.len > hold) {
            size_t emit = sse_complete_prefix(st->pend.data, st->pend.len - hold);
            sse_emit_text(st, "content", st->pend.data, emit);
            sb_erase_prefix(&st->pend, emit);
        }
        break;
    }
}

static void sse_flush_eof(sse_stream_t *st) {
    if (!st->alive || st->pend.len == 0u) return;
    st->pend.len = sse_complete_prefix(st->pend.data, st->pend.len);
    st->pend.data[st->pend.len] = 0;
    if (st->mode == SSE_MODE_THINK) {
        sse_emit_text(st, "reasoning_content", st->pend.data, st->pend.len);
    } else if (st->mode == SSE_MODE_TOOL) {
        sbuf_t obj;
        sb_init(&obj, 256);
        if (parse_single_tool_call_json(st->pend.data, st->pend.len, st->num_tool_calls, true, &obj)) {
            sse_emit_tool_call(st, obj.data, obj.len);
            st->num_tool_calls++;
        } else {
            sse_emit_text(st, "content", st->pend.data, st->pend.len);
        }
        sb_free(&obj);
    } else {
        sse_emit_text(st, "content", st->pend.data, st->pend.len);
    }
    st->pend.len = 0u;
    if (st->pend.data) st->pend.data[0] = '\0';
}

/* Incremental stop-sequence holdback filter (runs before SSE parser & non-streaming collector) */
typedef struct {
    const srv_stops_t *stops;
    sbuf_t buf;
    bool triggered;
    sse_stream_t *sse_out;
    sbuf_t *raw_out;
} stop_filter_t;

static void stop_filter_init(stop_filter_t *sf, const srv_stops_t *stops, sse_stream_t *sse_out, sbuf_t *raw_out) {
    memset(sf, 0, sizeof(*sf));
    sf->stops = stops;
    sf->sse_out = sse_out;
    sf->raw_out = raw_out;
    sb_init(&sf->buf, 256);
}

static void stop_filter_emit(stop_filter_t *sf, const char *s, size_t n) {
    if (!s || n == 0u) return;
    if (sf->sse_out) sse_feed_piece(sf->sse_out, s, n);
    if (sf->raw_out) sb_append_n(sf->raw_out, s, n);
}

static bool stop_filter_feed(stop_filter_t *sf, const char *piece, size_t plen) {
    if (sf->triggered || !piece || plen == 0u) return sf->triggered;
    if (!sf->stops || sf->stops->count <= 0) {
        stop_filter_emit(sf, piece, plen);
        return false;
    }
    sb_append_n(&sf->buf, piece, plen);
    if (!sf->buf.data || sf->buf.len == 0u) return false;

    /* Check earliest complete stop sequence occurrence */
    const char *earliest = NULL;
    for (int i = 0; i < sf->stops->count; ++i) {
        if (sf->stops->len[i] == 0u) continue;
        const char *hit = strstr(sf->buf.data, sf->stops->seq[i]);
        if (hit && (!earliest || hit < earliest)) earliest = hit;
    }
    if (earliest) {
        size_t emit = (size_t)(earliest - sf->buf.data);
        if (emit > 0u) stop_filter_emit(sf, sf->buf.data, emit);
        sf->buf.len = 0u;
        sf->buf.data[0] = '\0';
        sf->triggered = true;
        return true;
    }

    /* Hold back longest suffix that is a proper prefix of any stop sequence */
    size_t hold = 0u;
    for (int i = 0; i < sf->stops->count; ++i) {
        size_t slen = sf->stops->len[i];
        if (slen <= 1u) continue;
        size_t max_k = (sf->buf.len < slen - 1u) ? sf->buf.len : (slen - 1u);
        for (size_t k = max_k; k > hold; --k) {
            if (memcmp(sf->buf.data + (sf->buf.len - k), sf->stops->seq[i], k) == 0) {
                hold = k;
                break;
            }
        }
    }
    if (sf->buf.len > hold) {
        size_t emit = sf->buf.len - hold;
        stop_filter_emit(sf, sf->buf.data, emit);
        sb_erase_prefix(&sf->buf, emit);
    }
    return false;
}

static void stop_filter_flush_eof(stop_filter_t *sf) {
    if (!sf->triggered && sf->buf.data && sf->buf.len > 0u) {
        stop_filter_emit(sf, sf->buf.data, sf->buf.len);
        sf->buf.len = 0u;
        sf->buf.data[0] = '\0';
    }
}

static void stop_filter_free(stop_filter_t *sf) {
    sb_free(&sf->buf);
}

static void append_generation_metrics(sbuf_t *out, const srv_job_t *job) {
    char stats[512];
    snprintf(stats, sizeof(stats),
             ",\"hexrex_metrics\":{\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,"
             "\"completion_tokens\":%d,\"prompt_tokens\":%d,\"prefix_reused\":%d,\"dflash2_accept\":%.2f,"
             "\"ja_draft\":%s,\"answer_tokens\":%u,\"answer_tok_s\":%.4f,\"answer_tail32_tok_s\":%.4f,"
             "\"answer_min32_tok_s\":%.4f,\"decode_cooling_s\":%.3f,\"peak_rss_mib\":%.2f}",
             job->prefill_tok_s, job->decode_tok_s, job->gen_count, job->n_prompt, job->prefix_reused,
             job->dflash2_accept, job->ja_draft ? "true" : "false", job->answer.tokens, job->answer.rate,
             job->answer.tail_rate, job->answer.min_rate, job->decode_cooling_s,
             hexrex_get_peak_rss_bytes() / 1048576.0);
    sb_append(out, stats);
}

static void handle_chat_completions(srv_ctx_t *ctx, int cfd, const char *body, bool metrics) {
    sbuf_t prompt_str;
    sb_init(&prompt_str, 4096);
    int max_tokens = ctx->max_seq;
    bool stream = false;
    hexrex_sampler_cfg_t sampler;
    size_t sys_prefix_bytes = 0u;
    bool cache_prompt = true;
    srv_stops_t stops;

    if (parse_chat_request_ex(body, &prompt_str, &max_tokens, &stream, &sampler, &sys_prefix_bytes, &cache_prompt,
                              &stops, ctx->max_seq) != 0) {
        sb_free(&prompt_str);
        const char *err = "{\"error\":{\"message\":\"Invalid JSON or missing messages\"}}";
        send_http_response(cfd, "400 Bad Request", "application/json", err, strlen(err));
        return;
    }

    pthread_mutex_lock(&ctx->req_mu);
    atomic_store(&ctx->prefilled, 0u);
    atomic_store_explicit(&ctx->req_cancel, 0, memory_order_release);

    srv_job_t *job = &ctx->cur_job;
    memset(job, 0, sizeof(*job));
    job->prompt_ids = ctx->job_prompt_ids;
    job->n_prompt = hexrex_tok_encode(ctx->tok, prompt_str.data, true, job->prompt_ids, ctx->max_seq);
    job->max_tokens = max_tokens;
    if (job->n_prompt > 0 && job->n_prompt + job->max_tokens > ctx->max_seq) {
        int avail = ctx->max_seq - job->n_prompt;
        if (avail > 0) job->max_tokens = avail;
    }
    job->tree_nodes = ctx->tree_nodes;
    job->sampler = sampler;
    job->cache_prompt = cache_prompt;

    if (sys_prefix_bytes > 0u && sys_prefix_bytes < prompt_str.len && job->n_prompt > 1) {
        int32_t *sys_ids = (int32_t *)malloc((size_t)ctx->max_seq * sizeof(int32_t));
        if (sys_ids) {
            char saved_ch = prompt_str.data[sys_prefix_bytes];
            prompt_str.data[sys_prefix_bytes] = '\0';
            int n_sys = hexrex_tok_encode(ctx->tok, prompt_str.data, true, sys_ids, ctx->max_seq);
            prompt_str.data[sys_prefix_bytes] = saved_ch;
            int match = 0;
            while (match < n_sys && match < job->n_prompt - 1 && sys_ids[match] == job->prompt_ids[match]) match++;
            job->sys_prefix_toks = match;
            free(sys_ids);
        }
    }
    sb_free(&prompt_str);

    if (job->n_prompt <= 0 || job->n_prompt >= ctx->max_seq) {
        pthread_mutex_unlock(&ctx->req_mu);
        const char *err = "{\"error\":{\"message\":\"Prompt too long or failed to tokenize\"}}";
        send_http_response(cfd, "400 Bad Request", "application/json", err, strlen(err));
        return;
    }

    /* Enqueue job onto the lock-free C11 SPSC ring buffer! */
    static _Atomic uint32_t g_seq = 1u;
    uint32_t seq = atomic_fetch_add_explicit(&g_seq, 1u, memory_order_relaxed);
    hexrex_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.seq = seq;
    cmd.opcode = 0x100u; /* SRV_CMD_GENERATE */
    cmd.m = (uint32_t)job->n_prompt;
    cmd.aux0 = (uint32_t)job->max_tokens;
    while (!hexrex_ring_sq_push(ctx->ring, &cmd)) {
        if (g_stop || atomic_load_explicit(&ctx->ring->shutdown, memory_order_acquire) != 0u) {
            pthread_mutex_unlock(&ctx->req_mu);
            return;
        }
        struct timespec ts = {0, 50000};
        nanosleep(&ts, NULL);
    }
    atomic_fetch_add_explicit(&ctx->ring_ops, 1u, memory_order_relaxed);

    char cid[48];
    snprintf(cid, sizeof(cid), "chatcmpl-hexrex-%u", seq);

    if (stream) {
        const char *sse_hdr = "HTTP/1.1 200 OK\r\n"
                              "Content-Type: text/event-stream\r\n"
                              "Cache-Control: no-cache\r\n"
                              "Access-Control-Allow-Origin: *\r\n"
                              "Connection: close\r\n\r\n";
        sse_stream_t sst;
        memset(&sst, 0, sizeof(sst));
        sst.cfd = cfd;
        sst.cid = cid;
        sst.model_id = ctx->model_id;
        sst.alive = send_all(cfd, sse_hdr, strlen(sse_hdr));
        sst.mode = SSE_MODE_START;
        sb_init(&sst.pend, 256);
        stop_filter_t sf;
        stop_filter_init(&sf, &stops, &sst, NULL);
        if (!sst.alive) atomic_store_explicit(&ctx->req_cancel, 1, memory_order_release);

        bool failed = false;
        int hit_eos = 0;
        double heartbeat = hexrex_now_sec();
        for (;;) {
            hexrex_cpl_t cpl;
            if (!hexrex_ring_cq_pop(ctx->ring, &cpl)) {
                if (atomic_load_explicit(&ctx->ring->shutdown, memory_order_acquire) != 0u) break;
                /* A write also detects a browser abort before the first token. */
                if (metrics && sst.alive && hexrex_now_sec() - heartbeat > 0.5) {
                    heartbeat = hexrex_now_sec();
                    bool cooling = atomic_load(&ctx->cooling);
                    if (!sst.received || cooling) {
                        char line[192];
                        int n = snprintf(line, sizeof(line),
                                         "data: {\"hexrex_prefill\":{\"tokens\":%u,\"total\":%d,\"cooling\":%s}}\n\n",
                                         atomic_load(&ctx->prefilled), job->n_prompt, cooling ? "true" : "false");
                        sst.alive = send_all(cfd, line, (size_t)n);
                        if (!sst.alive) atomic_store_explicit(&ctx->req_cancel, 1, memory_order_release);
                    }
                }
                struct timespec ts = {0, 100000};
                nanosleep(&ts, NULL);
                continue;
            }
            atomic_fetch_add_explicit(&ctx->ring_ops, 1u, memory_order_relaxed);
            if (cpl.status != 0) {
                failed = cpl.status < 0;
                hit_eos = (cpl.checksum != 0u);
                break;
            }
            if (!sst.alive || sf.triggered) continue;
            if (metrics && ++sst.received == 1u) sst.first_token = sst.last_update = hexrex_now_sec();
            int32_t tid = (int32_t)cpl.checksum;
            char *piece = hexrex_tok_decode(ctx->tok, &tid, 1);
            if (piece) {
                if (stop_filter_feed(&sf, piece, strlen(piece))) {
                    atomic_store_explicit(&ctx->req_cancel, 1, memory_order_release);
                }
                if (!sst.alive) atomic_store_explicit(&ctx->req_cancel, 1, memory_order_release);
                free(piece);
            }
        }
        stop_filter_flush_eof(&sf);
        sse_flush_eof(&sst);
        if (sst.alive && failed) {
            const char *err = "data: {\"error\":{\"message\":\"Inference failed. Check device memory and KV "
                              "storage.\"}}\n\ndata: [DONE]\n\n";
            (void)send_all(cfd, err, strlen(err));
        } else if (sst.alive) {
            sbuf_t fin;
            sb_init(&fin, 256);
            sb_append(&fin, "data: {\"id\":\"");
            sb_append(&fin, cid);
            sb_append(&fin, "\",\"object\":\"chat.completion.chunk\",\"model\":\"");
            sb_append(&fin, ctx->model_id);
            sb_append(&fin, "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"");
            sb_append(&fin, sst.num_tool_calls > 0 ? "tool_calls" : ((hit_eos || sf.triggered) ? "stop" : "length"));
            sb_append(&fin, "\"}]");
            /* Snapshot the worker's final rates while this request still owns
             * the job. The global /metrics may already refer to another client
             * by the time the browser has processed the final event. */
            if (metrics) append_generation_metrics(&fin, job);
            sb_append(&fin, "}\n\ndata: [DONE]\n\n");
            (void)send_all(cfd, fin.data, fin.len);
            sb_free(&fin);
        }
        stop_filter_free(&sf);
        sb_free(&sst.pend);
    } else {
        sbuf_t raw_buf, ids = {0};
        sb_init(&raw_buf, 1024);
        if (metrics) sb_init(&ids, 1024);
        stop_filter_t sf;
        stop_filter_init(&sf, &stops, NULL, &raw_buf);
        bool failed = false;
        int n_gen = 0, hit_eos = 0;
        for (;;) {
            hexrex_cpl_t cpl;
            if (!hexrex_ring_cq_pop(ctx->ring, &cpl)) {
                if (atomic_load_explicit(&ctx->ring->shutdown, memory_order_acquire) != 0u) break;
                struct timespec ts = {0, 100000};
                nanosleep(&ts, NULL);
                continue;
            }
            atomic_fetch_add_explicit(&ctx->ring_ops, 1u, memory_order_relaxed);
            if (cpl.status != 0) {
                failed = cpl.status < 0;
                hit_eos = (cpl.checksum != 0u);
                break;
            }
            if (sf.triggered) continue;
            int32_t tid = (int32_t)cpl.checksum;
            if (metrics) {
                char token[24];
                snprintf(token, sizeof(token), "%s%d", n_gen ? "," : "", tid);
                sb_append(&ids, token);
            }
            n_gen++;
            char *piece = hexrex_tok_decode(ctx->tok, &tid, 1);
            if (piece) {
                if (stop_filter_feed(&sf, piece, strlen(piece))) {
                    atomic_store_explicit(&ctx->req_cancel, 1, memory_order_release);
                }
                free(piece);
            }
        }
        stop_filter_flush_eof(&sf);
        const bool stopped = (hit_eos != 0 || sf.triggered);
        stop_filter_free(&sf);

        if (failed) {
            sb_free(&ids);
            sb_free(&raw_buf);
            pthread_mutex_unlock(&ctx->req_mu);
            const char *err = "{\"error\":{\"message\":\"Inference failed. Check device memory and KV storage.\"}}";
            send_http_response(cfd, "500 Internal Server Error", "application/json", err, strlen(err));
            return;
        }
        sbuf_t reasoning, content, tc_json;
        sb_init(&reasoning, 512);
        sb_init(&content, 512);
        sb_init(&tc_json, 512);
        int num_tc = 0;
        extract_lfm3_structured_response(raw_buf.data ? raw_buf.data : "", &reasoning, &content, &tc_json, &num_tc);
        sb_free(&raw_buf);

        sbuf_t resp;
        sb_init(&resp, 1024);
        char head[256];
        snprintf(head, sizeof(head),
                 "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
                 "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"",
                 cid, (long)time(NULL), ctx->model_id);
        sb_append(&resp, head);
        sb_append_json_escaped(&resp, content.data, content.len);
        sb_append(&resp, "\"");
        if (reasoning.len > 0) {
            sb_append(&resp, ",\"reasoning_content\":\"");
            sb_append_json_escaped(&resp, reasoning.data, reasoning.len);
            sb_append(&resp, "\"");
        }
        if (num_tc > 0) {
            sb_append(&resp, ",\"tool_calls\":");
            sb_append_n(&resp, tc_json.data, tc_json.len);
        }
        char tail[512];
        snprintf(tail, sizeof(tail),
                 "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                 "\"total_tokens\":%d}",
                 num_tc > 0 ? "tool_calls" : (stopped ? "stop" : "length"), job->n_prompt, n_gen,
                 job->n_prompt + n_gen);
        sb_append(&resp, tail);
        append_generation_metrics(&resp, job);
        if (metrics) {
            sb_append(&resp, ",\"hexrex_token_ids\":[");
            if (ids.len) sb_append_n(&resp, ids.data, ids.len);
            sb_append(&resp, "]");
        }
        sb_free(&ids);
        sb_append(&resp, "}");

        send_http_response(cfd, "200 OK", "application/json", resp.data, resp.len);
        sb_free(&resp);
        sb_free(&reasoning);
        sb_free(&content);
        sb_free(&tc_json);
    }

    pthread_mutex_unlock(&ctx->req_mu);
}

/* Case-insensitive ASCII header utilities + RFC 9112 chunked transfer decoder */
static int ascii_strncasecmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + ('a' - 'A'));
        if (ca != cb) return (int)ca - (int)cb;
        if (ca == '\0') return 0;
    }
    return 0;
}

static bool ascii_contains_ci(const char *hay, size_t hay_len, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0u || hay_len < nlen) return false;
    for (size_t i = 0u; i + nlen <= hay_len; ++i) {
        if (ascii_strncasecmp(hay + i, needle, nlen) == 0) return true;
    }
    return false;
}

static const char *find_http_header(const char *req, const char *hdr_end, const char *name, size_t *out_val_len) {
    size_t nlen = strlen(name);
    const char *line = strstr(req, "\r\n");
    while (line && line < hdr_end) {
        line += 2;
        if (line >= hdr_end) break;
        const char *eol = strstr(line, "\r\n");
        if (!eol || eol > hdr_end) eol = hdr_end;
        if ((size_t)(eol - line) > nlen && line[nlen] == ':' && ascii_strncasecmp(line, name, nlen) == 0) {
            const char *v = line + nlen + 1;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            if (out_val_len) *out_val_len = (size_t)(eol - v);
            return v;
        }
        line = eol;
    }
    if (out_val_len) *out_val_len = 0u;
    return NULL;
}

/* Returns 1 if complete chunked body decoded, 0 if more bytes needed, -1 on syntax/size error */
static int decode_chunked_body(const char *src, size_t src_len, sbuf_t *out) {
    const char *p = src;
    const char *end = src + src_len;
    if (out) {
        out->len = 0u;
        if (out->data) out->data[0] = '\0';
    }
    while (p < end) {
        const char *crlf = NULL;
        for (const char *q = p; q + 1 < end; ++q) {
            if (q[0] == '\r' && q[1] == '\n') {
                crlf = q;
                break;
            }
        }
        if (!crlf) return 0; /* Need more bytes for chunk-size line */
        const char *s = p;
        while (s < crlf && (*s == ' ' || *s == '\t')) s++;
        if (s == crlf) return -1;
        size_t chunk_sz = 0u;
        bool has_digit = false;
        while (s < crlf && *s != ';' && *s != ' ' && *s != '\t') {
            int hv = json_hex_val(*s++);
            if (hv < 0) return -1;
            if (chunk_sz > (SRV_MAX_REQ_BYTES >> 4)) return -1;
            chunk_sz = (chunk_sz << 4) | (size_t)hv;
            has_digit = true;
        }
        if (!has_digit) return -1;
        p = crlf + 2;
        if (chunk_sz == 0u) {
            /* Terminating chunk: consume optional trailers up to empty line \r\n */
            if (p + 2 <= end && p[0] == '\r' && p[1] == '\n') return 1;
            for (const char *q = p; q + 3 < end; ++q) {
                if (q[0] == '\r' && q[1] == '\n' && q[2] == '\r' && q[3] == '\n') return 1;
            }
            return 0;
        }
        if ((size_t)(end - p) < chunk_sz + 2u) return 0; /* Need more bytes */
        if (p[chunk_sz] != '\r' || p[chunk_sz + 1] != '\n') return -1;
        if (out) {
            if (out->len + chunk_sz > SRV_MAX_REQ_BYTES) return -1;
            sb_append_n(out, p, chunk_sz);
        }
        p += chunk_sz + 2u;
    }
    return 0;
}

static void handle_client(srv_ctx_t *ctx, int cfd) {
    struct timeval rtv = {10, 0};
    struct timeval stv = {15, 0};
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));

    char *req = (char *)malloc(SRV_MAX_REQ_BYTES + 1u);
    if (!req) return;

    size_t got = 0u;
    size_t hdr_len = 0u;
    size_t expected_total = 0u;
    char *hdr_end = NULL;
    bool is_chunked = false;
    bool payload_too_large = false;
    bool bad_chunked = false;
    sbuf_t decoded_body;
    memset(&decoded_body, 0, sizeof(decoded_body));

    while (got < SRV_MAX_REQ_BYTES) {
        ssize_t n = recv(cfd, req + got, SRV_MAX_REQ_BYTES - got, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        got += (size_t)n;
        req[got] = '\0';
        if (!hdr_end) {
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                hdr_len = (size_t)(hdr_end - req) + 4u;
                size_t exp_len = 0u;
                const char *exp_hdr = find_http_header(req, hdr_end, "Expect", &exp_len);
                if (exp_hdr && ascii_contains_ci(exp_hdr, exp_len, "100-continue")) {
                    (void)send_all(cfd, "HTTP/1.1 100 Continue\r\n\r\n", 25u);
                }
                size_t te_len = 0u;
                const char *te_hdr = find_http_header(req, hdr_end, "Transfer-Encoding", &te_len);
                if (te_hdr && ascii_contains_ci(te_hdr, te_len, "chunked")) {
                    is_chunked = true;
                    sb_init(&decoded_body, 1024u);
                    int ck = decode_chunked_body(req + hdr_len, got - hdr_len, &decoded_body);
                    if (ck == 1) break;
                    if (ck < 0) {
                        bad_chunked = true;
                        break;
                    }
                } else {
                    size_t clen = 0u;
                    size_t cl_vlen = 0u;
                    const char *cl = find_http_header(req, hdr_end, "Content-Length", &cl_vlen);
                    if (cl && cl_vlen > 0u) {
                        errno = 0;
                        unsigned long long parsed = strtoull(cl, NULL, 10);
                        if (errno == ERANGE || parsed > (unsigned long long)(SRV_MAX_REQ_BYTES - hdr_len)) {
                            payload_too_large = true;
                            break;
                        }
                        clen = (size_t)parsed;
                    }
                    expected_total = hdr_len + clen;
                    if (got >= expected_total) break;
                }
            }
        } else if (is_chunked) {
            int ck = decode_chunked_body(req + hdr_len, got - hdr_len, &decoded_body);
            if (ck == 1) break;
            if (ck < 0) {
                bad_chunked = true;
                break;
            }
        } else if (got >= expected_total) {
            break;
        }
    }

    if (is_chunked && got >= SRV_MAX_REQ_BYTES && !bad_chunked) {
        if (decode_chunked_body(req + hdr_len, got - hdr_len, &decoded_body) != 1) payload_too_large = true;
    }

    if (payload_too_large) {
        const char *err = "{\"error\":{\"message\":\"Payload Too Large\"}}";
        send_http_response(cfd, "413 Payload Too Large", "application/json", err, strlen(err));
        sb_free(&decoded_body);
        free(req);
        return;
    }
    if (bad_chunked) {
        const char *err = "{\"error\":{\"message\":\"Malformed chunked encoding\"}}";
        send_http_response(cfd, "400 Bad Request", "application/json", err, strlen(err));
        sb_free(&decoded_body);
        free(req);
        return;
    }
    if (got == 0u || !hdr_end) {
        sb_free(&decoded_body);
        free(req);
        return;
    }

    char method[16] = {0}, path[256] = {0};
    sscanf(req, "%15s %255s", method, path);
    const char *body = is_chunked ? (decoded_body.data ? decoded_body.data : "") : (hdr_end + 4);

    if (strcmp(method, "OPTIONS") == 0) {
        send_http_response(cfd, "204 No Content", "text/plain", NULL, 0);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/") == 0) {
        send_http_response(cfd, "200 OK", "text/html; charset=utf-8", k_embedded_ui_html, strlen(k_embedded_ui_html));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        char buf[384];
        int n = snprintf(buf, sizeof(buf),
                         "{\"status\":\"ok\",\"engine\":\"hexrex\",\"arch\":\"%s\","
                         "\"target\":\"Hexagon v81 / Fold8 Ultra\",\"model\":\"%s\","
                         "\"dflash2\":%s,\"tree_nodes\":%d,\"adaptive_tree\":%s,"
                         "\"max_seq\":%d,\"resident_seq\":%u,\"draft_cdsp\":%s,\"cdsp\":%s}",
                         ctx->is_qwen4 ? "qwen4" : "lfm3", ctx->model_id, ctx->use_draft ? "true" : "false",
                         ctx->tree_nodes, ctx->use_draft && ctx->dstate.adaptive_tree ? "true" : "false", ctx->max_seq,
                         ctx->is_qwen4 ? (uint32_t)ctx->max_seq : ctx->state.resident_seq,
                         ctx->use_draft && ctx->dsp && hexrex_sess_is_cdsp(ctx->dsp) && ctx->dstate.dsp_ring_active &&
                                 ctx->draft.all_layers_ring_ready
                             ? "true"
                             : "false",
                         ctx->dsp && hexrex_sess_is_cdsp(ctx->dsp) &&
                                 (ctx->is_qwen4 ? ctx->qstate.dsp_ring_active
                                                : (ctx->state.dsp_ring_active && ctx->model.all_layers_ring_ready))
                             ? "true"
                             : "false");
        send_http_response(cfd, "200 OK", "application/json", buf, (size_t)n);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        char buf[384];
        int n = snprintf(buf, sizeof(buf),
                         "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                         "\"created\":1766448000,\"owned_by\":\"hexrex\"}]}",
                         ctx->model_id);
        send_http_response(cfd, "200 OK", "application/json", buf, (size_t)n);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
        pthread_mutex_lock(&ctx->stats_mu);
        double pre_tps = ctx->last_prefill_tps;
        double dec_tps = ctx->last_decode_tps;
        double acc = ctx->last_accept;
        pthread_mutex_unlock(&ctx->stats_mu);
        uint64_t reqs = atomic_load_explicit(&ctx->total_requests, memory_order_relaxed);
        uint64_t toks = atomic_load_explicit(&ctx->total_tokens, memory_order_relaxed);
        uint64_t rops = atomic_load_explicit(&ctx->ring_ops, memory_order_relaxed);
        uint64_t chits = atomic_load_explicit(&ctx->prefix_cache_hits, memory_order_relaxed);
        uint64_t creuse = atomic_load_explicit(&ctx->prefix_tokens_reused, memory_order_relaxed);

        char buf[768];
        int n = snprintf(buf, sizeof(buf),
                         "{\"model\":\"%s\",\"arch\":\"%s\",\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,"
                         "\"dflash2_enabled\":%s,\"dflash2_accept\":%.2f,\"tree_nodes\":%d,"
                         "\"prefix_cache_hits\":%llu,\"prefix_tokens_reused\":%llu,"
                         "\"peak_rss_mib\":%.2f,\"soc_temp_c\":%.1f,"
                         "\"total_requests\":%llu,\"total_tokens\":%llu,\"ring_ops\":%llu}",
                         ctx->model_id, ctx->is_qwen4 ? "qwen4" : "lfm3", pre_tps, dec_tps,
                         ctx->use_draft ? "true" : "false", acc, ctx->tree_nodes, (unsigned long long)chits,
                         (unsigned long long)creuse, hexrex_get_peak_rss_bytes() / 1048576.0, hexrex_get_soc_temp_c(),
                         (unsigned long long)reqs, (unsigned long long)toks, (unsigned long long)rops);
        send_http_response(cfd, "200 OK", "application/json", buf, (size_t)n);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0)) {
        handle_chat_completions(ctx, cfd, body, false);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions?metrics=1") == 0) {
        handle_chat_completions(ctx, cfd, body, true);
    } else {
        const char *nf = "{\"error\":{\"message\":\"Not Found\"}}";
        send_http_response(cfd, "404 Not Found", "application/json", nf, strlen(nf));
    }

    sb_free(&decoded_body);
    free(req);
}

typedef struct {
    srv_ctx_t *ctx;
    int cfd;
} cli_task_t;

static void *client_thread_main(void *arg) {
    cli_task_t *t = (cli_task_t *)arg;
    srv_ctx_t *ctx = t->ctx;
    int cfd = t->cfd;
    free(t);
    handle_client(ctx, cfd);
    close(cfd);
    pthread_mutex_lock(&ctx->cli_mu);
    ctx->active_clients--;
    if (ctx->active_clients == 0) pthread_cond_signal(&ctx->cli_cv);
    pthread_mutex_unlock(&ctx->cli_mu);
    return NULL;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *draft_path = NULL;
    const char *engram_path = NULL;
    const char *tok_path = NULL;
    const char *bind_host = "127.0.0.1";
    const char *custom_model_id = NULL;
    int port = 8080;
    bool adaptive_tree = false, ja_draft = false;
    int tree_nodes = 33;
    int max_seq = 0;
    int resident_seq = LFM3_RESIDENT;
    int ram_budget_mb = 2048;
    int nthreads = 4;
    bool ufs_stream = true;
    bool use_cpu = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc)
            model_path = argv[++i];
        else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc)
            draft_path = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc)
            engram_path = argv[++i];
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc)
            tok_path = argv[++i];
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc)
            custom_model_id = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc)
            bind_host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc)
            port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--adaptive-tree") == 0)
            adaptive_tree = true;
        else if (strcmp(argv[i], "--ja-draft") == 0)
            ja_draft = true;
        else if (strcmp(argv[i], "--tree-nodes") == 0 && i + 1 < argc)
            tree_nodes = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc)
            max_seq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--resident-seq") == 0 && i + 1 < argc)
            resident_seq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ram-budget-mb") == 0 && i + 1 < argc)
            ram_budget_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-ufs-stream") == 0)
            ufs_stream = false;
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
            nthreads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cpu") == 0)
            use_cpu = true;
    }

    if (!model_path || !tok_path || (custom_model_id && strlen(custom_model_id) > 96u)) {
        fprintf(stderr,
                "Usage: %s --model <lfm3_or_qwen4.hxr> --tokenizer <tokenizer.json> "
                "[--draft <dflash2.hxr>] [--engram <table.hxen>] [--ram-budget-mb 2048] "
                "[--max-seq N] [--resident-seq N] [--tree-nodes 33] [--adaptive-tree] [--ja-draft] [--host 127.0.0.1] "
                "[--port 8080] "
                "[--threads 4] [--cpu]\n",
                argv[0]);
        return 1;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);
    hexrex_set_num_threads(nthreads);

    /* Auto-detect model architecture from .hxr header (LFM3-1.7B vs Qwen4-35B-A3B) */
    hxr_file_t probe;
    if (hxr_open(&probe, model_path, false) != HEXREX_OK) {
        fprintf(stderr, "[ERROR] Failed to open model header: %s\n", model_path);
        return 1;
    }
    uint32_t arch = probe.hdr.arch;
    hxr_close(&probe);

    srv_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.is_qwen4 = (arch == HXR_ARCH_QWEN4_35B_A3B);
    if (adaptive_tree && tree_nodes > (int)DF2_FOLD8_MAX_NODES) tree_nodes = DF2_FOLD8_MAX_NODES;
    ctx.tree_nodes = tree_nodes;
    if (!max_seq) max_seq = ctx.is_qwen4 ? 2048 : (int)LFM3_CONTEXT;
    if (resident_seq > max_seq) resident_seq = max_seq;
    if (max_seq < 64 || (!ctx.is_qwen4 && (max_seq > (int)LFM3_CONTEXT || resident_seq < 64 ||
                                           resident_seq > (int)LFM3_RESIDENT || max_seq > resident_seq * 11))) {
        fprintf(stderr, "[ERROR] Invalid --max-seq or --resident-seq (LFM3 needs 64..24576 resident rows and up to 11x "
                        "total, max 262144)\n");
        return 1;
    }
    ctx.max_seq = max_seq;
    ctx.model_id = custom_model_id ? custom_model_id : (ctx.is_qwen4 ? "qwen4-35b-a3b-hx4" : "lfm3-1.7b-hx4");
    pthread_mutex_init(&ctx.req_mu, NULL);
    pthread_mutex_init(&ctx.stats_mu, NULL);
    pthread_mutex_init(&ctx.cli_mu, NULL);
    pthread_cond_init(&ctx.cli_cv, NULL);
    atomic_init(&ctx.req_cancel, 0);
    atomic_init(&ctx.prefilled, 0u);
    atomic_init(&ctx.cooling, false);
    atomic_init(&ctx.total_requests, 0u);
    atomic_init(&ctx.total_tokens, 0u);
    atomic_init(&ctx.ring_ops, 0u);
    atomic_init(&ctx.prefix_cache_hits, 0u);
    atomic_init(&ctx.prefix_tokens_reused, 0u);

    ctx.job_prompt_ids = (int32_t *)calloc((size_t)max_seq, sizeof(int32_t));
    ctx.kv_tokens = (int32_t *)calloc((size_t)max_seq, sizeof(int32_t));
    if (!ctx.job_prompt_ids || !ctx.kv_tokens) {
        fprintf(stderr, "[ERROR] OOM allocating prompt/KV token tables\n");
        free(ctx.job_prompt_ids);
        free(ctx.kv_tokens);
        return 1;
    }

    if (!use_cpu) {
        if (hexrex_sess_open(&ctx.dsp, false) != HEXREX_OK) ctx.dsp = NULL;
    }
    if (hexrex_tok_load(&ctx.tok, tok_path) != 0) {
        fprintf(stderr, "[ERROR] Failed to load tokenizer: %s\n", tok_path);
        free(ctx.job_prompt_ids);
        free(ctx.kv_tokens);
        return 1;
    }

    if (ctx.is_qwen4) {
        if (qwen4_model_load(&ctx.qmodel, model_path, engram_path, (size_t)ram_budget_mb * 1024ULL * 1024ULL,
                             ufs_stream, ctx.dsp) != HEXREX_OK ||
            qwen4_state_alloc(&ctx.qstate, &ctx.qmodel, (uint32_t)max_seq) != HEXREX_OK) {
            fprintf(stderr, "[ERROR] Failed to load Qwen4 model: %s\n", model_path);
            return 1;
        }
        (void)qwen4_prefix_snap_init(&ctx.qsnap_sys, &ctx.qmodel, (uint32_t)max_seq, false);
        (void)qwen4_prefix_snap_init(&ctx.qsnap_turn, &ctx.qmodel, (uint32_t)max_seq, true);
        (void)qwen4_prefix_snap_init(&ctx.qsnap_post, &ctx.qmodel, (uint32_t)max_seq, false);
    } else {
        if (lfm3_model_load(&ctx.model, model_path, ctx.dsp) != HEXREX_OK ||
            lfm3_state_alloc(&ctx.state, &ctx.model, (uint32_t)resident_seq, 64u) != HEXREX_OK) {
            fprintf(stderr, "[ERROR] Failed to load LFM3 model: %s\n", model_path);
            return 1;
        }
        if (!custom_model_id && ctx.model.layers[0].w1.desc->dtype == HXR_DTYPE_W4A8_V81)
            ctx.model_id = "lfm3-1.7b-w4a8";
        (void)lfm3_prefix_snap_init(&ctx.snap_sys, (uint32_t)resident_seq, false);
        (void)lfm3_prefix_snap_init(&ctx.snap_turn, (uint32_t)resident_seq, true);
        (void)lfm3_prefix_snap_init(&ctx.snap_post, (uint32_t)resident_seq, false);

        if (draft_path) {
            if (dflash2_model_load(&ctx.draft, draft_path, ctx.dsp) != HEXREX_OK ||
                dflash2_state_alloc_for_chat(&ctx.dstate, &ctx.draft, &ctx.model, (uint32_t)resident_seq,
                                             ja_draft ? ctx.tok : NULL) != HEXREX_OK) {
                fprintf(stderr, "[ERROR] Failed to load DFlash2 drafter: %s\n", draft_path);
                return 1;
            }
            ctx.dstate.adaptive_tree = adaptive_tree;
            ctx.dstate.batch_context = hexrex_sess_has_ffn_hx4(ctx.dsp);
            ctx.use_draft = true;
        }
    }

    /* Allocate 128-byte aligned lock-free C11 SPSC ring buffer & start inference worker */
    if (posix_memalign((void **)&ctx.ring, 128u, sizeof(hexrex_ring_shm_t)) != 0) {
        fprintf(stderr, "[ERROR] OOM for lock-free ring\n");
        return 1;
    }
    hexrex_ring_init(ctx.ring);
#ifdef __ANDROID__
    ctx.thermal = AThermal_acquireManager();
#endif
    pthread_create(&ctx.worker_tid, NULL, inference_worker_main, &ctx);
    while (!atomic_load_explicit(&ctx.ring->dsp_ready, memory_order_acquire)) {
        struct timespec ts = {0, 100000};
        nanosleep(&ts, NULL);
    }

#ifdef HEXREX_APP
    /* The Android client speaks the same streaming protocol over an
     * app-private socket. No TCP listener or network permission. */
    struct sockaddr_un addr = {.sun_family = AF_UNIX};
    if (strlen(bind_host) >= sizeof(addr.sun_path) || bind_host[0] != '/') return 1;
    strcpy(addr.sun_path, bind_host);
    unlink(addr.sun_path);
    int sfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (sfd < 0) return 1;
#else
    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        perror("socket");
        return 1;
    }
    int one = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, bind_host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[ERROR] Invalid bind host: %s\n", bind_host);
        return 1;
    }
#endif
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        return 1;
    }
    if (listen(sfd, 32) != 0) {
        perror("listen");
        return 1;
    }

#ifdef HEXREX_APP
    fprintf(stderr, "[HEXREX SERVER] App socket ready. SPSC-ring=READY\n");
    (void)port;
#else
    fprintf(stderr,
            "[HEXREX SERVER] Listening on http://%s:%d | arch=%s | model=%s | dflash2=%s(tree=%d) | "
            "SPSC-ring=READY | PeakRSS=%.2f MiB\n",
            bind_host, port, ctx.is_qwen4 ? "qwen4" : "lfm3", ctx.model_id, ctx.use_draft ? "ON" : "OFF",
            ctx.tree_nodes, hexrex_get_peak_rss_bytes() / 1048576.0);
#endif
    fflush(stderr);

    while (!g_stop) {
        struct timeval tv = {0, 250000};
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(sfd, &rfds);
        int sel = select(sfd + 1, &rfds, NULL, NULL, &tv);
        if (sel <= 0) continue;

        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) continue;
#ifndef HEXREX_APP
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#endif

        pthread_mutex_lock(&ctx.cli_mu);
        bool can_spawn = (ctx.active_clients < SRV_MAX_CLIENTS);
        if (can_spawn) ctx.active_clients++;
        pthread_mutex_unlock(&ctx.cli_mu);

        if (can_spawn) {
            cli_task_t *task = (cli_task_t *)malloc(sizeof(cli_task_t));
            pthread_t ctid;
            if (task) {
                task->ctx = &ctx;
                task->cfd = cfd;
                pthread_attr_t attr;
                pthread_attr_init(&attr);
                pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
                if (pthread_create(&ctid, &attr, client_thread_main, task) == 0) {
                    pthread_attr_destroy(&attr);
                    continue;
                }
                pthread_attr_destroy(&attr);
                free(task);
            }
            pthread_mutex_lock(&ctx.cli_mu);
            ctx.active_clients--;
            if (ctx.active_clients == 0) pthread_cond_signal(&ctx.cli_cv);
            pthread_mutex_unlock(&ctx.cli_mu);
        }
        handle_client(&ctx, cfd);
        close(cfd);
    }

    close(sfd);
    atomic_store_explicit(&ctx.req_cancel, 1, memory_order_release);
    pthread_mutex_lock(&ctx.cli_mu);
    while (ctx.active_clients > 0) {
        pthread_cond_wait(&ctx.cli_cv, &ctx.cli_mu);
    }
    pthread_mutex_unlock(&ctx.cli_mu);

    atomic_store_explicit(&ctx.ring->shutdown, 1u, memory_order_release);
    pthread_join(ctx.worker_tid, NULL);
#ifdef __ANDROID__
    if (ctx.thermal) AThermal_releaseManager(ctx.thermal);
#endif
    free(ctx.ring);
    if (ctx.is_qwen4) {
        qwen4_prefix_snap_free(&ctx.qsnap_sys);
        qwen4_prefix_snap_free(&ctx.qsnap_turn);
        qwen4_prefix_snap_free(&ctx.qsnap_post);
        qwen4_state_free(&ctx.qstate);
        qwen4_model_free(&ctx.qmodel);
    } else {
        if (ctx.use_draft) {
            dflash2_state_free(&ctx.dstate);
            dflash2_model_free(&ctx.draft);
        }
        lfm3_prefix_snap_free(&ctx.snap_sys);
        lfm3_prefix_snap_free(&ctx.snap_turn);
        lfm3_prefix_snap_free(&ctx.snap_post);
        lfm3_state_free(&ctx.state);
        lfm3_model_free(&ctx.model);
    }
    free(ctx.kv_tokens);
    free(ctx.job_prompt_ids);
    hexrex_tok_free(ctx.tok);
    if (ctx.dsp) hexrex_sess_close(ctx.dsp);
    pthread_cond_destroy(&ctx.cli_cv);
    pthread_mutex_destroy(&ctx.cli_mu);
    pthread_mutex_destroy(&ctx.stats_mu);
    pthread_mutex_destroy(&ctx.req_mu);
    return 0;
}
