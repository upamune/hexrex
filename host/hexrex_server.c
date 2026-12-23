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
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/select.h>

#include "../include/hexrex_types.h"
#include "../include/hexrex_ring.h"
#include "../include/hexrex_fastrpc.h"
#include "../include/hexrex_tokenizer.h"
#include "../include/hexrex_lfm3.h"
#include "../include/hexrex_dflash2.h"

#define SRV_MAX_REQ_BYTES   (512 * 1024)
#define SRV_MAX_PROMPT_TOKS 2048
#define SRV_MAX_GEN_TOKS    2048

/* ============================================================================
 * Embedded Single-File Dark-Mode Chat + Live NPU Telemetry UI (GET /)
 * ============================================================================ */
static const char k_embedded_ui_html[] =
    "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
    "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
    "<title>HEXREX — Hexagon v81 Bare-Metal LLM Engine</title>"
    "<style>"
    ":root{--bg:#0b0f17;--card:#131a26;--bd:#233044;--fg:#e6edf7;--mut:#8b9bb4;--acc:#38bdf8;--ok:#34d399;}"
    "*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 "
    "system-ui,-apple-system,sans-serif;display:flex;flex-direction:column;height:100vh}"
    "header{padding:12px 18px;border-bottom:1px solid "
    "var(--bd);display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;background:var(--"
    "card)}"
    ".brand{font-weight:700;letter-spacing:.04em;color:var(--acc)}.stats{display:flex;flex-wrap:wrap;gap:14px;font-"
    "size:12px;color:var(--mut)}"
    ".stats b{color:var(--ok);font-family:ui-monospace,monospace}"
    "main{flex:1;overflow-y:auto;padding:16px;max-width:920px;width:100%;margin:0 "
    "auto;display:flex;flex-direction:column;gap:12px}"
    ".msg{padding:12px 14px;border-radius:10px;border:1px solid var(--bd);white-space:pre-wrap;word-break:break-word}"
    ".user{background:#172235;align-self:flex-end;max-width:85%}.asst{background:var(--card);align-self:flex-start;max-"
    "width:92%}"
    ".think{font-size:12px;color:var(--mut);border-left:2px solid var(--acc);padding-left:8px;margin-bottom:8px}"
    "footer{border-top:1px solid var(--bd);background:var(--card);padding:12px 16px}"
    "form{max-width:920px;margin:0 auto;display:flex;gap:8px}"
    "textarea{flex:1;resize:none;height:44px;background:var(--bg);color:var(--fg);border:1px solid "
    "var(--bd);border-radius:8px;padding:10px;font:inherit}"
    "button{background:var(--acc);color:#06121f;border:0;border-radius:8px;padding:0 "
    "18px;font-weight:700;cursor:pointer}"
    "button:disabled{opacity:.5;cursor:default}"
    "</style></head><body>"
    "<header><div class=\"brand\">HEXREX // Hexagon v81 Bare-Metal Engine</div>"
    "<div class=\"stats\" id=\"st\">Loading metrics...</div></header>"
    "<main id=\"chat\"></main>"
    "<footer><form id=\"f\"><textarea id=\"inp\" placeholder=\"Ask HEXREX (LFM3-1.7B + DFlash2)...\"></textarea>"
    "<button id=\"btn\" type=\"submit\">Send</button></form></footer>"
    "<script>"
    "const "
    "chat=document.getElementById('chat'),st=document.getElementById('st'),inp=document.getElementById('inp'),btn="
    "document.getElementById('btn');"
    "const hist=[];"
    "async function poll(){try{const r=await fetch('/metrics');const m=await r.json();"
    "st.innerHTML=`Prefill <b>${m.prefill_tok_s.toFixed(1)} tok/s</b> | Decode <b>${m.decode_tok_s.toFixed(1)} "
    "tok/s</b> | "
    "DFlash2 <b>${m.dflash2_enabled?m.dflash2_accept.toFixed(2)+' tok/cyc (T='+m.tree_nodes+')':'OFF'}</b> | "
    "RSS <b>${m.peak_rss_mib.toFixed(0)} MiB</b> | Ring <b>${m.ring_ops}</b>`;}"
    "catch(e){}}poll();setInterval(poll,2000);"
    "function addMsg(role,txt){const d=document.createElement('div');d.className='msg "
    "'+(role==='user'?'user':'asst');d.textContent=txt;chat.appendChild(d);chat.scrollTop=chat.scrollHeight;return d;}"
    "document.getElementById('f').onsubmit=async(e)=>{e.preventDefault();const "
    "q=inp.value.trim();if(!q)return;inp.value='';"
    "hist.push({role:'user',content:q});addMsg('user',q);const el=addMsg('assistant','...');btn.disabled=true;"
    "let acc='';try{const resp=await "
    "fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},"
    "body:JSON.stringify({model:'lfm3-1.7b-hx4',messages:hist,max_tokens:128,stream:true})});"
    "const rd=resp.body.getReader(),dec=new TextDecoder();let buf='';"
    "while(true){const{value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});"
    "let idx;while((idx=buf.indexOf('\\n\\n'))>=0){const line=buf.slice(0,idx).trim();buf=buf.slice(idx+2);"
    "if(!line.startsWith('data:'))continue;const data=line.slice(5).trim();if(data==='[DONE]')break;"
    "const j=JSON.parse(data);const c=j.choices&&j.choices[0]&&j.choices[0].delta&&j.choices[0].delta.content;"
    "if(c){acc+=c;el.textContent=acc;chat.scrollTop=chat.scrollHeight;}}}hist.push({role:'assistant',content:acc});"
    "poll();}"
    "catch(err){el.textContent='Error: '+err;}btn.disabled=false;};"
    "</script></body></html>";

/* ============================================================================
 * Server State + Lock-Free C11 SPSC Ring Worker
 * ============================================================================ */
typedef struct {
    int32_t prompt_ids[SRV_MAX_PROMPT_TOKS];
    int n_prompt;
    int max_tokens;
    int tree_nodes;
    double prefill_tok_s;
    double decode_tok_s;
    double dflash2_accept;
    int gen_count;
} srv_job_t;

typedef struct {
    hexrex_dsp_session_t *dsp;
    hexrex_tokenizer_t *tok;
    lfm3_model_t model;
    lfm3_state_t state;
    dflash2_model_t draft;
    dflash2_state_t dstate;
    bool use_draft;
    int tree_nodes;
    const char *model_id;

    /* Lock-free C11 SPSC ring buffer (HTTP handler <-> Inference Worker) */
    hexrex_ring_shm_t *ring;
    srv_job_t cur_job;
    pthread_mutex_t req_mu;   /* Serializes concurrent HTTP requests onto the SPSC ring */
    pthread_mutex_t stats_mu; /* Protects floating-point telemetry snapshots */
    pthread_t worker_tid;
    _Atomic int req_cancel; /* Set by HTTP thread if client disconnects during SSE */

    /* Telemetry (atomic counters + mutex-guarded float rates for TSan-clean GET /metrics) */
    double last_prefill_tps;
    double last_decode_tps;
    double last_accept;
    _Atomic uint64_t total_requests;
    _Atomic uint64_t total_tokens;
    _Atomic uint64_t ring_ops;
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

static void *inference_worker_main(void *arg) {
    srv_ctx_t *ctx = (srv_ctx_t *)arg;
    float *logits = (float *)malloc(LFM3_VOCAB * sizeof(float));
    int32_t eos_id = hexrex_tok_eos_id(ctx->tok);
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
        lfm3_state_reset(&ctx->state);
        if (ctx->use_draft) dflash2_state_reset(&ctx->dstate);

        double t_pre0 = hexrex_now_sec();
        int rc = HEXREX_OK;
        if (ctx->use_draft) {
            rc = dflash2_prefill_and_prime(&ctx->model, &ctx->state, &ctx->draft, &ctx->dstate, job->prompt_ids,
                                           (uint32_t)job->n_prompt, logits);
        } else {
            rc = lfm3_forward_seq(&ctx->model, &ctx->state, job->prompt_ids, (uint32_t)job->n_prompt, false, false,
                                  logits);
        }
        double pre_sec = hexrex_now_sec() - t_pre0;
        job->prefill_tok_s = job->n_prompt / (pre_sec > 1e-9 ? pre_sec : 1e-9);

        if (rc != HEXREX_OK) {
            ring_push_token(ctx, cmd.seq, 0, -1);
            continue;
        }

        int n_gen = 0;
        int32_t next_tok = lfm3_argmax(logits, LFM3_VOCAB);
        bool cancelled = atomic_load_explicit(&ctx->req_cancel, memory_order_acquire) != 0;
        if (!cancelled && next_tok != eos_id && job->max_tokens > 0) {
            if (!ring_push_token(ctx, cmd.seq, next_tok, 0))
                cancelled = true;
            else
                n_gen++;
        }

        double t_dec0 = hexrex_now_sec();
        uint32_t cycles = 0u, accepted = 0u;
        while (!cancelled && n_gen < job->max_tokens && next_tok != eos_id) {
            if (atomic_load_explicit(&ctx->ring->shutdown, memory_order_acquire) != 0u ||
                atomic_load_explicit(&ctx->req_cancel, memory_order_acquire) != 0) {
                cancelled = true;
                break;
            }
            if (ctx->use_draft) {
                int32_t chunk[32];
                uint32_t n_acc = 0u;
                rc = dflash2_step_greedy(&ctx->model, &ctx->state, &ctx->draft, &ctx->dstate, next_tok,
                                         (uint32_t)job->tree_nodes, chunk, &n_acc);
                if (rc != HEXREX_OK || n_acc == 0u) break;
                cycles++;
                accepted += n_acc;
                for (uint32_t a = 0; a < n_acc && n_gen < job->max_tokens; ++a) {
                    next_tok = chunk[a];
                    if (next_tok == eos_id) break;
                    if (!ring_push_token(ctx, cmd.seq, next_tok, 0)) {
                        cancelled = true;
                        break;
                    }
                    n_gen++;
                }
            } else {
                rc = lfm3_forward_seq(&ctx->model, &ctx->state, &next_tok, 1u, false, false, logits);
                if (rc != HEXREX_OK) break;
                next_tok = lfm3_argmax(logits, LFM3_VOCAB);
                if (next_tok == eos_id) break;
                if (!ring_push_token(ctx, cmd.seq, next_tok, 0)) {
                    cancelled = true;
                    break;
                }
                n_gen++;
            }
        }
        double dec_sec = hexrex_now_sec() - t_dec0;
        job->gen_count = n_gen;
        job->decode_tok_s = (n_gen > 1 ? (n_gen - 1) : 1) / (dec_sec > 1e-9 ? dec_sec : 1e-9);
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

/* Parse POST /v1/chat/completions body -> LFM3 ChatML prompt + max_tokens + stream flag */
static int parse_chat_request(const char *body, sbuf_t *out_prompt, int *out_max_tokens, bool *out_stream) {
    if (!body || !out_prompt || !out_prompt->data || !out_max_tokens || !out_stream) return -1;
    *out_max_tokens = 128;
    *out_stream = false;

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
            if (mt > 0 && mt <= SRV_MAX_GEN_TOKS) *out_max_tokens = (int)mt;
            p = skip_json_val(p);
        } else if (strcmp(key.data, "stream") == 0) {
            if (strncmp(p, "true", 4) == 0) *out_stream = true;
            p = skip_json_val(p);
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
                sbuf_t role, content;
                sb_init(&role, 32);
                sb_init(&content, 512);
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
                    } else {
                        p = skip_json_val(p);
                    }
                    sb_free(&mk);
                    if (!p) break;
                }
                if (role.data && role.len > 0) {
                    if (strcmp(role.data, "system") == 0) has_system = true;
                    sb_append(&msgs_buf, "<|im_start|>");
                    sb_append(&msgs_buf, role.data);
                    sb_append(&msgs_buf, "\n");
                    if (content.data && content.len > 0) {
                        sb_append_n(&msgs_buf, content.data, content.len);
                    }
                    sb_append(&msgs_buf, "<|im_end|>\n");
                    msg_count++;
                }
                sb_free(&role);
                sb_free(&content);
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

    if (has_tools && !has_system) {
        sb_append(out_prompt, "<|im_start|>system\n");
        sb_append_n(out_prompt, tools_doc.data, tools_doc.len);
        sb_append(out_prompt, "<|im_end|>\n");
    }
    sb_append_n(out_prompt, msgs_buf.data, msgs_buf.len);
    sb_append(out_prompt, "<|im_start|>assistant\n");

    sb_free(&tools_doc);
    sb_free(&msgs_buf);
    return (out_prompt->len > 0) ? 0 : -1;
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
        const char *tc_end = strstr(tc_open, "</tool_call>");
        const char *fn_open = strstr(tc_open, "<function=");
        if (!fn_open || (tc_end && fn_open > tc_end)) {
            p = tc_end ? (tc_end + 12) : (tc_open + 11);
            continue;
        }
        const char *fn_gt = strchr(fn_open + 10, '>');
        if (!fn_gt) break;

        sbuf_t fn_name;
        sb_init(&fn_name, 64);
        sb_append_n(&fn_name, fn_open + 10, (size_t)(fn_gt - (fn_open + 10)));

        const char *fn_close = strstr(fn_gt + 1, "</function>");
        const char *scan_end = fn_close ? fn_close : (tc_end ? tc_end : fn_gt + strlen(fn_gt));

        /* Build JSON object of <parameter=KEY>VAL</parameter> */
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

        if (*out_num_tool_calls > 0) sb_append(out_tool_calls_json, ",");
        char idbuf[64];
        snprintf(idbuf, sizeof(idbuf), "{\"id\":\"call_%d\",\"type\":\"function\",\"function\":{\"name\":\"",
                 *out_num_tool_calls);
        sb_append(out_tool_calls_json, idbuf);
        sb_append_json_escaped(out_tool_calls_json, fn_name.data, fn_name.len);
        sb_append(out_tool_calls_json, "\",\"arguments\":\"");
        sb_append_json_escaped(out_tool_calls_json, args_json.data, args_json.len);
        sb_append(out_tool_calls_json, "\"}}");
        (*out_num_tool_calls)++;

        sb_free(&fn_name);
        sb_free(&args_json);
        p = tc_end ? (tc_end + 12) : (fn_close ? fn_close + 11 : scan_end);
        while (*p == ' ' || *p == '\n' || *p == '\r') p++;
    }
    sb_append(out_tool_calls_json, "]");
}

/* ============================================================================
 * HTTP Socket Helpers & Request Router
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

static void handle_chat_completions(srv_ctx_t *ctx, int cfd, const char *body) {
    sbuf_t prompt_str;
    sb_init(&prompt_str, 2048);
    int max_tokens = 128;
    bool stream = false;

    if (parse_chat_request(body, &prompt_str, &max_tokens, &stream) != 0) {
        sb_free(&prompt_str);
        const char *err = "{\"error\":{\"message\":\"Invalid JSON or missing messages\"}}";
        send_http_response(cfd, "400 Bad Request", "application/json", err, strlen(err));
        return;
    }

    pthread_mutex_lock(&ctx->req_mu);
    atomic_store_explicit(&ctx->req_cancel, 0, memory_order_release);

    srv_job_t *job = &ctx->cur_job;
    memset(job, 0, sizeof(*job));
    job->n_prompt = hexrex_tok_encode(ctx->tok, prompt_str.data, true, job->prompt_ids, SRV_MAX_PROMPT_TOKS);
    job->max_tokens = max_tokens;
    job->tree_nodes = ctx->tree_nodes;
    sb_free(&prompt_str);

    if (job->n_prompt <= 0) {
        pthread_mutex_unlock(&ctx->req_mu);
        const char *err = "{\"error\":{\"message\":\"Failed to tokenize prompt\"}}";
        send_http_response(cfd, "400 Bad Request", "application/json", err, strlen(err));
        return;
    }

    /* Enqueue job onto the lock-free C11 SPSC ring buffer! */
    static uint32_t g_seq = 1u;
    uint32_t seq = g_seq++;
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
        bool client_alive = send_all(cfd, sse_hdr, strlen(sse_hdr));
        if (!client_alive) atomic_store_explicit(&ctx->req_cancel, 1, memory_order_release);

        int hit_eos = 0;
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
                hit_eos = (cpl.checksum != 0u);
                break;
            }
            if (!client_alive) continue;
            int32_t tid = (int32_t)cpl.checksum;
            char *piece = hexrex_tok_decode(ctx->tok, &tid, 1);
            if (piece) {
                sbuf_t chunk;
                sb_init(&chunk, 256);
                sb_append(&chunk, "data: {\"id\":\"");
                sb_append(&chunk, cid);
                sb_append(&chunk, "\",\"object\":\"chat.completion.chunk\",\"model\":\"");
                sb_append(&chunk, ctx->model_id);
                sb_append(&chunk, "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"");
                sb_append_json_escaped(&chunk, piece, strlen(piece));
                sb_append(&chunk, "\"},\"finish_reason\":null}]}\n\n");
                if (!send_all(cfd, chunk.data, chunk.len)) {
                    client_alive = false;
                    atomic_store_explicit(&ctx->req_cancel, 1, memory_order_release);
                }
                sb_free(&chunk);
                free(piece);
            }
        }
        if (client_alive) {
            sbuf_t fin;
            sb_init(&fin, 256);
            sb_append(&fin, "data: {\"id\":\"");
            sb_append(&fin, cid);
            sb_append(&fin, "\",\"object\":\"chat.completion.chunk\",\"model\":\"");
            sb_append(&fin, ctx->model_id);
            sb_append(&fin, "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"");
            sb_append(&fin, hit_eos ? "stop" : "length");
            sb_append(&fin, "\"}]}\n\ndata: [DONE]\n\n");
            (void)send_all(cfd, fin.data, fin.len);
            sb_free(&fin);
        }
    } else {
        int32_t gen_ids[SRV_MAX_GEN_TOKS];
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
                hit_eos = (cpl.checksum != 0u);
                break;
            }
            if (n_gen < SRV_MAX_GEN_TOKS) gen_ids[n_gen++] = (int32_t)cpl.checksum;
        }
        char *raw = hexrex_tok_decode(ctx->tok, gen_ids, n_gen);
        sbuf_t reasoning, content, tc_json;
        sb_init(&reasoning, 512);
        sb_init(&content, 512);
        sb_init(&tc_json, 512);
        int num_tc = 0;
        extract_lfm3_structured_response(raw ? raw : "", &reasoning, &content, &tc_json, &num_tc);
        free(raw);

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
                 "\"total_tokens\":%d},\"hexrex_metrics\":{\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,"
                 "\"dflash2_accept\":%.2f,\"peak_rss_mib\":%.2f}}",
                 num_tc > 0 ? "tool_calls" : (hit_eos ? "stop" : "length"), job->n_prompt, n_gen, job->n_prompt + n_gen,
                 job->prefill_tok_s, job->decode_tok_s, job->dflash2_accept, hexrex_get_peak_rss_bytes() / 1048576.0);
        sb_append(&resp, tail);

        send_http_response(cfd, "200 OK", "application/json", resp.data, resp.len);
        sb_free(&resp);
        sb_free(&reasoning);
        sb_free(&content);
        sb_free(&tc_json);
    }

    pthread_mutex_unlock(&ctx->req_mu);
}

static void handle_client(srv_ctx_t *ctx, int cfd) {
    struct timeval rtv = {5, 0};
    struct timeval stv = {10, 0};
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));

    char *req = (char *)malloc(SRV_MAX_REQ_BYTES + 1u);
    if (!req) return;

    size_t got = 0;
    size_t expected_total = 0;
    char *hdr_end = NULL;
    bool payload_too_large = false;

    while (got < SRV_MAX_REQ_BYTES) {
        ssize_t n = recv(cfd, req + got, SRV_MAX_REQ_BYTES - got, 0);
        if (n <= 0) break;
        got += (size_t)n;
        req[got] = '\0';
        if (!hdr_end) {
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                size_t hdr_len = (size_t)(hdr_end - req) + 4u;
                size_t clen = 0;
                const char *cl = strstr(req, "Content-Length:");
                if (!cl) cl = strstr(req, "content-length:");
                if (cl && cl < hdr_end) {
                    errno = 0;
                    unsigned long long parsed = strtoull(cl + 15, NULL, 10);
                    if (errno == ERANGE || parsed > (unsigned long long)(SRV_MAX_REQ_BYTES - hdr_len)) {
                        payload_too_large = true;
                        break;
                    }
                    clen = (size_t)parsed;
                }
                expected_total = hdr_len + clen;
                if (got >= expected_total) break;
            }
        } else if (got >= expected_total) {
            break;
        }
    }

    if (payload_too_large) {
        const char *err = "{\"error\":{\"message\":\"Payload Too Large\"}}";
        send_http_response(cfd, "413 Payload Too Large", "application/json", err, strlen(err));
        free(req);
        return;
    }
    if (got == 0 || !hdr_end) {
        free(req);
        return;
    }

    char method[16] = {0}, path[256] = {0};
    sscanf(req, "%15s %255s", method, path);
    const char *body = hdr_end + 4;

    if (strcmp(method, "OPTIONS") == 0) {
        send_http_response(cfd, "204 No Content", "text/plain", NULL, 0);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/") == 0) {
        send_http_response(cfd, "200 OK", "text/html; charset=utf-8", k_embedded_ui_html, strlen(k_embedded_ui_html));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        char buf[384];
        int n = snprintf(buf, sizeof(buf),
                         "{\"status\":\"ok\",\"engine\":\"hexrex\",\"target\":\"Hexagon v81 / Fold8 Ultra\","
                         "\"model\":\"%s\",\"dflash2\":%s,\"tree_nodes\":%d}",
                         ctx->model_id, ctx->use_draft ? "true" : "false", ctx->tree_nodes);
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

        char buf[512];
        int n = snprintf(buf, sizeof(buf),
                         "{\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,\"dflash2_enabled\":%s,"
                         "\"dflash2_accept\":%.2f,\"tree_nodes\":%d,\"peak_rss_mib\":%.2f,"
                         "\"soc_temp_c\":%.1f,\"total_requests\":%llu,\"total_tokens\":%llu,\"ring_ops\":%llu}",
                         pre_tps, dec_tps, ctx->use_draft ? "true" : "false", acc, ctx->tree_nodes,
                         hexrex_get_peak_rss_bytes() / 1048576.0, hexrex_get_soc_temp_c(), (unsigned long long)reqs,
                         (unsigned long long)toks, (unsigned long long)rops);
        send_http_response(cfd, "200 OK", "application/json", buf, (size_t)n);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0)) {
        handle_chat_completions(ctx, cfd, body);
    } else {
        const char *nf = "{\"error\":{\"message\":\"Not Found\"}}";
        send_http_response(cfd, "404 Not Found", "application/json", nf, strlen(nf));
    }

    free(req);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *draft_path = NULL;
    const char *tok_path = NULL;
    const char *bind_host = "127.0.0.1";
    int port = 8080;
    int tree_nodes = 33;
    int max_seq = 2048;
    int nthreads = 4;
    bool use_cpu = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc)
            model_path = argv[++i];
        else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc)
            draft_path = argv[++i];
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc)
            tok_path = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc)
            bind_host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc)
            port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tree-nodes") == 0 && i + 1 < argc)
            tree_nodes = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc)
            max_seq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
            nthreads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cpu") == 0)
            use_cpu = true;
    }

    if (!model_path || !tok_path) {
        fprintf(stderr,
                "Usage: %s --model <lfm3.hxr> --tokenizer <tokenizer.json> "
                "[--draft <dflash2.hxr>] [--tree-nodes 33] [--host 127.0.0.1] "
                "[--port 8080] [--threads 4] [--cpu]\n",
                argv[0]);
        return 1;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);
    hexrex_set_num_threads(nthreads);

    srv_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.tree_nodes = tree_nodes;
    ctx.model_id = "lfm3-1.7b-hx4";
    pthread_mutex_init(&ctx.req_mu, NULL);
    pthread_mutex_init(&ctx.stats_mu, NULL);
    atomic_init(&ctx.req_cancel, 0);
    atomic_init(&ctx.total_requests, 0u);
    atomic_init(&ctx.total_tokens, 0u);
    atomic_init(&ctx.ring_ops, 0u);

    if (!use_cpu) {
        if (hexrex_sess_open(&ctx.dsp, false) != HEXREX_OK) ctx.dsp = NULL;
    }
    if (hexrex_tok_load(&ctx.tok, tok_path) != 0) {
        fprintf(stderr, "[ERROR] Failed to load tokenizer: %s\n", tok_path);
        return 1;
    }
    if (lfm3_model_load(&ctx.model, model_path, ctx.dsp) != HEXREX_OK ||
        lfm3_state_alloc(&ctx.state, &ctx.model, (uint32_t)max_seq, 64u) != HEXREX_OK) {
        fprintf(stderr, "[ERROR] Failed to load LFM3 model: %s\n", model_path);
        return 1;
    }
    if (draft_path) {
        if (dflash2_model_load(&ctx.draft, draft_path, ctx.dsp) != HEXREX_OK ||
            dflash2_state_alloc_for_model(&ctx.dstate, &ctx.draft, (uint32_t)max_seq) != HEXREX_OK) {
            fprintf(stderr, "[ERROR] Failed to load DFlash2 drafter: %s\n", draft_path);
            return 1;
        }
        ctx.use_draft = true;
    }

    /* Allocate 128-byte aligned lock-free C11 SPSC ring buffer & start inference worker */
    if (posix_memalign((void **)&ctx.ring, 128u, sizeof(hexrex_ring_shm_t)) != 0) {
        fprintf(stderr, "[ERROR] OOM for lock-free ring\n");
        return 1;
    }
    hexrex_ring_init(ctx.ring);
    pthread_create(&ctx.worker_tid, NULL, inference_worker_main, &ctx);
    while (!atomic_load_explicit(&ctx.ring->dsp_ready, memory_order_acquire)) {
        struct timespec ts = {0, 100000};
        nanosleep(&ts, NULL);
    }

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
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        return 1;
    }
    if (listen(sfd, 16) != 0) {
        perror("listen");
        return 1;
    }

    fprintf(stderr,
            "[HEXREX SERVER] Listening on http://%s:%d | model=%s | dflash2=%s(tree=%d) | "
            "SPSC-ring=READY | PeakRSS=%.2f MiB\n",
            bind_host, port, ctx.model_id, ctx.use_draft ? "ON" : "OFF", ctx.tree_nodes,
            hexrex_get_peak_rss_bytes() / 1048576.0);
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
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        handle_client(&ctx, cfd);
        close(cfd);
    }

    close(sfd);
    atomic_store_explicit(&ctx.req_cancel, 1, memory_order_release);
    atomic_store_explicit(&ctx.ring->shutdown, 1u, memory_order_release);
    pthread_join(ctx.worker_tid, NULL);
    free(ctx.ring);
    if (ctx.use_draft) {
        dflash2_state_free(&ctx.dstate);
        dflash2_model_free(&ctx.draft);
    }
    lfm3_state_free(&ctx.state);
    lfm3_model_free(&ctx.model);
    hexrex_tok_free(ctx.tok);
    if (ctx.dsp) hexrex_sess_close(ctx.dsp);
    pthread_mutex_destroy(&ctx.stats_mu);
    pthread_mutex_destroy(&ctx.req_mu);
    return 0;
}
