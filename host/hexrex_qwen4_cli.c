/*
 * hexrex_qwen4_cli.c — Standalone Bare-Metal CLI Runner for Qwen4-35B-A3B (+ 20B Engram)
 *
 * Supports:
 *   - Bounded-RAM UFS streaming (--ufs-stream --ram-budget-mb N) enforcing <= 6 GiB RAM ceiling
 *   - Zero-RAM-pinning direct UFS 4-bit Engram 3-gram streaming (--engram <table.hxen>)
 *   - Automated numerical parity logit dump (--dump-logits) vs PyTorch reference
 *   - Prefill/Decode tok/s, UFS hit rate, Peak RSS (VmHWM), and SoC thermal telemetry
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#include "../include/hexrex_types.h"
#include "../include/hexrex_fastrpc.h"
#include "../include/hexrex_qwen4.h"

static int parse_csv(const char *csv, int32_t *out, int max_n) {
    int n = 0;
    const char *p = csv;
    while (*p && n < max_n) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = (int32_t)v;
        p = end;
        while (*p == ',' || *p == ' ') p++;
    }
    return n;
}

static int32_t argmax_f32(const float *x, uint32_t n) {
    int32_t best = 0;
    float bv = x[0];
    for (uint32_t i = 1u; i < n; ++i) {
        if (x[i] > bv) {
            bv = x[i];
            best = (int32_t)i;
        }
    }
    return best;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *engram_path = NULL;
    const char *tokens_csv = "1,2,3,4";
    const char *dump_logits = NULL;
    int max_tokens = 8;
    int max_seq = 1024;
    int ram_budget_mb = 2048; /* Strictly within Fold8 Ultra 6 GiB total RAM & 2.80 GiB DMA-BUF cap */
    int nthreads = 4;
    bool ufs_stream = true;
    bool use_cpu = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc)
            model_path = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc)
            engram_path = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc)
            tokens_csv = argv[++i];
        else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc)
            dump_logits = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc)
            max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc)
            max_seq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ram-budget-mb") == 0 && i + 1 < argc)
            ram_budget_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
            nthreads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-ufs-stream") == 0)
            ufs_stream = false;
        else if (strcmp(argv[i], "--cpu") == 0)
            use_cpu = true;
    }

    if (!model_path) {
        fprintf(stderr,
                "Usage: %s --model <qwen4.hxr> [--engram <engram.hxen>] "
                "[--tokens 1,2,3,4] [--max-tokens 8] [--ram-budget-mb 2048] "
                "[--dump-logits out.bin] [--no-ufs-stream] [--threads 4] [--cpu]\n",
                argv[0]);
        return 1;
    }

    hexrex_set_num_threads(nthreads);
    hexrex_dsp_session_t *dsp = NULL;
    if (!use_cpu) {
        if (hexrex_sess_open(&dsp, false) != HEXREX_OK) dsp = NULL;
    }

    qwen4_model_t model;
    int rc =
        qwen4_model_load(&model, model_path, engram_path, (size_t)ram_budget_mb * 1024ULL * 1024ULL, ufs_stream, dsp);
    if (rc != HEXREX_OK) {
        fprintf(stderr, "[ERROR] Failed to load Qwen4 model %s (rc=%d)\n", model_path, rc);
        return 1;
    }

    qwen4_state_t state;
    if (qwen4_state_alloc(&state, &model, (uint32_t)max_seq) != HEXREX_OK) {
        fprintf(stderr, "[ERROR] Failed to allocate Qwen4 state\n");
        qwen4_model_free(&model);
        return 1;
    }

    int32_t prompt[1024];
    int n_prompt = parse_csv(tokens_csv, prompt, 1024);
    float *logits = (float *)malloc((size_t)model.vocab_size * sizeof(float));
    int32_t *gen = (int32_t *)malloc((size_t)(max_tokens + 1) * sizeof(int32_t));
    if (!logits || !gen) {
        free(logits);
        free(gen);
        qwen4_state_free(&state);
        qwen4_model_free(&model);
        return 1;
    }

    double t0 = hexrex_now_sec();
    int32_t next_tok = 0;
    if (dump_logits) {
        rc = qwen4_forward_seq(&model, &state, prompt, (uint32_t)n_prompt, logits);
    } else {
        hexrex_topk_row_t tk;
        rc = qwen4_forward_seq_topk(&model, &state, prompt, (uint32_t)n_prompt, 1u, &tk);
        next_tok = tk.ids[0];
    }
    double pre_sec = hexrex_now_sec() - t0;
    if (rc != HEXREX_OK) {
        fprintf(stderr, "[ERROR] Prefill failed: %d\n", rc);
        free(logits);
        free(gen);
        qwen4_state_free(&state);
        qwen4_model_free(&model);
        return 1;
    }

    if (dump_logits) {
        FILE *df = fopen(dump_logits, "wb");
        if (df) {
            fwrite(logits, sizeof(float), model.vocab_size, df);
            fclose(df);
        }
        next_tok = argmax_f32(logits, model.vocab_size);
    }

    int n_gen = 0;
    gen[n_gen++] = next_tok;

    double t1 = hexrex_now_sec();
    for (int step = 1; step < max_tokens; ++step) {
        hexrex_topk_row_t tk;
        rc = qwen4_forward_seq_topk(&model, &state, &next_tok, 1u, 1u, &tk);
        if (rc != HEXREX_OK) break;
        next_tok = tk.ids[0];
        gen[n_gen++] = next_tok;
    }
    double dec_sec = hexrex_now_sec() - t1;

    printf("TOKENS:");
    for (int i = 0; i < n_gen; ++i) printf("%s%d", i ? "," : "", gen[i]);
    printf("\n");

    fprintf(stderr,
            "[HEXREX QWEN4-MoE] layers=%u experts=%u(top-%u) ufs_stream=%d | "
            "prefill=%.2f tok/s (%.1f ms) | decode=%.2f tok/s (%.1f ms) | "
            "expert_exec=%llu moe_grp=%llu gdn_hmx32=%llu ufs_hit=%.1f%% ufs_read=%.2f MiB | "
            "engram_lookups=%llu engram_read=%.2f MiB | ring_ops=%llu | PeakRSS=%.2f MiB\n",
            model.num_layers, model.num_experts, model.experts_per_tok, (int)model.ufs_streaming,
            n_prompt / (pre_sec > 1e-9 ? pre_sec : 1e-9), pre_sec * 1e3,
            (n_gen > 1 ? (n_gen - 1) : 1) / (dec_sec > 1e-9 ? dec_sec : 1e-9), dec_sec * 1e3,
            (unsigned long long)state.experts_executed, (unsigned long long)state.moe_grouped_fetches,
            (unsigned long long)state.gdn_hmx_chunks,
            model.has_expert_cache ? hexrex_ufs_cache_hit_rate(&model.expert_cache) * 100.0 : 100.0,
            model.has_expert_cache ? (model.expert_cache.bytes_read / 1048576.0) : 0.0,
            (unsigned long long)state.engram_lookups,
            model.has_engram_ufs ? (model.engram_ufs.bytes_read / 1048576.0) : 0.0,
            (unsigned long long)hexrex_sess_get_ring_ops(dsp), hexrex_get_peak_rss_bytes() / 1048576.0);

    free(logits);
    free(gen);
    qwen4_state_free(&state);
    qwen4_model_free(&model);
    if (dsp) hexrex_sess_close(dsp);
    return 0;
}
