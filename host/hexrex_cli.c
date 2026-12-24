/*
 * hexrex_cli.c — Standalone Bare-Metal CLI Runner for LiquidAI/LFM3-1.7B
 *
 * Supports:
 *   - Phase 1: Standard greedy/sampled generation + exact logit dump (--dump-logits)
 *     for automated numerical parity verification against Hugging Face PyTorch
 *   - Phase 2: DFlash2 speculative decoding (--draft <dflash2.hxr> --tree-nodes N)
 *   - Sustained thermal & performance soak (--soak N)
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "../include/hexrex_types.h"
#include "../include/hexrex_fastrpc.h"
#include "../include/hexrex_hxr.h"
#include "../include/hexrex_tokenizer.h"
#include "../include/hexrex_lfm3.h"

#ifdef HEXREX_WITH_DFLASH2
#include "../include/hexrex_dflash2.h"
#endif

static int parse_csv_tokens(const char *csv, int32_t *out, int max_n) {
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

int main(int argc, char **argv) {
    const char *cal_path = NULL;
    const char *model_path = NULL;
    const char *draft_path = NULL;
    const char *tok_path = NULL;
    const char *prompt = "Explain what a systolic array is in one short sentence.";
    const char *tokens_csv = NULL;
    const char *dump_logits_path = NULL;
    int max_tokens = 32;
    int max_seq = 2048;
    bool adaptive_tree = false, ja_draft = false;
    int tree_nodes = 33; /* 33 draft nodes + 1 anchor = 34 rows (Fold8 Ultra Hexagon v81 default) */
    int nthreads = 4;
    int soak_runs = 1;
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    uint64_t seed = 42ull;
    bool chat_wrap = false;
    bool use_cpu = false;
    bool require_dsp = false;
    bool print_ids = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc)
            model_path = argv[++i];
        else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc)
            draft_path = argv[++i];
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc)
            tok_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc)
            prompt = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc)
            tokens_csv = argv[++i];
        else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc)
            dump_logits_path = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc)
            max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc)
            max_seq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--adaptive-tree") == 0)
            adaptive_tree = true;
        else if (strcmp(argv[i], "--ja-draft") == 0)
            ja_draft = true;
        else if (strcmp(argv[i], "--tree-nodes") == 0 && i + 1 < argc)
            tree_nodes = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
            nthreads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--soak") == 0 && i + 1 < argc)
            soak_runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temperature") == 0 && i + 1 < argc)
            temperature = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc)
            top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc)
            top_p = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc)
            min_p = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc)
            repeat_penalty = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
            seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--chat") == 0)
            chat_wrap = true;
        else if (strcmp(argv[i], "--require-dsp") == 0)
            require_dsp = true;
        else if (strcmp(argv[i], "--cpu") == 0)
            use_cpu = true;
        else if (strcmp(argv[i], "--calibrate-w4a8") == 0 && i + 1 < argc)
            cal_path = argv[++i];
        else if (strcmp(argv[i], "--print-ids") == 0)
            print_ids = true;
    }

    if (!model_path) {
        fprintf(stderr,
                "Usage: %s --model <lfm3.hxr> [--tokenizer <tokenizer.json>] "
                "[--draft <dflash2.hxr>] [--tree-nodes 33] [--adaptive-tree] [--ja-draft] [--prompt \"...\"] "
                "[--tokens 124894,...] [--max-tokens 32] [--dump-logits out.bin] "
                "[--temperature 0.0] [--top-k 0] [--top-p 1.0] [--min-p 0.0] "
                "[--repeat-penalty 1.0] [--seed 42] [--chat] [--threads 4] "
                "[--soak 1] [--print-ids] [--cpu | --require-dsp] [--calibrate-w4a8 file]\n",
                argv[0]);
        return 1;
    }

    hexrex_set_num_threads(nthreads);

    hexrex_dsp_session_t *dsp = NULL;
    if (!use_cpu) {
        if (hexrex_sess_open(&dsp, false) != HEXREX_OK) dsp = NULL;
    }

    if (require_dsp) {
        hexrex_hw_info_t hw;
        if (!dsp || !hexrex_sess_is_cdsp(dsp) || hexrex_sess_query_hw(dsp, &hw) != HEXREX_OK || hw.dsp_arch != 0x81u ||
            !hw.hmx_available) {
            fprintf(stderr, "[ERROR] --require-dsp needs a v81 CDSP with HMX\n");
            if (dsp) hexrex_sess_close(dsp);
            return 1;
        }
    }

    hexrex_tokenizer_t *tok = NULL;
    if (tok_path) {
        if (hexrex_tok_load(&tok, tok_path) != 0) {
            fprintf(stderr, "[ERROR] Failed to load tokenizer: %s\n", tok_path);
            return 1;
        }
    }

    lfm3_model_t model;
    if (lfm3_model_load(&model, model_path, dsp) != HEXREX_OK) {
        fprintf(stderr, "[ERROR] Failed to load LFM3 model: %s\n", model_path);
        return 1;
    }

    const uint32_t max_batch = 64u;
    lfm3_state_t state;
    if (lfm3_state_alloc(&state, &model, (uint32_t)max_seq, max_batch) != HEXREX_OK) {
        fprintf(stderr, "[ERROR] Failed to allocate LFM3 KV/Conv state\n");
        return 1;
    }

#ifdef HEXREX_WITH_DFLASH2
    dflash2_model_t draft;
    dflash2_state_t dstate;
    bool use_draft = false;
    if (draft_path) {
        if (dflash2_model_load(&draft, draft_path, dsp) != HEXREX_OK ||
            dflash2_state_alloc_for_chat(&dstate, &draft, &model, (uint32_t)max_seq, ja_draft ? tok : NULL) !=
                HEXREX_OK) {
            fprintf(stderr, "[ERROR] Failed to load DFlash2 drafter: %s\n", draft_path);
            return 1;
        }
        if (adaptive_tree && tree_nodes > (int)DF2_FOLD8_MAX_NODES) tree_nodes = DF2_FOLD8_MAX_NODES;
        dstate.adaptive_tree = adaptive_tree;
        dstate.batch_context = hexrex_sess_has_ffn_hx4(dsp);
        use_draft = true;
    }
#else
    (void)draft_path;
    (void)tree_nodes;
    (void)adaptive_tree;
    (void)ja_draft;
#endif

    int32_t prompt_ids[2048];
    int n_prompt = 0;
    if (tokens_csv) {
        n_prompt = parse_csv_tokens(tokens_csv, prompt_ids, 2048);
    } else if (tok) {
        char formatted[4096];
        if (chat_wrap) {
            snprintf(formatted, sizeof(formatted), "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);
            n_prompt = hexrex_tok_encode(tok, formatted, true, prompt_ids, 2048);
        } else {
            n_prompt = hexrex_tok_encode(tok, prompt, true, prompt_ids, 2048);
        }
    } else {
        fprintf(stderr, "[ERROR] Provide either --tokenizer or --tokens\n");
        return 1;
    }

    float *logits = (float *)malloc(LFM3_VOCAB * sizeof(float));
    int32_t *gen_ids = (int32_t *)malloc((size_t)(max_tokens + 64) * sizeof(int32_t));
    int32_t *hist_ids = (int32_t *)malloc((size_t)(n_prompt + max_tokens + 64) * sizeof(int32_t));
    int32_t eos_id = tok ? hexrex_tok_eos_id(tok) : 124900;
    const bool sampled_mode = (temperature > 0.0f || repeat_penalty > 1.0f);

    int status = 1;
    int32_t *reference_ids = NULL;
    int reference_len = 0;
    if (cal_path) {
        if (!use_cpu || draft_path || require_dsp || n_prompt <= 0 ||
            model.layers[0].w1.desc->dtype != HXR_DTYPE_BF16) {
            fprintf(stderr, "Calibration needs --cpu, a BF16 LFM3 model and a prompt.\n");
            goto cleanup;
        }
        size_t bytes = LFM3_NUM_LAYERS * sizeof(lfm3_calibration_t);
        state.calibration = calloc(1, bytes);
        if (state.calibration &&
            lfm3_forward_seq(&model, &state, prompt_ids, (uint32_t)n_prompt, false, false, NULL) == HEXREX_OK) {
            FILE *f = fopen(cal_path, "wb");
            if (f) {
                bool ok = fwrite("W4C1", 1, 4, f) == 4 && fwrite(state.calibration, 1, bytes, f) == bytes;
                if (fclose(f) == 0 && ok) status = 0;
            }
        }
        free(state.calibration);
        state.calibration = NULL;
        if (status)
            fprintf(stderr, "Calibration failed.\n");
        else
            fprintf(stderr, "W4A8 calibration: %d input tokens, %u layers\n", n_prompt, LFM3_NUM_LAYERS);
        goto cleanup;
    }
    if (print_ids && soak_runs > 1 && !sampled_mode) {
        reference_ids = malloc((size_t)(max_tokens + 64) * sizeof(*reference_ids));
        if (!reference_ids) {
            fprintf(stderr, "[ERROR] Cannot allocate token buffer for greedy soak verification\n");
            goto cleanup;
        }
    }
    if (require_dsp && (!state.dsp_ring_active || !model.all_layers_ring_ready)) {
        fprintf(stderr, "[ERROR] LFM3 DSP ring unavailable\n");
        goto cleanup;
    }
#ifdef HEXREX_WITH_DFLASH2
    if (require_dsp && use_draft && (!dstate.dsp_ring_active || !draft.all_layers_ring_ready)) {
        fprintf(stderr, "[ERROR] DFlash2 DSP ring unavailable\n");
        goto cleanup;
    }
#endif

    for (int run = 0; run < soak_runs; ++run) {
        lfm3_state_reset(&state);
#ifdef HEXREX_WITH_DFLASH2
        if (use_draft) dflash2_state_reset(&dstate);
#endif
        hexrex_sampler_cfg_t sampler;
        hexrex_sampler_init(&sampler, temperature, (uint32_t)(top_k > 0 ? top_k : 0), top_p, min_p, repeat_penalty,
                            seed);
        uint32_t hist_len = (uint32_t)n_prompt;
        memcpy(hist_ids, prompt_ids, (size_t)n_prompt * sizeof(int32_t));

        double t_pre0 = hexrex_now_sec();
        int n_gen = 0;
        double dec_sec = 0.0;
        double mean_accept = 1.0;
        (void)mean_accept;

#ifdef HEXREX_WITH_DFLASH2
        if (use_draft) {
            /* Prefill prompt while capturing taps for DFlash2 drafter KV cache! */
            if (dflash2_prepare_request(&dstate, prompt_ids, (uint32_t)n_prompt, !sampled_mode))
                fprintf(stderr, "[DFlash2] Japanese draft active\n");
            int rc = dflash2_prefill_and_prime(&model, &state, &draft, &dstate, prompt_ids, (uint32_t)n_prompt, logits);
            if (rc != HEXREX_OK) {
                fprintf(stderr, "[ERROR] DFlash2 prefill failed: %d\n", rc);
                goto cleanup;
            }
            double pre_sec = hexrex_now_sec() - t_pre0;

            if (dump_logits_path && run == 0) {
                FILE *df = fopen(dump_logits_path, "wb");
                if (df) {
                    fwrite(logits, sizeof(float), LFM3_VOCAB, df);
                    fclose(df);
                }
            }

            int32_t next_tok = sampled_mode ? hexrex_sample_logits(logits, LFM3_VOCAB, &sampler, hist_ids, hist_len)
                                            : lfm3_argmax(logits, LFM3_VOCAB);
            gen_ids[n_gen++] = next_tok;
            hist_ids[hist_len++] = next_tok;

            double t_dec0 = hexrex_now_sec();
            uint32_t total_cycles = 0, total_accepted = 0, total_nodes = 0;
            while (n_gen < max_tokens && next_tok != eos_id) {
                int32_t out_chunk[32];
                uint32_t n_acc = 0;
                if (sampled_mode) {
                    rc = dflash2_step_sampled(&model, &state, &draft, &dstate, next_tok, (uint32_t)tree_nodes, &sampler,
                                              hist_ids, hist_len, out_chunk, &n_acc);
                } else {
                    rc = dflash2_step_greedy_with_history(
                        &model, &state, &draft, &dstate, hist_ids, hist_len, (uint32_t)tree_nodes,
                        adaptive_tree ? (uint32_t)(max_tokens - n_gen) : DF2_BLOCK, out_chunk, &n_acc);
                }
                if (rc != HEXREX_OK || n_acc == 0) {
                    fprintf(stderr, "[ERROR] DFlash2 decode failed at %d tokens (rc=%d)\n", n_gen, rc);
                    goto cleanup;
                }
                total_cycles++;
                total_nodes += dstate.last_tree_nodes;
                total_accepted += n_acc;
                for (uint32_t a = 0; a < n_acc && n_gen < max_tokens; ++a) {
                    next_tok = out_chunk[a];
                    gen_ids[n_gen++] = next_tok;
                    hist_ids[hist_len++] = next_tok;
                    if (next_tok == eos_id) break;
                }
            }
            if (dflash2_flush_context(&draft, &dstate) != HEXREX_OK) {
                fprintf(stderr, "Failed to flush DFlash2 context\n");
                goto cleanup;
            }
            dec_sec = hexrex_now_sec() - t_dec0;
            mean_accept = total_cycles ? ((double)total_accepted / (double)total_cycles) : 1.0;

            if (adaptive_tree && total_cycles)
                fprintf(stderr, "[DFlash2] adaptive tree max=%d mean=%.2f nodes cycles=%u\n", tree_nodes,
                        (double)total_nodes / total_cycles, total_cycles);
            fprintf(stderr,
                    "[HEXREX DFLASH2 run=%d] prompt=%d gen=%d | prefill=%.2f tok/s (%.1f ms) | "
                    "decode=%.2f tok/s (%.1f ms) | accept=%.2f tok/cycle (tree=%d, temp=%.2f) | "
                    "ring_ops=%llu | PeakRSS=%.2f MiB | Temp=%.1f C\n",
                    run, n_prompt, n_gen, n_prompt / (pre_sec > 1e-9 ? pre_sec : 1e-9), pre_sec * 1e3,
                    (n_gen - 1) / (dec_sec > 1e-9 ? dec_sec : 1e-9), dec_sec * 1e3, mean_accept, tree_nodes,
                    temperature, (unsigned long long)hexrex_sess_get_ring_ops(dsp),
                    hexrex_get_peak_rss_bytes() / 1048576.0, hexrex_get_soc_temp_c());
        } else
#endif
        {
            const bool greedy_topk_fast =
                (!sampled_mode && !dump_logits_path && state.dsp_ring_active && model.all_layers_ring_ready);
            int32_t next_tok = 0;
            int rc = HEXREX_OK;
            if (greedy_topk_fast) {
                hexrex_topk_row_t tk;
                rc = lfm3_forward_seq_topk(&model, &state, prompt_ids, (uint32_t)n_prompt, false, 1u, &tk);
                next_tok = tk.ids[0];
            } else {
                rc = lfm3_forward_seq(&model, &state, prompt_ids, (uint32_t)n_prompt, false, false, logits);
                if (rc == HEXREX_OK) {
                    next_tok = sampled_mode ? hexrex_sample_logits(logits, LFM3_VOCAB, &sampler, hist_ids, hist_len)
                                            : lfm3_argmax(logits, LFM3_VOCAB);
                }
            }
            if (rc != HEXREX_OK) {
                fprintf(stderr, "[ERROR] Prefill failed: %d\n", rc);
                goto cleanup;
            }
            double pre_sec = hexrex_now_sec() - t_pre0;

            if (dump_logits_path && run == 0) {
                FILE *df = fopen(dump_logits_path, "wb");
                if (df) {
                    fwrite(logits, sizeof(float), LFM3_VOCAB, df);
                    fclose(df);
                }
            }

            gen_ids[n_gen++] = next_tok;
            hist_ids[hist_len++] = next_tok;

            double t_dec0 = hexrex_now_sec();
            while (n_gen < max_tokens && next_tok != eos_id) {
                if (greedy_topk_fast) {
                    hexrex_topk_row_t tk;
                    rc = lfm3_forward_seq_topk(&model, &state, &next_tok, 1u, false, 1u, &tk);
                    if (rc != HEXREX_OK) {
                        fprintf(stderr, "[ERROR] LFM3 decode failed at %d tokens (rc=%d)\n", n_gen, rc);
                        goto cleanup;
                    }
                    next_tok = tk.ids[0];
                } else {
                    rc = lfm3_forward_seq(&model, &state, &next_tok, 1u, false, false, logits);
                    if (rc != HEXREX_OK) {
                        fprintf(stderr, "[ERROR] LFM3 decode failed at %d tokens (rc=%d)\n", n_gen, rc);
                        goto cleanup;
                    }
                    next_tok = sampled_mode ? hexrex_sample_logits(logits, LFM3_VOCAB, &sampler, hist_ids, hist_len)
                                            : lfm3_argmax(logits, LFM3_VOCAB);
                }
                gen_ids[n_gen++] = next_tok;
                hist_ids[hist_len++] = next_tok;
            }
            dec_sec = hexrex_now_sec() - t_dec0;

            fprintf(stderr,
                    "[HEXREX LFM3 run=%d] prompt=%d gen=%d | prefill=%.2f tok/s (%.1f ms) | "
                    "decode=%.2f tok/s (%.1f ms) | temp=%.2f | ring_ops=%llu | PeakRSS=%.2f MiB | Temp=%.1f C\n",
                    run, n_prompt, n_gen, n_prompt / (pre_sec > 1e-9 ? pre_sec : 1e-9), pre_sec * 1e3,
                    (n_gen - 1) / (dec_sec > 1e-9 ? dec_sec : 1e-9), dec_sec * 1e3, temperature,
                    (unsigned long long)hexrex_sess_get_ring_ops(dsp), hexrex_get_peak_rss_bytes() / 1048576.0,
                    hexrex_get_soc_temp_c());
        }

        /* Compare after timing. The first token belongs to prefill, but
         * its ID must also repeat when the same prompt is replayed. */
        if (reference_ids) {
            if (run == 0) {
                reference_len = n_gen;
                memcpy(reference_ids, gen_ids, (size_t)n_gen * sizeof(*gen_ids));
            } else {
                int i = 0;
                while (i < n_gen && i < reference_len && gen_ids[i] == reference_ids[i]) ++i;
                if (i != n_gen || i != reference_len) {
                    fprintf(stderr, "[ERROR] Greedy soak run %d differs at token %d (run 0=%d, current=%d)\n", run, i,
                            i < reference_len ? reference_ids[i] : -1, i < n_gen ? gen_ids[i] : -1);
                    goto cleanup;
                }
                fprintf(stderr, "[CHECK] Greedy soak runs 0 and %d: %d token IDs match\n", run, n_gen);
            }
        }
        if (run == 0) {
            if (print_ids) {
                printf("TOKENS:");
                for (int i = 0; i < n_gen; ++i) printf("%s%d", i ? "," : "", gen_ids[i]);
                printf("\n");
            }
            if (tok) {
                char *txt = hexrex_tok_decode(tok, gen_ids, n_gen);
                if (txt) {
                    printf("%s\n", txt);
                    free(txt);
                }
            }
        }
    }

    status = 0;
cleanup:
    free(reference_ids);
    free(logits);
    free(gen_ids);
    free(hist_ids);
#ifdef HEXREX_WITH_DFLASH2
    if (use_draft) {
        dflash2_state_free(&dstate);
        dflash2_model_free(&draft);
    }
#endif
    lfm3_state_free(&state);
    lfm3_model_free(&model);
    if (tok) hexrex_tok_free(tok);
    if (dsp) hexrex_sess_close(dsp);
    return status;
}
