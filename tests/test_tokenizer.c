/*
 * test_tokenizer.c — Verify pure C11 ByteLevel BPE tokenizer against LFM3-1.7B tokenizer.json
 *                    (or a self-contained synthetic ByteLevel BPE fixture when model files are absent).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include "../include/hexrex_tokenizer.h"

static void write_json_escaped(FILE *fp, const char *s) {
    fputc('"', fp);
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p == '"') {
            fputs("\\\"", fp);
        } else if (*p == '\\') {
            fputs("\\\\", fp);
        } else if (*p < 0x20u) {
            fprintf(fp, "\\u%04x", (unsigned)*p);
        } else {
            fputc((int)*p, fp);
        }
    }
    fputc('"', fp);
}

/* Generate a complete 256-byte GPT-2 ByteLevel + BPE merge + ChatML fixture for model-free CI */
static int write_synthetic_tokenizer(const char *tmp_path) {
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) return -1;

    uint8_t is_direct[256] = {0};
    for (int b = 33; b <= 126; ++b) is_direct[b] = 1;
    for (int b = 161; b <= 172; ++b) is_direct[b] = 1;
    for (int b = 174; b <= 255; ++b) is_direct[b] = 1;

    char b2u[256][4];
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        int cp = is_direct[b] ? b : (256 + extra++);
        if (cp < 0x80) {
            b2u[b][0] = (char)cp;
            b2u[b][1] = '\0';
        } else {
            b2u[b][0] = (char)(0xC0 | (cp >> 6));
            b2u[b][1] = (char)(0x80 | (cp & 0x3F));
            b2u[b][2] = '\0';
        }
    }

    fputs("{\n  \"added_tokens\": [\n", fp);
    fputs("    {\"id\": 264, \"content\": \"<|pad|>\", \"special\": true},\n", fp);
    fputs("    {\"id\": 265, \"content\": \"<|startoftext|>\", \"special\": true},\n", fp);
    fputs("    {\"id\": 266, \"content\": \"<|im_start|>\", \"special\": true},\n", fp);
    fputs("    {\"id\": 267, \"content\": \"<|im_end|>\", \"special\": true}\n", fp);
    fputs("  ],\n  \"model\": {\n    \"type\": \"BPE\",\n    \"vocab\": {\n", fp);

    for (int b = 0; b < 256; ++b) {
        fputs("      ", fp);
        write_json_escaped(fp, b2u[b]);
        fprintf(fp, ": %d,\n", b);
    }
    /* Merged BPE tokens exercised by the sample strings */
    fputs("      \"He\": 256,\n", fp);
    fputs("      \"ll\": 257,\n", fp);
    fputs("      \"Hell\": 258,\n", fp);
    fputs("      \"Hello\": 259,\n", fp);
    fputs("      \"in\": 260,\n", fp);
    fputs("      \"int\": 261,\n", fp);
    fputs("      \"ma\": 262,\n", fp);
    fputs("      \"main\": 263,\n", fp);
    fputs("      \"<|pad|>\": 264,\n", fp);
    fputs("      \"<|startoftext|>\": 265,\n", fp);
    fputs("      \"<|im_start|>\": 266,\n", fp);
    fputs("      \"<|im_end|>\": 267\n", fp);
    fputs("    },\n    \"merges\": [\n", fp);
    fputs("      \"H e\",\n", fp);
    fputs("      \"l l\",\n", fp);
    fputs("      \"He ll\",\n", fp);
    fputs("      \"Hell o\",\n", fp);
    fputs("      \"i n\",\n", fp);
    fputs("      \"in t\",\n", fp);
    fputs("      \"m a\",\n", fp);
    fputs("      \"ma in\"\n", fp);
    fputs("    ]\n  }\n}\n", fp);

    return fclose(fp);
}

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "/home/antigravity/models/LFM3-1.7B/tokenizer.json";
    char tmp_path[128] = {0};
    int used_synthetic = 0;

    int want_synthetic = (argc > 1 && strcmp(argv[1], "--synthetic") == 0);
    if (want_synthetic || (argc <= 1 && access(path, R_OK) != 0)) {
        snprintf(tmp_path, sizeof(tmp_path), "/tmp/hexrex_ci_tok_%ld.json", (long)getpid());
        if (write_synthetic_tokenizer(tmp_path) != 0) {
            fprintf(stderr, "[FAIL] Failed to create synthetic tokenizer fixture\n");
            return 1;
        }
        path = tmp_path;
        used_synthetic = 1;
    }

    hexrex_tokenizer_t *tok = NULL;
    if (hexrex_tok_load(&tok, path) != 0) {
        fprintf(stderr, "[FAIL] Failed to load %s\n", path);
        if (used_synthetic) unlink(tmp_path);
        return 1;
    }

    const char *samples[] = {
        "Hello, world!",
        "<|im_start|>user\nWhat is the capital of Japan?<|im_end|>\n<|im_start|>assistant\n",
        "int main(void) { return 42; }",
        "Galaxy Z Fold8 Ultra Hexagon v81 NPU 推論エンジン",
    };

    for (size_t s = 0; s < sizeof(samples) / sizeof(samples[0]); ++s) {
        int32_t ids[512];
        int n = hexrex_tok_encode(tok, samples[s], false, ids, 512);
        char *dec = hexrex_tok_decode(tok, ids, n);
        int match = (dec && strcmp(dec, samples[s]) == 0);
        printf("[TOK %zu] n=%2d roundtrip=%s | text=%s\n", s, n, match ? "EXACT" : "DIFF", samples[s]);
        if (!match) {
            fprintf(stderr, "  expected: %s\n  got:      %s\n", samples[s], dec ? dec : "(null)");
            free(dec);
            hexrex_tok_free(tok);
            if (used_synthetic) unlink(tmp_path);
            return 2;
        }
        free(dec);
    }

    printf("[TEST_TOK] mode=%s BOS=%d EOS=%d PAD=%d — ALL ROUND-TRIP TESTS PASSED!\n",
           used_synthetic ? "synthetic-ci" : "lfm3-1.7b", hexrex_tok_bos_id(tok), hexrex_tok_eos_id(tok),
           hexrex_tok_pad_id(tok));
    hexrex_tok_free(tok);
    if (used_synthetic) unlink(tmp_path);
    return 0;
}
