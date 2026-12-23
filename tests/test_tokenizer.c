/*
 * test_tokenizer.c — Verify pure C11 ByteLevel BPE tokenizer against LFM3-1.7B tokenizer.json
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../include/hexrex_tokenizer.h"

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "/home/antigravity/models/LFM3-1.7B/tokenizer.json";
    hexrex_tokenizer_t *tok = NULL;
    if (hexrex_tok_load(&tok, path) != 0) {
        fprintf(stderr, "[FAIL] Failed to load %s\n", path);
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
            return 2;
        }
        free(dec);
    }

    printf("[TEST_TOK] BOS=%d EOS=%d PAD=%d — ALL ROUND-TRIP TESTS PASSED!\n", hexrex_tok_bos_id(tok),
           hexrex_tok_eos_id(tok), hexrex_tok_pad_id(tok));
    hexrex_tok_free(tok);
    return 0;
}
