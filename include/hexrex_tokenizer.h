/*
 * hexrex_tokenizer.h — Pure C11 ByteLevel BPE Tokenizer reading Hugging Face
 * tokenizer.json directly (zero external libraries, runs natively on Fold8 Ultra).
 */
#ifndef HEXREX_TOKENIZER_H
#define HEXREX_TOKENIZER_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hexrex_tokenizer hexrex_tokenizer_t;

int hexrex_tok_load(hexrex_tokenizer_t **out_tok, const char *tokenizer_json_path);
void hexrex_tok_free(hexrex_tokenizer_t *tok);

/* Encode UTF-8 string into token IDs (recognizes special tokens like <|im_start|>).
 * Returns number of tokens written, or < 0 on error. */
int hexrex_tok_encode(const hexrex_tokenizer_t *tok, const char *text, bool add_bos, int32_t *out_ids, int max_ids);

/* Decode single token ID to UTF-8 bytes into buf (null-terminated). Returns byte length. */
int hexrex_tok_decode_id(const hexrex_tokenizer_t *tok, int32_t id, char *buf, size_t cap);

/* Decode array of token IDs into newly allocated null-terminated string (caller frees). */
char *hexrex_tok_decode(const hexrex_tokenizer_t *tok, const int32_t *ids, int count);

/* Special token IDs */
int32_t hexrex_tok_bos_id(const hexrex_tokenizer_t *tok);
int32_t hexrex_tok_eos_id(const hexrex_tokenizer_t *tok);
int32_t hexrex_tok_pad_id(const hexrex_tokenizer_t *tok);
int32_t hexrex_tok_find_id(const hexrex_tokenizer_t *tok, const char *token_str);

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_TOKENIZER_H */
