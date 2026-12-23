/*
 * hexrex_tokenizer.c — Pure C11 ByteLevel BPE Tokenizer for LiquidAI/LFM3-1.7B
 *
 * Parses Hugging Face `tokenizer.json` (model.vocab, model.merges, added_tokens)
 * using zero external dependencies, implements GPT-2 ByteLevel UTF-8 <-> byte
 * mapping, special token splitting, and O(N * log_merges) greedy rank-ordered BPE.
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <ctype.h>

#include "../include/hexrex_tokenizer.h"

#define TOK_HASH_SIZE      524288u /* Power of 2 > 2 * 130000 */
#define MERGE_HASH_SIZE    1048576u /* Power of 2 > 2 * 300000 */
#define MAX_SPECIAL_TOKENS 256

typedef struct {
    char *key;
    int32_t id;
} tok_kv_t;

typedef struct {
    uint64_t pair_key; /* ((uint64_t)id_a << 32) | (uint32_t)id_b */
    int32_t rank;
    int32_t merged_id;
} merge_kv_t;

typedef struct {
    char *str;
    size_t len;
    int32_t id;
} special_tok_t;

struct hexrex_tokenizer {
    char **id_to_tok;      /* [vocab_cap] ByteLevel strings (for encode/merges) */
    uint8_t **id_to_bytes;    /* [vocab_cap] Decoded raw UTF-8 bytes */
    uint16_t *id_to_blen;     /* [vocab_cap] Byte length */
    uint32_t vocab_cap;

    tok_kv_t *tok_map;        /* Open-addressed hash table: ByteLevel str -> id */
    uint32_t tok_map_count;
    merge_kv_t *merge_map;      /* Open-addressed hash table: (id_a, id_b) -> (rank, merged_id) */
    uint32_t merge_map_count;

    special_tok_t specials[MAX_SPECIAL_TOKENS];
    int num_specials;

    int32_t bos_id;
    int32_t eos_id;
    int32_t pad_id;

    /* GPT-2 ByteLevel tables */
    char byte_to_utf8[256][4];
    uint8_t byte_to_ulen[256];
    int16_t cp_to_byte[512]; /* Unicode codepoint (0..511) -> original byte [0..255] or -1 */
};

static uint64_t fnv1a_str(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ull;
    }
    return h;
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

static void init_byte_level_tables(struct hexrex_tokenizer *t) {
    for (int i = 0; i < 512; ++i) t->cp_to_byte[i] = -1;
    uint8_t is_direct[256] = {0};
    for (int b = 33; b <= 126; ++b) is_direct[b] = 1;
    for (int b = 161; b <= 172; ++b) is_direct[b] = 1;
    for (int b = 174; b <= 255; ++b) is_direct[b] = 1;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        int cp = is_direct[b] ? b : (256 + extra++);
        t->cp_to_byte[cp] = (int16_t)b;
        if (cp < 0x80) {
            t->byte_to_utf8[b][0] = (char)cp;
            t->byte_to_utf8[b][1] = '\0';
            t->byte_to_ulen[b] = 1;
        } else {
            t->byte_to_utf8[b][0] = (char)(0xC0 | (cp >> 6));
            t->byte_to_utf8[b][1] = (char)(0x80 | (cp & 0x3F));
            t->byte_to_utf8[b][2] = '\0';
            t->byte_to_ulen[b] = 2;
        }
    }
}

/* Decode GPT-2 ByteLevel UTF-8 string into raw bytes */
static size_t decode_byte_level(const struct hexrex_tokenizer *t, const char *s, uint8_t *out, size_t cap) {
    size_t n = 0;
    const uint8_t *p = (const uint8_t *)s;
    while (*p && n < cap) {
        uint32_t cp = 0;
        if (*p < 0x80) {
            cp = *p++;
        } else if ((*p & 0xE0) == 0xC0 && p[1]) {
            cp = ((uint32_t)(p[0] & 0x1F) << 6) | (uint32_t)(p[1] & 0x3F);
            p += 2;
        } else if ((*p & 0xF0) == 0xE0 && p[1] && p[2]) {
            cp = ((uint32_t)(p[0] & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (uint32_t)(p[2] & 0x3F);
            p += 3;
        } else {
            out[n++] = *p++;
            continue;
        }
        if (cp < 512 && t->cp_to_byte[cp] >= 0) {
            out[n++] = (uint8_t)t->cp_to_byte[cp];
        } else if (cp < 0x80) {
            out[n++] = (uint8_t)cp;
        } else if (cp < 0x800 && n + 2 <= cap) {
            out[n++] = (uint8_t)(0xC0 | (cp >> 6));
            out[n++] = (uint8_t)(0x80 | (cp & 0x3F));
        } else if (n + 3 <= cap) {
            out[n++] = (uint8_t)(0xE0 | (cp >> 12));
            out[n++] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
            out[n++] = (uint8_t)(0x80 | (cp & 0x3F));
        }
    }
    return n;
}

static void tok_map_insert(struct hexrex_tokenizer *t, char *key, int32_t id) {
    if (!key) return;
    uint64_t h = fnv1a_str(key, strlen(key));
    uint32_t mask = TOK_HASH_SIZE - 1u;
    uint32_t idx = (uint32_t)h & mask;
    for (uint32_t probe = 0; probe < TOK_HASH_SIZE; ++probe) {
        if (t->tok_map[idx].key == NULL) {
            if (t->tok_map_count >= (TOK_HASH_SIZE / 2u)) return;
            t->tok_map[idx].key = key;
            t->tok_map[idx].id = id;
            t->tok_map_count++;
            return;
        }
        if (strcmp(t->tok_map[idx].key, key) == 0) {
            t->tok_map[idx].key = key;
            t->tok_map[idx].id = id;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

static void tok_map_rebuild(struct hexrex_tokenizer *t) {
    memset(t->tok_map, 0, TOK_HASH_SIZE * sizeof(tok_kv_t));
    t->tok_map_count = 0u;
    for (uint32_t i = 0; i < t->vocab_cap; ++i) {
        if (t->id_to_tok[i]) {
            tok_map_insert(t, t->id_to_tok[i], (int32_t)i);
        }
    }
}

static int32_t tok_map_find(const struct hexrex_tokenizer *t, const char *key, size_t len) {
    uint64_t h = fnv1a_str(key, len);
    uint32_t mask = TOK_HASH_SIZE - 1u;
    uint32_t idx = (uint32_t)h & mask;
    for (uint32_t probe = 0; probe < TOK_HASH_SIZE; ++probe) {
        if (t->tok_map[idx].key == NULL) return -1;
        if (strlen(t->tok_map[idx].key) == len && memcmp(t->tok_map[idx].key, key, len) == 0) {
            return t->tok_map[idx].id;
        }
        idx = (idx + 1u) & mask;
    }
    return -1;
}

static void merge_map_insert(struct hexrex_tokenizer *t, int32_t a, int32_t b, int32_t rank, int32_t merged_id) {
    uint64_t pk = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t mask = MERGE_HASH_SIZE - 1u;
    uint32_t idx = (uint32_t)mix64(pk) & mask;
    for (uint32_t probe = 0; probe < MERGE_HASH_SIZE; ++probe) {
        if (t->merge_map[idx].rank < 0) {
            if (t->merge_map_count >= (MERGE_HASH_SIZE / 2u)) return;
            t->merge_map[idx].pair_key = pk;
            t->merge_map[idx].rank = rank;
            t->merge_map[idx].merged_id = merged_id;
            t->merge_map_count++;
            return;
        }
        if (t->merge_map[idx].pair_key == pk) return;
        idx = (idx + 1u) & mask;
    }
}

static int32_t merge_map_find(const struct hexrex_tokenizer *t, int32_t a, int32_t b, int32_t *out_merged) {
    uint64_t pk = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t mask = MERGE_HASH_SIZE - 1u;
    uint32_t idx = (uint32_t)mix64(pk) & mask;
    while (t->merge_map[idx].rank >= 0) {
        if (t->merge_map[idx].pair_key == pk) {
            *out_merged = t->merge_map[idx].merged_id;
            return t->merge_map[idx].rank;
        }
        idx = (idx + 1u) & mask;
    }
    return -1;
}

/* JSON string parser handling \uXXXX escapes and UTF-8 encoding */
static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static size_t append_utf8(char *out, size_t n, size_t cap, uint32_t cp) {
    if (cp < 0x80) {
        if (n + 1 < cap) out[n++] = (char)cp;
    } else if (cp < 0x800) {
        if (n + 2 < cap) {
            out[n++] = (char)(0xC0 | (cp >> 6));
            out[n++] = (char)(0x80 | (cp & 0x3F));
        }
    } else if (cp < 0x10000) {
        if (n + 3 < cap) {
            out[n++] = (char)(0xE0 | (cp >> 12));
            out[n++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            out[n++] = (char)(0x80 | (cp & 0x3F));
        }
    } else {
        if (n + 4 < cap) {
            out[n++] = (char)(0xF0 | (cp >> 18));
            out[n++] = (char)(0x80 | ((cp >> 12) & 0x3F));
            out[n++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            out[n++] = (char)(0x80 | (cp & 0x3F));
        }
    }
    return n;
}

static const char *parse_jstr(const char *p, const char *end, char *out, size_t cap, size_t *out_len) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) {
            p++;
            char c = *p++;
            if (c == 'n') {
                if (out && n + 1 < cap) out[n++] = '\n';
            } else if (c == 'r') {
                if (out && n + 1 < cap) out[n++] = '\r';
            } else if (c == 't') {
                if (out && n + 1 < cap) out[n++] = '\t';
            } else if (c == 'b') {
                if (out && n + 1 < cap) out[n++] = '\b';
            } else if (c == 'f') {
                if (out && n + 1 < cap) out[n++] = '\f';
            } else if (c == 'u' && p + 4 <= end) {
                uint32_t cp = 0;
                for (int i = 0; i < 4; ++i) cp = (cp << 4) | (uint32_t)(hex_val(p[i]) & 0xF);
                p += 4;
                /* Handle UTF-16 surrogate pair */
                if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                    uint32_t lo = 0;
                    for (int i = 0; i < 4; ++i) lo = (lo << 4) | (uint32_t)(hex_val(p[2 + i]) & 0xF);
                    if (lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        p += 6;
                    }
                }
                if (out) n = append_utf8(out, n, cap, cp);
            } else {
                if (out && n + 1 < cap) out[n++] = c;
            }
        } else {
            if (out && n + 1 < cap) out[n++] = *p;
            p++;
        }
    }
    if (out && cap > 0) out[n] = '\0';
    if (out_len) *out_len = n;
    if (p >= end || *p != '"') return NULL;
    return p + 1;
}

static const char *skip_jval(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (!p || p >= end) return NULL;
    if (*p == '"') return parse_jstr(p, end, NULL, 0, NULL);
    if (*p == '{' || *p == '[') {
        char oc = *p, cc = (*p == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = parse_jstr(p, end, NULL, 0, NULL);
                if (!p) return NULL;
                continue;
            }
            if (*p == oc)
                depth++;
            else if (*p == cc)
                depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    const char *start = p;
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ':' && !isspace((unsigned char)*p)) p++;
    return (p > start) ? p : NULL;
}

static void register_token(struct hexrex_tokenizer *t, int32_t id, const char *str, bool is_special) {
    if (id < 0 || (uint32_t)id >= t->vocab_cap || !str) return;
    size_t slen = strlen(str);

    /*
     * Duplicate-ID safe registration (zero heap-use-after-free):
     *   1. If ID is already registered with the exact same string, keep the existing
     *      allocation so tok_map and specials pointers stay valid; only upgrade to
     *      special if requested (never clobber an added_tokens special entry!).
     *   2. If ID is re-registered with a DIFFERENT string, replace id_to_tok[id],
     *      update specials, rebuild tok_map so no stale key pointers remain, THEN free old.
     */
    if (t->id_to_tok[id]) {
        if (strcmp(t->id_to_tok[id], str) == 0) {
            if (is_special) {
                bool found = false;
                for (int s = 0; s < t->num_specials; ++s) {
                    if (t->specials[s].id == id) {
                        found = true;
                        break;
                    }
                }
                if (!found && t->num_specials < MAX_SPECIAL_TOKENS) {
                    uint8_t *nb = (uint8_t *)malloc(slen + 1);
                    if (nb) {
                        memcpy(nb, str, slen + 1);
                        free(t->id_to_bytes[id]);
                        t->id_to_bytes[id] = nb;
                        t->id_to_blen[id] = (uint16_t)slen;
                    }
                    t->specials[t->num_specials].str = t->id_to_tok[id];
                    t->specials[t->num_specials].len = slen;
                    t->specials[t->num_specials].id = id;
                    t->num_specials++;
                }
            }
            return;
        }
        char *new_tok = strdup(str);
        if (!new_tok) return;
        char *old_tok = t->id_to_tok[id];
        uint8_t *old_bytes = t->id_to_bytes[id];
        t->id_to_tok[id] = new_tok;
        for (int s = 0; s < t->num_specials; ++s) {
            if (t->specials[s].id == id) {
                t->specials[s].str = new_tok;
                t->specials[s].len = slen;
            }
        }
        tok_map_rebuild(t);
        free(old_tok);
        free(old_bytes);
        t->id_to_bytes[id] = NULL;
    } else {
        t->id_to_tok[id] = strdup(str);
        if (!t->id_to_tok[id]) return;
        tok_map_insert(t, t->id_to_tok[id], id);
    }

    if (is_special) {
        t->id_to_bytes[id] = (uint8_t *)malloc(slen + 1);
        if (t->id_to_bytes[id]) {
            memcpy(t->id_to_bytes[id], str, slen + 1);
            t->id_to_blen[id] = (uint16_t)slen;
        }
        bool found = false;
        for (int s = 0; s < t->num_specials; ++s) {
            if (t->specials[s].id == id) {
                found = true;
                break;
            }
        }
        if (!found && t->num_specials < MAX_SPECIAL_TOKENS) {
            t->specials[t->num_specials].str = t->id_to_tok[id];
            t->specials[t->num_specials].len = slen;
            t->specials[t->num_specials].id = id;
            t->num_specials++;
        }
    } else {
        uint8_t tmp[512];
        size_t blen = decode_byte_level(t, str, tmp, sizeof(tmp));
        t->id_to_bytes[id] = (uint8_t *)malloc(blen + 1);
        if (t->id_to_bytes[id]) {
            memcpy(t->id_to_bytes[id], tmp, blen);
            t->id_to_bytes[id][blen] = 0;
            t->id_to_blen[id] = (uint16_t)blen;
        }
    }
}

static int cmp_special_len_desc(const void *a, const void *b) {
    const special_tok_t *sa = (const special_tok_t *)a;
    const special_tok_t *sb = (const special_tok_t *)b;
    if (sb->len > sa->len) return 1;
    if (sb->len < sa->len) return -1;
    return 0;
}

int hexrex_tok_load(hexrex_tokenizer_t **out_tok, const char *path) {
    if (!out_tok || !path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz <= 0) {
        fclose(f);
        return -1;
    }
    char *buf = (char *)malloc((size_t)fsz + 1);
    if (!buf) {
        fclose(f);
        return -1;
    }
    if (fread(buf, 1, (size_t)fsz, f) != (size_t)fsz) {
        free(buf);
        fclose(f);
        return -1;
    }
    buf[fsz] = '\0';
    fclose(f);

    struct hexrex_tokenizer *t = (struct hexrex_tokenizer *)calloc(1, sizeof(*t));
    if (!t) {
        free(buf);
        return -1;
    }
    t->vocab_cap = 131072u;
    t->id_to_tok = (char **)calloc(t->vocab_cap, sizeof(char *));
    t->id_to_bytes = (uint8_t **)calloc(t->vocab_cap, sizeof(uint8_t *));
    t->id_to_blen = (uint16_t *)calloc(t->vocab_cap, sizeof(uint16_t));
    t->tok_map = (tok_kv_t *)calloc(TOK_HASH_SIZE, sizeof(tok_kv_t));
    t->merge_map = (merge_kv_t *)malloc(MERGE_HASH_SIZE * sizeof(merge_kv_t));
    if (!t->id_to_tok || !t->id_to_bytes || !t->id_to_blen || !t->tok_map || !t->merge_map) {
        free(buf);
        hexrex_tok_free(t);
        return -1;
    }
    for (uint32_t i = 0; i < MERGE_HASH_SIZE; ++i) t->merge_map[i].rank = -1;
    init_byte_level_tables(t);

    /* Walk top-level JSON object for "added_tokens" and "model" ("vocab" & "merges") */
    const char *p = buf, *end = buf + fsz;
    p = skip_ws(p, end);
    if (p < end && *p == '{') p++;

    /* Defer merges pointer until vocab is fully populated */
    const char *merges_ptr = NULL;

    char key[256], sbuf[1024];
    while (p && p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') {
            p++;
            continue;
        }
        p = parse_jstr(p, end, key, sizeof(key), NULL);
        if (!p) break;
        p = skip_ws(p, end);
        if (p < end && *p == ':') p++;
        p = skip_ws(p, end);

        if (strcmp(key, "added_tokens") == 0 && p < end && *p == '[') {
            p++;
            while (p && p < end) {
                p = skip_ws(p, end);
                if (p >= end || *p == ']') {
                    if (p < end) p++;
                    break;
                }
                if (*p == ',') {
                    p++;
                    continue;
                }
                if (*p == '{') {
                    p++;
                    int32_t id = -1;
                    char content[256] = {0};
                    while (p && p < end) {
                        p = skip_ws(p, end);
                        if (p >= end || *p == '}') {
                            if (p < end) p++;
                            break;
                        }
                        if (*p == ',') {
                            p++;
                            continue;
                        }
                        char fk[64];
                        p = parse_jstr(p, end, fk, sizeof(fk), NULL);
                        if (!p) break;
                        p = skip_ws(p, end);
                        if (p < end && *p == ':') p++;
                        p = skip_ws(p, end);
                        if (strcmp(fk, "id") == 0) {
                            char *np = NULL;
                            id = (int32_t)strtol(p, &np, 10);
                            p = (np > p) ? np : skip_jval(p, end);
                        } else if (strcmp(fk, "content") == 0) {
                            p = parse_jstr(p, end, content, sizeof(content), NULL);
                        } else {
                            p = skip_jval(p, end);
                        }
                        if (!p) break;
                    }
                    if (id >= 0 && content[0]) register_token(t, id, content, true);
                } else {
                    p = skip_jval(p, end);
                }
            }
        } else if (strcmp(key, "model") == 0 && p < end && *p == '{') {
            p++;
            while (p && p < end) {
                p = skip_ws(p, end);
                if (p >= end || *p == '}') {
                    if (p < end) p++;
                    break;
                }
                if (*p == ',') {
                    p++;
                    continue;
                }
                char mk[64];
                p = parse_jstr(p, end, mk, sizeof(mk), NULL);
                if (!p) break;
                p = skip_ws(p, end);
                if (p < end && *p == ':') p++;
                p = skip_ws(p, end);
                if (strcmp(mk, "vocab") == 0 && p < end && *p == '{') {
                    p++;
                    while (p && p < end) {
                        p = skip_ws(p, end);
                        if (p >= end || *p == '}') {
                            if (p < end) p++;
                            break;
                        }
                        if (*p == ',') {
                            p++;
                            continue;
                        }
                        p = parse_jstr(p, end, sbuf, sizeof(sbuf), NULL);
                        if (!p) break;
                        p = skip_ws(p, end);
                        if (p < end && *p == ':') p++;
                        p = skip_ws(p, end);
                        char *np = NULL;
                        int32_t id = (int32_t)strtol(p, &np, 10);
                        if (np > p) {
                            p = np;
                            register_token(t, id, sbuf, false);
                        } else {
                            p = skip_jval(p, end);
                        }
                    }
                } else if (strcmp(mk, "merges") == 0 && p < end && *p == '[') {
                    merges_ptr = p;
                    p = skip_jval(p, end);
                } else {
                    p = skip_jval(p, end);
                }
            }
        } else {
            p = skip_jval(p, end);
        }
    }

    /* Parse merges (supports both ["a", "b"] array pairs and "a b" string format) */
    if (merges_ptr && *merges_ptr == '[') {
        const char *mp = merges_ptr + 1;
        int32_t rank = 0;
        char sa[512], sb[512], sab[1024];
        while (mp && mp < end) {
            mp = skip_ws(mp, end);
            if (mp >= end || *mp == ']') break;
            if (*mp == ',') {
                mp++;
                continue;
            }
            size_t la = 0, lb = 0;
            if (*mp == '[') {
                mp++;
                mp = parse_jstr(mp, end, sa, sizeof(sa), &la);
                if (!mp) break;
                mp = skip_ws(mp, end);
                if (mp < end && *mp == ',') mp++;
                mp = parse_jstr(mp, end, sb, sizeof(sb), &lb);
                if (!mp) break;
                mp = skip_ws(mp, end);
                if (mp < end && *mp == ']') mp++;
            } else if (*mp == '"') {
                size_t ltot = 0;
                mp = parse_jstr(mp, end, sab, sizeof(sab), &ltot);
                if (!mp) break;
                char *sp = strchr(sab, ' ');
                if (!sp) {
                    rank++;
                    continue;
                }
                la = (size_t)(sp - sab);
                lb = ltot - la - 1;
                memcpy(sa, sab, la);
                sa[la] = '\0';
                memcpy(sb, sp + 1, lb + 1);
            } else {
                mp = skip_jval(mp, end);
                continue;
            }
            int32_t ida = tok_map_find(t, sa, la);
            int32_t idb = tok_map_find(t, sb, lb);
            if (ida >= 0 && idb >= 0 && la + lb < sizeof(sab)) {
                memcpy(sab, sa, la);
                memcpy(sab + la, sb, lb);
                sab[la + lb] = '\0';
                int32_t idm = tok_map_find(t, sab, la + lb);
                if (idm >= 0) merge_map_insert(t, ida, idb, rank, idm);
            }
            rank++;
        }
    }

    free(buf);
    qsort(t->specials, (size_t)t->num_specials, sizeof(special_tok_t), cmp_special_len_desc);

    t->bos_id = hexrex_tok_find_id(t, "<|startoftext|>");
    if (t->bos_id < 0) t->bos_id = 124894;
    t->eos_id = hexrex_tok_find_id(t, "<|im_end|>");
    if (t->eos_id < 0) t->eos_id = 124900;
    t->pad_id = hexrex_tok_find_id(t, "<|pad|>");
    if (t->pad_id < 0) t->pad_id = 124893;

    *out_tok = t;
    return 0;
}

void hexrex_tok_free(hexrex_tokenizer_t *t) {
    if (!t) return;
    if (t->id_to_tok) {
        for (uint32_t i = 0; i < t->vocab_cap; ++i) free(t->id_to_tok[i]);
    }
    if (t->id_to_bytes) {
        for (uint32_t i = 0; i < t->vocab_cap; ++i) free(t->id_to_bytes[i]);
    }
    free(t->id_to_tok);
    free(t->id_to_bytes);
    free(t->id_to_blen);
    free(t->tok_map);
    free(t->merge_map);
    free(t);
}

int32_t hexrex_tok_bos_id(const hexrex_tokenizer_t *t) {
    return t ? t->bos_id : 124894;
}
int32_t hexrex_tok_eos_id(const hexrex_tokenizer_t *t) {
    return t ? t->eos_id : 124900;
}
int32_t hexrex_tok_pad_id(const hexrex_tokenizer_t *t) {
    return t ? t->pad_id : 124893;
}
int32_t hexrex_tok_find_id(const hexrex_tokenizer_t *t, const char *s) {
    return (t && s) ? tok_map_find(t, s, strlen(s)) : -1;
}

/* Encode one pre-tokenized piece via rank-ordered BPE */
static int bpe_encode_piece(const struct hexrex_tokenizer *t, const uint8_t *bytes, size_t len, int32_t *out,
                            int max_out) {
    if (len == 0) return 0;
    int32_t *ids = (int32_t *)malloc(len * sizeof(int32_t));
    if (!ids) return -1;
    int n = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = bytes[i];
        int32_t id = tok_map_find(t, t->byte_to_utf8[b], t->byte_to_ulen[b]);
        if (id >= 0) ids[n++] = id;
    }

    while (n >= 2) {
        int32_t best_rank = 0x7FFFFFFF;
        int32_t best_merged = -1;
        int best_pos = -1;
        for (int i = 0; i < n - 1; ++i) {
            int32_t m = -1;
            int32_t r = merge_map_find(t, ids[i], ids[i + 1], &m);
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best_merged = m;
                best_pos = i;
            }
        }
        if (best_pos < 0) break;
        ids[best_pos] = best_merged;
        memmove(ids + best_pos + 1, ids + best_pos + 2, (size_t)(n - best_pos - 2) * sizeof(int32_t));
        n--;
    }

    int written = (n < max_out) ? n : max_out;
    memcpy(out, ids, (size_t)written * sizeof(int32_t));
    free(ids);
    return written;
}

/* Simplified GPT-4 / LFM3 pre-tokenizer splitting words, numbers (1..3 digits), punctuation, whitespace */
static int encode_plain_span(const struct hexrex_tokenizer *t, const char *s, size_t len, int32_t *out, int max_out) {
    int total = 0;
    size_t i = 0;
    while (i < len && total < max_out) {
        size_t start = i;
        unsigned char c = (unsigned char)s[i];
        if (c == '\r' || c == '\n') {
            while (i < len && (s[i] == '\r' || s[i] == '\n')) i++;
        } else if (isspace(c)) {
            /* Attach single leading space to following word/punct if present */
            if (c == ' ' && i + 1 < len && (isalpha((unsigned char)s[i + 1]) || (unsigned char)s[i + 1] >= 0x80)) {
                i++;
                while (i < len && (isalpha((unsigned char)s[i]) || (unsigned char)s[i] >= 0x80)) i++;
            } else if (c == ' ' && i + 1 < len && !isspace((unsigned char)s[i + 1]) &&
                       !isdigit((unsigned char)s[i + 1])) {
                i++;
                while (i < len && !isspace((unsigned char)s[i]) && !isalnum((unsigned char)s[i]) &&
                       (unsigned char)s[i] < 0x80)
                    i++;
            } else {
                while (i < len && isspace((unsigned char)s[i]) && s[i] != '\r' && s[i] != '\n') i++;
            }
        } else if (isalpha(c) || c >= 0x80) {
            while (i < len && (isalpha((unsigned char)s[i]) || (unsigned char)s[i] >= 0x80)) i++;
        } else if (isdigit(c)) {
            int d = 0;
            while (i < len && isdigit((unsigned char)s[i]) && d < 3) {
                i++;
                d++;
            }
        } else {
            /* Contractions like 's 't 're 've 'm 'll 'd */
            if (c == '\'' && i + 1 < len && isalpha((unsigned char)s[i + 1])) {
                i++;
                if (i + 1 < len && isalpha((unsigned char)s[i + 1]))
                    i += 2;
                else
                    i++;
            } else {
                while (i < len && !isspace((unsigned char)s[i]) && !isalnum((unsigned char)s[i]) &&
                       (unsigned char)s[i] < 0x80)
                    i++;
            }
        }
        if (i == start) i++; /* Unconditional loop-termination invariant */
        int w = bpe_encode_piece(t, (const uint8_t *)(s + start), i - start, out + total, max_out - total);
        if (w < 0) return -1;
        total += w;
    }
    return total;
}

int hexrex_tok_encode(const hexrex_tokenizer_t *t, const char *text, bool add_bos, int32_t *out_ids, int max_ids) {
    if (!t || !text || !out_ids || max_ids <= 0) return -1;
    int total = 0;
    if (add_bos && total < max_ids) out_ids[total++] = t->bos_id;

    size_t len = strlen(text);
    size_t pos = 0, span_start = 0;
    while (pos < len && total < max_ids) {
        int matched = -1;
        if (text[pos] == '<') {
            for (int s = 0; s < t->num_specials; ++s) {
                size_t sl = t->specials[s].len;
                if (pos + sl <= len && memcmp(text + pos, t->specials[s].str, sl) == 0) {
                    matched = s;
                    break;
                }
            }
        }
        if (matched >= 0) {
            if (pos > span_start) {
                int w = encode_plain_span(t, text + span_start, pos - span_start, out_ids + total, max_ids - total);
                if (w < 0) return -1;
                total += w;
            }
            if (total < max_ids) out_ids[total++] = t->specials[matched].id;
            pos += t->specials[matched].len;
            span_start = pos;
        } else {
            pos++;
        }
    }
    if (pos > span_start && total < max_ids) {
        int w = encode_plain_span(t, text + span_start, pos - span_start, out_ids + total, max_ids - total);
        if (w < 0) return -1;
        total += w;
    }
    return total;
}

int hexrex_tok_decode_id(const hexrex_tokenizer_t *t, int32_t id, char *buf, size_t cap) {
    if (!t || !buf || cap == 0) return 0;
    if (id < 0 || (uint32_t)id >= t->vocab_cap || !t->id_to_bytes[id]) {
        buf[0] = '\0';
        return 0;
    }
    size_t n = t->id_to_blen[id];
    if (n >= cap) n = cap - 1;
    memcpy(buf, t->id_to_bytes[id], n);
    buf[n] = '\0';
    return (int)n;
}

char *hexrex_tok_decode(const hexrex_tokenizer_t *t, const int32_t *ids, int count) {
    if (!t || !ids || count < 0) return NULL;
    size_t total = 0;
    for (int i = 0; i < count; ++i) {
        int32_t id = ids[i];
        if (id >= 0 && (uint32_t)id < t->vocab_cap && t->id_to_bytes[id]) {
            total += t->id_to_blen[id];
        }
    }
    char *s = (char *)malloc(total + 1);
    if (!s) return NULL;
    size_t p = 0;
    for (int i = 0; i < count; ++i) {
        int32_t id = ids[i];
        if (id >= 0 && (uint32_t)id < t->vocab_cap && t->id_to_bytes[id]) {
            size_t bl = t->id_to_blen[id];
            memcpy(s + p, t->id_to_bytes[id], bl);
            p += bl;
        }
    }
    s[p] = '\0';
    return s;
}
