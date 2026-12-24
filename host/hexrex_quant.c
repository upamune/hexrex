/*
 * hexrex_quant.c — Pure C11 Standalone Quantizer, Multi-Shard Converter & .hxen Engram Builder
 *
 * Reads single-file or multi-shard Hugging Face BF16 / F16 / F32 master weights
 * (.safetensors, model.safetensors.index.json, or checkpoint directory) directly
 * (zero Python / PyTorch / external JSON libs required!) and produces:
 *   1. 4096-byte UFS/DMA-aligned .hxr v1 model containers in:
 *        - hx4  : Custom HX4_V81 4-bit HMX/HVX-native tile format (4.50 bpw)
 *        - hx2  : Custom HX2_V81 2-bit HMX/HVX-native tile format (3.00 bpw)
 *        - bf16 : Unquantized BF16 master weights (for exact PyTorch parity checks)
 *        - f16  : Unquantized IEEE-754 FP16 weights
 *        - f32  : Unquantized FP32 weights
 *      with automatic config.json parsing, single-shard lazy mmap (bounded RAM for 70+ GB
 *      checkpoints!), and automatic Qwen4-35B-A3B 256-expert contiguous slab packing
 *      (model.layers.<L>.mlp.experts.<E>.{gate_proj|w1,up_proj|w3,down_proj|w2}.weight
 *       -> model.layers.<L>.mlp.experts.slabs).
 *   2. Direct-UFS 4-bit Engram 3-gram tables (.hxen, 18B / 32-dim) via --build-engram.
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

#include <math.h>
#include "../include/hexrex_w4a8.h"
#include "../include/hexrex_lfm3.h"
#include "../include/hexrex_hxr.h"
#include "../include/hexrex_ufs.h"

#define QUANT_MAX_SHARDS  256u
#define QUANT_MAX_LAYERS  64u
#define QUANT_MAX_EXPERTS 512u

/* ============================================================================
 * Minimal Self-Contained JSON Scanner for safetensors, index.json & config.json
 * ============================================================================ */
typedef struct {
    char path[1024];
    uint64_t data_base_off;
    size_t file_size;
} st_shard_t;

typedef struct {
    char name[HXR_MAX_NAME];
    char dtype[16]; /* "BF16", "F16", "F32", "I64", ... */
    uint32_t shard_idx;
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t data_start;
    uint64_t data_end;
    bool consumed_by_slab;
} st_entry_t;

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *parse_json_string(const char *p, const char *end, char *out, size_t cap) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) p++;
        if (out && n + 1 < cap) out[n++] = *p;
        p++;
    }
    if (out && cap > 0) out[n] = '\0';
    if (p >= end || *p != '"') return NULL;
    return p + 1;
}

static const char *parse_json_uint64(const char *p, const char *end, uint64_t *val) {
    p = skip_ws(p, end);
    if (p >= end || !isdigit((unsigned char)*p)) return NULL;
    uint64_t v = 0;
    while (p < end && isdigit((unsigned char)*p)) {
        v = v * 10u + (uint64_t)(*p - '0');
        p++;
    }
    *val = v;
    return p;
}

static const char *parse_json_double(const char *p, const char *end, double *val) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    char buf[64];
    size_t n = 0;
    while (p < end && n + 1 < sizeof(buf) &&
           (isdigit((unsigned char)*p) || *p == '-' || *p == '+' || *p == '.' || *p == 'e' || *p == 'E')) {
        buf[n++] = *p++;
    }
    if (n == 0) return NULL;
    buf[n] = '\0';
    *val = strtod(buf, NULL);
    return p;
}

static const char *skip_json_value(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return parse_json_string(p, end, NULL, 0);
    if (*p == '{' || *p == '[') {
        char open_c = *p, close_c = (*p == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = parse_json_string(p, end, NULL, 0);
                if (!p) return NULL;
                continue;
            }
            if (*p == open_c)
                depth++;
            else if (*p == close_c)
                depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    const char *start = p;
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return (p > start) ? p : NULL;
}

static int parse_safetensors_header(const char *json, size_t len, uint32_t shard_idx, st_entry_t **entries,
                                    uint32_t *count, uint32_t *cap) {
    const char *p = json, *end = json + len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    p++;

    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') {
            p++;
            continue;
        }

        char key[256];
        p = parse_json_string(p, end, key, sizeof(key));
        if (!p) return -1;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') return -1;
        p = skip_ws(p + 1, end);

        if (strcmp(key, "__metadata__") == 0) {
            p = skip_json_value(p, end);
            if (!p) return -1;
            continue;
        }
        if (p >= end || *p != '{') return -1;
        p++;

        st_entry_t e;
        memset(&e, 0, sizeof(e));
        snprintf(e.name, HXR_MAX_NAME, "%.*s", (int)(HXR_MAX_NAME - 1), key);
        e.shard_idx = shard_idx;

        while (p < end) {
            p = skip_ws(p, end);
            if (p >= end || *p == '}') {
                if (p < end) p++;
                break;
            }
            if (*p == ',') {
                p++;
                continue;
            }
            char fkey[64];
            p = parse_json_string(p, end, fkey, sizeof(fkey));
            if (!p) return -1;
            p = skip_ws(p, end);
            if (p >= end || *p != ':') return -1;
            p = skip_ws(p + 1, end);

            if (strcmp(fkey, "dtype") == 0) {
                p = parse_json_string(p, end, e.dtype, sizeof(e.dtype));
            } else if (strcmp(fkey, "shape") == 0) {
                if (p >= end || *p != '[') return -1;
                p++;
                e.ndim = 0;
                while (p < end) {
                    p = skip_ws(p, end);
                    if (p < end && *p == ']') {
                        p++;
                        break;
                    }
                    if (*p == ',') {
                        p++;
                        continue;
                    }
                    uint64_t dim = 0;
                    p = parse_json_uint64(p, end, &dim);
                    if (!p) return -1;
                    if (e.ndim < 4) e.shape[e.ndim++] = (uint32_t)dim;
                }
            } else if (strcmp(fkey, "data_offsets") == 0) {
                if (p >= end || *p != '[') return -1;
                p++;
                p = parse_json_uint64(p, end, &e.data_start);
                if (!p) return -1;
                p = skip_ws(p, end);
                if (p < end && *p == ',') p++;
                p = parse_json_uint64(p, end, &e.data_end);
                if (!p) return -1;
                p = skip_ws(p, end);
                if (p < end && *p == ']') p++;
            } else {
                p = skip_json_value(p, end);
            }
            if (!p) return -1;
        }

        if (*count == *cap) {
            uint32_t ncap = (*cap == 0u) ? 512u : (*cap * 2u);
            st_entry_t *tmp = (st_entry_t *)realloc(*entries, (size_t)ncap * sizeof(st_entry_t));
            if (!tmp) return -1;
            *entries = tmp;
            *cap = ncap;
        }
        (*entries)[(*count)++] = e;
    }
    return 0;
}

static char *read_small_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0 || sz > 64L * 1024L * 1024L) {
        fclose(f);
        return NULL;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

static int parse_index_json_shards(const char *index_path, const char *dir_prefix, st_shard_t *shards,
                                   uint32_t *out_num_shards) {
    size_t len = 0u;
    char *json = read_small_file(index_path, &len);
    if (!json) return -1;

    uint32_t nshards = 0u;
    const char *p = json, *end = json + len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') {
        free(json);
        return -1;
    }
    p++;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') {
            p++;
            continue;
        }
        char key[128];
        p = parse_json_string(p, end, key, sizeof(key));
        if (!p) break;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p = skip_ws(p + 1, end);

        if (strcmp(key, "weight_map") == 0 && p < end && *p == '{') {
            p++;
            while (p < end) {
                p = skip_ws(p, end);
                if (p >= end || *p == '}') {
                    if (p < end) p++;
                    break;
                }
                if (*p == ',') {
                    p++;
                    continue;
                }
                char tname[256], sfile[512];
                p = parse_json_string(p, end, tname, sizeof(tname));
                if (!p) break;
                p = skip_ws(p, end);
                if (p >= end || *p != ':') break;
                p = parse_json_string(p + 1, end, sfile, sizeof(sfile));
                if (!p) break;

                char full[1024];
                if (sfile[0] == '/') {
                    snprintf(full, sizeof(full), "%.1023s", sfile);
                } else {
                    size_t dlen = strlen(dir_prefix);
                    size_t slen = strlen(sfile);
                    if (dlen + 1u + slen >= sizeof(full)) continue;
                    memcpy(full, dir_prefix, dlen);
                    full[dlen] = '/';
                    memcpy(full + dlen + 1u, sfile, slen + 1u);
                }
                bool seen = false;
                for (uint32_t i = 0u; i < nshards; ++i) {
                    if (strcmp(shards[i].path, full) == 0) {
                        seen = true;
                        break;
                    }
                }
                if (!seen && nshards < QUANT_MAX_SHARDS) {
                    memset(&shards[nshards], 0, sizeof(shards[nshards]));
                    snprintf(shards[nshards].path, sizeof(shards[nshards].path), "%s", full);
                    nshards++;
                }
            }
        } else {
            p = skip_json_value(p, end);
            if (!p) break;
        }
    }
    free(json);
    *out_num_shards = nshards;
    return (nshards > 0u) ? 0 : -1;
}

static int cmp_shard_path(const void *a, const void *b) {
    return strcmp(((const st_shard_t *)a)->path, ((const st_shard_t *)b)->path);
}

static int scan_shard_header(st_shard_t *sh, uint32_t shard_idx, st_entry_t **entries, uint32_t *count, uint32_t *cap) {
    int fd = open(sh->path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) {
        close(fd);
        return -1;
    }
    sh->file_size = (size_t)st.st_size;
    uint64_t hdr_len = 0u;
    if (pread(fd, &hdr_len, sizeof(hdr_len), 0) != (ssize_t)sizeof(hdr_len) || hdr_len == 0u ||
        8u + hdr_len > sh->file_size || hdr_len > 64ull * 1024ull * 1024ull) {
        close(fd);
        return -1;
    }
    char *hbuf = (char *)malloc((size_t)hdr_len + 1u);
    if (!hbuf) {
        close(fd);
        return -1;
    }
    size_t got = 0u;
    while (got < (size_t)hdr_len) {
        ssize_t r = pread(fd, hbuf + got, (size_t)hdr_len - got, (off_t)(8u + got));
        if (r <= 0) {
            free(hbuf);
            close(fd);
            return -1;
        }
        got += (size_t)r;
    }
    hbuf[hdr_len] = '\0';
    close(fd);
    sh->data_base_off = 8u + hdr_len;

    int rc = parse_safetensors_header(hbuf, (size_t)hdr_len, shard_idx, entries, count, cap);
    free(hbuf);
    return rc;
}

/* Lazy single-shard mmap cache: maps AT MOST ONE shard at a time (keeps RAM bounded on 70+ GB checkpoints!) */
typedef struct {
    const st_shard_t *shards;
    uint32_t num_shards;
    int32_t cur_shard;
    int fd;
    void *map_base;
    size_t map_size;
} shard_mapper_t;

static void shard_mapper_init(shard_mapper_t *sm, const st_shard_t *shards, uint32_t num_shards) {
    sm->shards = shards;
    sm->num_shards = num_shards;
    sm->cur_shard = -1;
    sm->fd = -1;
    sm->map_base = NULL;
    sm->map_size = 0u;
}

static void shard_mapper_close(shard_mapper_t *sm) {
    if (sm->map_base) {
        munmap(sm->map_base, sm->map_size);
        sm->map_base = NULL;
    }
    if (sm->fd >= 0) {
        close(sm->fd);
        sm->fd = -1;
    }
    sm->cur_shard = -1;
    sm->map_size = 0u;
}

static const uint8_t *shard_mapper_get(shard_mapper_t *sm, const st_entry_t *e) {
    if (!sm || !e || e->shard_idx >= sm->num_shards) return NULL;
    if (sm->cur_shard != (int32_t)e->shard_idx) {
        shard_mapper_close(sm);
        const st_shard_t *sh = &sm->shards[e->shard_idx];
        sm->fd = open(sh->path, O_RDONLY);
        if (sm->fd < 0) return NULL;
        void *m = mmap(NULL, sh->file_size, PROT_READ, MAP_PRIVATE, sm->fd, 0);
        if (m == MAP_FAILED) {
            close(sm->fd);
            sm->fd = -1;
            return NULL;
        }
        sm->map_base = m;
        sm->map_size = sh->file_size;
        sm->cur_shard = (int32_t)e->shard_idx;
    }
    const st_shard_t *sh = &sm->shards[e->shard_idx];
    uint64_t off = sh->data_base_off + e->data_start;
    if (off > sm->map_size || e->data_end < e->data_start || (e->data_end - e->data_start) > sm->map_size - off) {
        return NULL;
    }
    return (const uint8_t *)sm->map_base + off;
}

static int cmp_st_entry(const void *a, const void *b) {
    return strcmp(((const st_entry_t *)a)->name, ((const st_entry_t *)b)->name);
}

/* Populate hxr_header_t architectural defaults for each supported model */
static void init_header_for_arch(hxr_header_t *h, hxr_arch_t arch) {
    memset(h, 0, sizeof(*h));
    h->magic = HXR_MAGIC;
    h->version = HXR_VERSION;
    h->arch = (uint32_t)arch;

    if (arch == HXR_ARCH_LFM3_1_7B) {
        h->vocab_size = 128000u;
        h->hidden_size = 2048u;
        h->intermediate_size = 7680u;
        h->num_layers = 24u;
        h->num_heads = 16u;
        h->num_kv_heads = 4u;
        h->head_dim = 128u;
        h->max_seq_len = 32768u;
        h->sliding_window = 256u;
        h->conv_kernel = 7u;
        h->flags = 0x3u; /* bit0=tie_embeddings, bit1=sandwich_norm */
        h->norm_eps = 1e-5f;
        h->rope_theta_full = 1000000.0f;
        h->rope_theta_sliding = 10000.0f;
        h->partial_rotary_full = 0.5f;
        static const uint8_t ltypes[24] = {0, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0};
        memcpy(h->layer_types, ltypes, 24);
    } else if (arch == HXR_ARCH_LFM3_DFLASH2) {
        h->vocab_size = 128000u;
        h->hidden_size = 2048u;
        h->intermediate_size = 6144u;
        h->num_layers = 5u;
        h->num_heads = 16u;
        h->num_kv_heads = 4u;
        h->head_dim = 128u;
        h->max_seq_len = 32768u;
        h->conv_kernel = 2u;
        h->flags = 0x4u; /* bit2=interleaved_rope */
        h->norm_eps = 1e-5f;
        h->rope_theta_full = 1000000.0f;
        h->partial_rotary_full = 1.0f;
        h->block_size = 16u;
        h->selector_rank = 256u;
        h->selector_top_k = 16u;
        static const uint32_t taps[5] = {2u, 6u, 10u, 18u, 22u};
        memcpy(h->tap_layers, taps, sizeof(taps));
        for (int i = 0; i < 5; ++i) h->layer_types[i] = 1u;
    } else if (arch == HXR_ARCH_QWEN4_35B_A3B) {
        h->vocab_size = 248320u;
        h->hidden_size = 2048u;
        h->intermediate_size = 512u;
        h->num_layers = 40u;
        h->num_heads = 16u;
        h->num_kv_heads = 2u;
        h->head_dim = 256u;
        h->max_seq_len = 32768u;
        h->conv_kernel = 4u;
        h->norm_eps = 1e-6f;
        h->rope_theta_full = 10000000.0f;
        h->partial_rotary_full = 0.25f;
        h->num_experts = 256u;
        h->experts_per_tok = 8u;
        h->moe_intermediate = 512u;
        h->hc_count = 4u;
        h->hc_lowrank = 256u;
        for (int i = 0; i < 40; ++i) h->layer_types[i] = ((i % 4) == 3) ? 1u : 0u;
    }
}

/* Auto-parse Hugging Face config.json to override architectural hyperparameters */
static void apply_config_json(const char *cfg_path, hxr_header_t *h, hxr_arch_t *arch_inout, bool arch_is_auto) {
    size_t len = 0u;
    char *json = read_small_file(cfg_path, &len);
    if (!json) return;

    const char *p = json, *end = json + len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') {
        free(json);
        return;
    }
    p++;
    uint32_t cfg_experts = 0u, cfg_block = 0u, cfg_sel_rank = 0u;
    bool saw_layer_types = false, saw_conv_kernel = false, saw_head_dim = false;
    bool saw_hc_count = false, saw_partial_rotary = false, saw_norm_eps = false, saw_rope_theta = false;

    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') {
            p++;
            continue;
        }
        char key[128];
        p = parse_json_string(p, end, key, sizeof(key));
        if (!p) break;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p = skip_ws(p + 1, end);

        double dval = 0.0;
        const char *np = NULL;
        if (strcmp(key, "vocab_size") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->vocab_size = (uint32_t)dval;
            p = np;
        } else if (strcmp(key, "hidden_size") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->hidden_size = (uint32_t)dval;
            p = np;
        } else if (strcmp(key, "intermediate_size") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->intermediate_size = (uint32_t)dval;
            p = np;
        } else if (strcmp(key, "num_hidden_layers") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->num_layers = (uint32_t)dval;
            p = np;
        } else if (strcmp(key, "num_attention_heads") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->num_heads = (uint32_t)dval;
            p = np;
        } else if (strcmp(key, "num_key_value_heads") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->num_kv_heads = (uint32_t)dval;
            p = np;
        } else if (strcmp(key, "head_dim") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->head_dim = (uint32_t)dval;
            saw_head_dim = true;
            p = np;
        } else if (strcmp(key, "max_position_embeddings") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->max_seq_len = (uint32_t)dval;
            p = np;
        } else if (strcmp(key, "sliding_window") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->sliding_window = (uint32_t)dval;
            p = np;
        } else if ((strcmp(key, "conv_L_cache") == 0 || strcmp(key, "linear_conv_kernel_dim") == 0 ||
                    strcmp(key, "conv_kernel") == 0) &&
                   (np = parse_json_double(p, end, &dval)) != NULL) {
            h->conv_kernel = (uint32_t)dval;
            saw_conv_kernel = true;
            p = np;
        } else if ((strcmp(key, "rms_norm_eps") == 0 || strcmp(key, "norm_eps") == 0) &&
                   (np = parse_json_double(p, end, &dval)) != NULL) {
            h->norm_eps = (float)dval;
            saw_norm_eps = true;
            p = np;
        } else if (strcmp(key, "rope_theta") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->rope_theta_full = (float)dval;
            saw_rope_theta = true;
            p = np;
        } else if (strcmp(key, "partial_rotary_factor") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->partial_rotary_full = (float)dval;
            saw_partial_rotary = true;
            p = np;
        } else if (strcmp(key, "num_experts") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->num_experts = (uint32_t)dval;
            cfg_experts = h->num_experts;
            p = np;
        } else if ((strcmp(key, "num_experts_per_tok") == 0 || strcmp(key, "experts_per_tok") == 0) &&
                   (np = parse_json_double(p, end, &dval)) != NULL) {
            h->experts_per_tok = (uint32_t)dval;
            p = np;
        } else if ((strcmp(key, "moe_intermediate_size") == 0 || strcmp(key, "moe_intermediate") == 0) &&
                   (np = parse_json_double(p, end, &dval)) != NULL) {
            h->moe_intermediate = (uint32_t)dval;
            p = np;
        } else if (strcmp(key, "hc_count") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->hc_count = (uint32_t)dval;
            saw_hc_count = true;
            p = np;
        } else if (strcmp(key, "block_size") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->block_size = (uint32_t)dval;
            cfg_block = h->block_size;
            p = np;
        } else if (strcmp(key, "selector_rank") == 0 && (np = parse_json_double(p, end, &dval)) != NULL) {
            h->selector_rank = (uint32_t)dval;
            cfg_sel_rank = h->selector_rank;
            p = np;
        } else if (strcmp(key, "layer_types") == 0 && p < end && *p == '[') {
            p++;
            uint32_t li = 0u;
            while (p < end) {
                p = skip_ws(p, end);
                if (p < end && *p == ']') {
                    p++;
                    break;
                }
                if (p >= end) break;
                if (*p == ',') {
                    p++;
                    continue;
                }
                if (*p == '"') {
                    char lt[64];
                    p = parse_json_string(p, end, lt, sizeof(lt));
                    if (!p) break;
                    if (li < 64u) {
                        if (strstr(lt, "sliding") != NULL)
                            h->layer_types[li] = 2u;
                        else if (strstr(lt, "full") != NULL || strstr(lt, "self_attention") != NULL)
                            h->layer_types[li] = 1u;
                        else
                            h->layer_types[li] = 0u;
                        li++;
                    }
                } else {
                    uint64_t lv = 0u;
                    p = parse_json_uint64(p, end, &lv);
                    if (!p) break;
                    if (li < 64u) h->layer_types[li++] = (uint8_t)lv;
                }
            }
            if (li > 0u) saw_layer_types = true;
        } else {
            p = skip_json_value(p, end);
        }
        if (!p) break;
    }
    free(json);

    if (arch_is_auto) {
        if (cfg_experts > 1u)
            *arch_inout = HXR_ARCH_QWEN4_35B_A3B;
        else if (cfg_block > 0u || cfg_sel_rank > 0u)
            *arch_inout = HXR_ARCH_LFM3_DFLASH2;
        else
            *arch_inout = HXR_ARCH_LFM3_1_7B;
        h->arch = (uint32_t)(*arch_inout);
    }
    if (!saw_head_dim && h->num_heads > 0u && h->hidden_size >= h->num_heads) {
        h->head_dim = h->hidden_size / h->num_heads;
    }
    if (*arch_inout == HXR_ARCH_QWEN4_35B_A3B) {
        if (!saw_conv_kernel) h->conv_kernel = 4u;
        if (!saw_hc_count) h->hc_count = 4u;
        if (!saw_partial_rotary) h->partial_rotary_full = 0.25f;
        if (!saw_norm_eps) h->norm_eps = 1e-6f;
        if (!saw_rope_theta) h->rope_theta_full = 10000000.0f;
        if (!saw_layer_types && h->num_layers > 0u && h->num_layers <= 64u) {
            for (uint32_t i = 0u; i < h->num_layers; ++i) h->layer_types[i] = ((i % 4u) == 3u) ? 1u : 0u;
        }
    }
    printf("[QUANT] Auto-loaded config: %s (arch=%u L=%u H=%u V=%u experts=%u)\n", cfg_path, h->arch, h->num_layers,
           h->hidden_size, h->vocab_size, h->num_experts);
}

static bool should_quantize_tile(const st_entry_t *e, const char *mode, bool quant_embed) {
    if (strcmp(mode, "hx4") != 0 && strcmp(mode, "hx2") != 0) return false;
    if (e->ndim != 2u) return false;
    uint32_t N = e->shape[0], K = e->shape[1];
    if ((N & 31u) != 0u || (K & 31u) != 0u) return false;
    if (N < 64u || K < 64u) return false;
    if (!quant_embed && strstr(e->name, "embed_tokens") != NULL) return false;
    if (!quant_embed && strstr(e->name, "lm_head") != NULL) return false;
    if (strstr(e->name, "candidate_selector.") != NULL) return false;
    if (!quant_embed && (strstr(e->name, "self_attn.k_proj") != NULL || strstr(e->name, "self_attn.v_proj") != NULL ||
                         strstr(e->name, "conv.out_proj") != NULL)) {
        return false;
    }
    if (strstr(e->name, "mlp.gate") != NULL) return false;
    return true;
}

static hxr_dtype_t target_dtype_for(const st_entry_t *e, const char *mode, bool quant_embed) {
    if (e->ndim != 2u || e->shape[0] < 64u || e->shape[1] < 16u) return HXR_DTYPE_F32;
    if (strstr(e->name, "conv1d") != NULL || strstr(e->name, "conv.conv") != NULL || strstr(e->name, "mhc_") != NULL ||
        strstr(e->name, "norm") != NULL || strstr(e->name, "shared_expert_gate") != NULL) {
        return HXR_DTYPE_F32;
    }
    if (strcmp(mode, "w4a8") == 0 && should_quantize_tile(e, "hx4", true)) {
        if (strstr(e->name, "embed_tokens") || strstr(e->name, "lm_head")) return HXR_DTYPE_HX4_V81;
        if (w4a8_bytes(e->shape[0], e->shape[1])) return HXR_DTYPE_W4A8_V81;
    }
    if (should_quantize_tile(e, mode, quant_embed)) {
        return (strcmp(mode, "hx2") == 0) ? HXR_DTYPE_HX2_V81 : HXR_DTYPE_HX4_V81;
    }
    if (strcmp(mode, "bf16") == 0) return HXR_DTYPE_BF16;
    if (strcmp(mode, "f32") == 0) return HXR_DTYPE_F32;
    return HXR_DTYPE_F16;
}

static hxr_dtype_t parse_expert_dtype(const char *exp_mode, const char *mode) {
    const char *m = exp_mode ? exp_mode : mode;
    if (strcmp(m, "hx2") == 0) return HXR_DTYPE_HX2_V81;
    if (strcmp(m, "hx4") == 0) return HXR_DTYPE_HX4_V81;
    if (strcmp(m, "f32") == 0) return HXR_DTYPE_F32;
    if (strcmp(m, "f16") == 0) return HXR_DTYPE_F16;
    return HXR_DTYPE_HX4_V81;
}

static uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1u) & ~(a - 1u);
}

static int write_all(int fd, const void *buf, size_t nbytes) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = write(fd, p + done, nbytes - done);
        if (w <= 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

static uint64_t bytes_for_matrix(hxr_dtype_t dt, uint32_t N, uint32_t K, uint64_t nelem) {
    if (dt == HXR_DTYPE_W4A8_V81) return w4a8_bytes(N, K);
    if (dt == HXR_DTYPE_HX4_V81) return (uint64_t)(N >> 5) * (uint64_t)(K >> 5) * sizeof(hx4_v81_tile_t);
    if (dt == HXR_DTYPE_HX2_V81) return (uint64_t)(N >> 5) * (uint64_t)(K >> 5) * sizeof(hx2_v81_tile_t);
    if (dt == HXR_DTYPE_F32) return nelem * sizeof(float);
    return nelem * sizeof(uint16_t);
}

static lfm3_calibration_t *calibration;

static bool load_calibration(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    char magic[4];
    calibration = calloc(LFM3_NUM_LAYERS, sizeof(*calibration));
    bool ok = calibration && fread(magic, 1, 4, f) == 4 && !memcmp(magic, "W4C1", 4) &&
              fread(calibration, sizeof(*calibration), LFM3_NUM_LAYERS, f) == LFM3_NUM_LAYERS && fgetc(f) == EOF;
    fclose(f);
    return ok;
}

static const float *w4_importance(const st_entry_t *e) {
    unsigned l;
    if (sscanf(e->name, "model.layers.%u.", &l) != 1 || l >= LFM3_NUM_LAYERS) return NULL;
    const lfm3_calibration_t *c = calibration + l;
    if (strstr(e->name, ".weight")) {
        if (strstr(e->name, ".feed_forward.w2.")) return e->shape[1] == LFM3_INTER ? c->ffn_down : NULL;
        if (e->shape[1] != LFM3_HIDDEN) return NULL;
        if (strstr(e->name, ".feed_forward.")) return c->ffn_in;
        if (strstr(e->name, ".o_proj.") || strstr(e->name, ".out_proj.")) return c->op_out;
        return c->op_in;
    }
    return NULL;
}

typedef struct {
    const uint16_t *weights;
    hexrex_w4a8_t *dst;
    const float *importance;
    uint32_t k;
} w4_quant_job_t;

static inline int w4_round(float x) {
    int v = (int)(x + copysignf(0.5f, x));
    return v < -8 ? -8 : v > 7 ? 7 : v;
}

/* Fit a signed scale per channel and group, including both tails. */
static void quant_w4a8(uint32_t begin, uint32_t end, void *arg) {
    w4_quant_job_t *j = arg;
    for (uint32_t i = begin; i < end; i++) {
        const uint32_t groups = j->k / W4A8_GROUP;
        const uint16_t *src = j->weights + (size_t)(i / groups) * 32 * j->k + (i % groups) * W4A8_GROUP;
        hexrex_w4a8_t *p = j->dst + i;
        float importance[W4A8_GROUP];
        if (j->importance) {
            const float *sq = j->importance + (i % groups) * W4A8_GROUP;
            float sum = 0;
            for (uint32_t k = 0; k < W4A8_GROUP; k++) sum += sq[k];
            float damp = 0.01f * sum / W4A8_GROUP;
            for (uint32_t k = 0; k < W4A8_GROUP; k++) importance[k] = sq[k] + damp;
        }
        memset(p, 0, sizeof(*p));
        for (uint32_t n = 0; n < 32; n++) {
            float x[W4A8_GROUP], peak = 0;
            for (uint32_t k = 0; k < W4A8_GROUP; k++) {
                x[k] = hexrex_bf16_to_f32(src[n * j->k + k]);
                peak = fmaxf(peak, fabsf(x[k]));
            }
            if (peak < 1e-20f) continue;
            float scale = peak / 7.f, best = INFINITY;
            for (int r = 0; r <= 8; r++) {
                float candidate = peak * ((1.f - .045f * r) / 7.f), inv = 1.f / candidate;
                float err = 0;
                for (uint32_t k = 0; k < W4A8_GROUP; k++) {
                    float diff = x[k] - candidate * w4_round(x[k] * inv);
                    err += (j->importance ? importance[k] : 1.f) * diff * diff;
                }
                if (err < best) {
                    best = err;
                    scale = candidate;
                }
            }
            /* Least-squares refit with a fixed codebook, then round again. */
            if (j->importance)
                for (int iter = 0; iter < 3; iter++) {
                    float dot = 0, sq = 0, inv = 1.f / scale;
                    for (uint32_t k = 0; k < W4A8_GROUP; k++) {
                        float q = (float)w4_round(x[k] * inv);
                        dot += importance[k] * q * x[k];
                        sq += importance[k] * q * q;
                    }
                    if (!(sq > 0 && dot > 0)) break;
                    scale = fmaxf(dot / sq, peak / 16.f);
                }
            float inv = 1.f / scale;
            p->scale[n] = scale;
            for (uint32_t k = 0; k < W4A8_GROUP; k++) {
                int q = w4_round(x[k] * inv);
                p->qs[w4a8_offset(n, k)] |= (uint8_t)((q & 15) << (k & 4u));
                p->correction[n] += 8 * q;
            }
        }
    }
}

static int convert_tensor_payload(const st_entry_t *e, const void *src_v, hxr_dtype_t target_dt, void *work_v) {
    uint64_t nelem = 1u;
    for (uint32_t k = 0u; k < e->ndim; ++k) nelem *= e->shape[k];

    if (target_dt == HXR_DTYPE_W4A8_V81) {
        if (strcmp(e->dtype, "BF16") != 0) return -1;
        const float *importance = NULL;
        if (calibration) {
            importance = w4_importance(e);
            if (!importance) return -1;
            double sum = 0;
            for (uint32_t k = 0; k < e->shape[1]; k++) {
                if (!(importance[k] >= 0 && importance[k] < 1e20f)) return -1;
                sum += importance[k];
            }
            if (sum == 0) return -1;
        }
        w4_quant_job_t job = {src_v, work_v, importance, e->shape[1]};
        hexrex_parallel_for((e->shape[0] / 32u) * (e->shape[1] / W4A8_GROUP), quant_w4a8, &job);
    } else if (target_dt == HXR_DTYPE_HX4_V81) {
        if (strcmp(e->dtype, "BF16") == 0)
            hexrex_quantize_bf16_to_hx4((hx4_v81_tile_t *)work_v, (const uint16_t *)src_v, e->shape[0], e->shape[1]);
        else if (strcmp(e->dtype, "F16") == 0)
            hexrex_quantize_f16_to_hx4((hx4_v81_tile_t *)work_v, (const uint16_t *)src_v, e->shape[0], e->shape[1]);
        else if (strcmp(e->dtype, "F32") == 0)
            hexrex_quantize_f32_to_hx4((hx4_v81_tile_t *)work_v, (const float *)src_v, e->shape[0], e->shape[1]);
        else
            return -1;
    } else if (target_dt == HXR_DTYPE_HX2_V81) {
        if (strcmp(e->dtype, "BF16") == 0)
            hexrex_quantize_bf16_to_hx2((hx2_v81_tile_t *)work_v, (const uint16_t *)src_v, e->shape[0], e->shape[1]);
        else if (strcmp(e->dtype, "F16") == 0)
            hexrex_quantize_f16_to_hx2((hx2_v81_tile_t *)work_v, (const uint16_t *)src_v, e->shape[0], e->shape[1]);
        else if (strcmp(e->dtype, "F32") == 0)
            hexrex_quantize_f32_to_hx2((hx2_v81_tile_t *)work_v, (const float *)src_v, e->shape[0], e->shape[1]);
        else
            return -1;
    } else if (target_dt == HXR_DTYPE_F32) {
        float *dst = (float *)work_v;
        if (strcmp(e->dtype, "BF16") == 0) {
            const uint16_t *p = (const uint16_t *)src_v;
            for (uint64_t k = 0; k < nelem; ++k) dst[k] = hexrex_bf16_to_f32(p[k]);
        } else if (strcmp(e->dtype, "F16") == 0) {
            const uint16_t *p = (const uint16_t *)src_v;
            for (uint64_t k = 0; k < nelem; ++k) dst[k] = hexrex_fp16_to_f32(p[k]);
        } else if (strcmp(e->dtype, "F32") == 0) {
            memcpy(dst, src_v, (size_t)(nelem * sizeof(float)));
        } else {
            return -1;
        }
    } else if (target_dt == HXR_DTYPE_BF16) {
        uint16_t *dst = (uint16_t *)work_v;
        if (strcmp(e->dtype, "BF16") == 0) {
            memcpy(dst, src_v, (size_t)(nelem * sizeof(uint16_t)));
        } else if (strcmp(e->dtype, "F32") == 0) {
            const float *p = (const float *)src_v;
            for (uint64_t k = 0; k < nelem; ++k) dst[k] = hexrex_f32_to_bf16(p[k]);
        } else if (strcmp(e->dtype, "F16") == 0) {
            const uint16_t *p = (const uint16_t *)src_v;
            for (uint64_t k = 0; k < nelem; ++k) dst[k] = hexrex_f32_to_bf16(hexrex_fp16_to_f32(p[k]));
        } else {
            return -1;
        }
    } else if (target_dt == HXR_DTYPE_F16) {
        uint16_t *dst = (uint16_t *)work_v;
        if (strcmp(e->dtype, "F16") == 0) {
            memcpy(dst, src_v, (size_t)(nelem * sizeof(uint16_t)));
        } else if (strcmp(e->dtype, "BF16") == 0) {
            const uint16_t *p = (const uint16_t *)src_v;
            for (uint64_t k = 0; k < nelem; ++k) dst[k] = hexrex_f32_to_fp16(hexrex_bf16_to_f32(p[k]));
        } else if (strcmp(e->dtype, "F32") == 0) {
            const float *p = (const float *)src_v;
            for (uint64_t k = 0; k < nelem; ++k) dst[k] = hexrex_f32_to_fp16(p[k]);
        } else {
            return -1;
        }
    } else {
        return -1;
    }
    return 0;
}

/* Parse Qwen4 per-expert tensor name: model.layers.<L>.mlp.experts.<E>.<proj>.weight
 * Maps gate_proj/w1 -> slot 0, up_proj/w3 -> slot 1, down_proj/w2 -> slot 2. */
static bool parse_qwen4_expert_name(const char *name, uint32_t *out_l, uint32_t *out_e, uint32_t *out_proj) {
    unsigned int l = 0u, e = 0u;
    char proj[32] = {0};
    if (sscanf(name, "model.layers.%u.mlp.experts.%u.%31[^.].weight", &l, &e, proj) != 3) return false;
    if (l >= QUANT_MAX_LAYERS || e >= QUANT_MAX_EXPERTS) return false;
    if (strcmp(proj, "w1") == 0 || strcmp(proj, "gate_proj") == 0)
        *out_proj = 0u;
    else if (strcmp(proj, "w3") == 0 || strcmp(proj, "up_proj") == 0)
        *out_proj = 1u;
    else if (strcmp(proj, "w2") == 0 || strcmp(proj, "down_proj") == 0)
        *out_proj = 2u;
    else
        return false;
    *out_l = l;
    *out_e = e;
    return true;
}

/* Parse HF 3D fused MoE expert tensors (Qwen3/3.5/4 style):
 *   model.layers.<L>.mlp.experts.gate_up_proj[.weight] -> kind 0 ([E, 2I, H] or [E, H, 2I])
 *   model.layers.<L>.mlp.experts.down_proj[.weight]    -> kind 1 ([E, H, I]  or [E, I, H]) */
static bool parse_qwen4_fused3d_name(const char *name, uint32_t *out_l, uint32_t *out_kind) {
    unsigned int l = 0u;
    char tail[48] = {0};
    if (sscanf(name, "model.layers.%u.mlp.experts.%47s", &l, tail) != 2) return false;
    if (l >= QUANT_MAX_LAYERS) return false;
    if (strcmp(tail, "gate_up_proj") == 0 || strcmp(tail, "gate_up_proj.weight") == 0) {
        *out_l = l;
        *out_kind = 0u;
        return true;
    }
    if (strcmp(tail, "down_proj") == 0 || strcmp(tail, "down_proj.weight") == 0) {
        *out_l = l;
        *out_kind = 1u;
        return true;
    }
    return false;
}

static inline float read_elem_as_f32(const void *src_v, int src_kind, size_t idx) {
    if (src_kind == 0) return ((const float *)src_v)[idx];
    if (src_kind == 1) return hexrex_bf16_to_f32(((const uint16_t *)src_v)[idx]);
    return hexrex_fp16_to_f32(((const uint16_t *)src_v)[idx]);
}

/* Extract a [rows, cols] FP32 matrix slice for `expert_idx` from a 3D tensor `[E, S1, S2]`.
 *   - !transposed: expert slab is [S1, cols], take rows [row_off .. row_off + rows)
 *   -  transposed: expert slab is [cols, S2], transpose rows [row_off .. row_off + rows) from axis 2 */
static int extract_3d_slice_to_f32(const st_entry_t *e, const void *src_v, uint32_t expert_idx, uint32_t row_off,
                                   uint32_t rows, uint32_t cols, bool transposed, float *dst) {
    int src_kind = -1;
    if (strcmp(e->dtype, "F32") == 0)
        src_kind = 0;
    else if (strcmp(e->dtype, "BF16") == 0)
        src_kind = 1;
    else if (strcmp(e->dtype, "F16") == 0)
        src_kind = 2;
    else
        return -1;

    const size_t s1 = (size_t)e->shape[1];
    const size_t s2 = (size_t)e->shape[2];
    const size_t exp_base = (size_t)expert_idx * s1 * s2;

    if (!transposed) {
        const size_t base = exp_base + (size_t)row_off * s2;
        const size_t total = (size_t)rows * cols;
        if (src_kind == 0) {
            memcpy(dst, (const float *)src_v + base, total * sizeof(float));
        } else {
            for (size_t i = 0u; i < total; ++i) dst[i] = read_elem_as_f32(src_v, src_kind, base + i);
        }
    } else {
        for (uint32_t r = 0u; r < rows; ++r) {
            float *drow = dst + (size_t)r * cols;
            const size_t col_off = (size_t)row_off + r;
            for (uint32_t c = 0u; c < cols; ++c) {
                drow[c] = read_elem_as_f32(src_v, src_kind, exp_base + (size_t)c * s2 + col_off);
            }
        }
    }
    return 0;
}

typedef struct {
    bool is_slab;
    bool is_fused3d;
    uint32_t entry_idx; /* if !is_slab */
    uint32_t layer_idx; /* if is_slab */
    uint32_t num_experts;
    uint32_t gu_idx;
    uint32_t dn_idx;
    uint32_t moe_H;
    uint32_t moe_I;
    bool gu_transposed;
    bool dn_transposed;
    hxr_dtype_t dtype;
    uint64_t w1_bytes;
    uint64_t w3_bytes;
    uint64_t w2_bytes;
} out_plan_t;

/* ============================================================================
 * Pure C11 .hxen Direct-UFS 4-bit Engram Table Builder (18 B / 32-dim blocks)
 * ============================================================================ */
typedef struct {
    const void *src;
    uint8_t *dst;
    uint32_t dim;
    uint32_t row_bytes;
    int src_kind; /* 0=F32, 1=BF16, 2=F16 */
} engram_quant_job_t;

static void engram_quant_worker(uint32_t r_start, uint32_t r_end, void *arg) {
    const engram_quant_job_t *j = (const engram_quant_job_t *)arg;
    const uint32_t ng = j->dim >> 5;
    float gbuf[32];
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint8_t *out_row = j->dst + (size_t)r * j->row_bytes;
        for (uint32_t g = 0u; g < ng; ++g) {
            const size_t base = (size_t)r * j->dim + (size_t)g * 32u;
            float wmin = 0.0f, wmax = 0.0f;
            if (j->src_kind == 0) {
                const float *p = (const float *)j->src + base;
                for (uint32_t k = 0u; k < 32u; ++k) {
                    float v = p[k];
                    gbuf[k] = v;
                    if (v < wmin) wmin = v;
                    if (v > wmax) wmax = v;
                }
            } else if (j->src_kind == 1) {
                const uint16_t *p = (const uint16_t *)j->src + base;
                for (uint32_t k = 0u; k < 32u; ++k) {
                    float v = hexrex_bf16_to_f32(p[k]);
                    gbuf[k] = v;
                    if (v < wmin) wmin = v;
                    if (v > wmax) wmax = v;
                }
            } else {
                const uint16_t *p = (const uint16_t *)j->src + base;
                for (uint32_t k = 0u; k < 32u; ++k) {
                    float v = hexrex_fp16_to_f32(p[k]);
                    gbuf[k] = v;
                    if (v < wmin) wmin = v;
                    if (v > wmax) wmax = v;
                }
            }
            float sc_neg = -wmin / 8.0f;
            float sc_pos = wmax / 7.0f;
            float sc = (sc_neg > sc_pos) ? sc_neg : sc_pos;
            uint16_t sc16 = (sc > 1e-12f) ? hexrex_f32_to_fp16(sc) : 0u;
            float sc_eff = hexrex_fp16_to_f32(sc16);
            float inv = (sc_eff > 1e-12f) ? (1.0f / sc_eff) : 0.0f;
            uint8_t *blk = out_row + (size_t)g * 18u;
            memcpy(blk, &sc16, sizeof(uint16_t));
            for (uint32_t kp = 0u; kp < 16u; ++kp) {
                int q0 = (int)lrintf(gbuf[2u * kp + 0u] * inv) + 8;
                int q1 = (int)lrintf(gbuf[2u * kp + 1u] * inv) + 8;
                if (q0 < 0) q0 = 0;
                if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0;
                if (q1 > 15) q1 = 15;
                blk[2u + kp] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
}

static int build_engram_hxen(const char *in_path, const char *out_path, const char *tensor_name, uint32_t num_heads,
                             uint32_t head_dim) {
    if (!in_path || !out_path || num_heads == 0u || head_dim == 0u || (head_dim & 31u) != 0u) {
        fprintf(stderr, "[ERROR] Invalid --build-engram params (head_dim must be non-zero multiple of 32)\n");
        return 1;
    }

    int ifd = open(in_path, O_RDONLY);
    if (ifd < 0) {
        perror("open engram input");
        return 1;
    }
    struct stat st;
    if (fstat(ifd, &st) != 0 || st.st_size <= 0) {
        close(ifd);
        return 1;
    }
    size_t fsz = (size_t)st.st_size;
    void *imap = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, ifd, 0);
    if (imap == MAP_FAILED) {
        close(ifd);
        return 1;
    }

    const void *src_data = imap;
    uint64_t num_slots = 0u;
    int src_kind = 0; /* F32 */
    size_t plen = strlen(in_path);
    bool is_st = (plen >= 12u && strcmp(in_path + plen - 12u, ".safetensors") == 0);

    if (is_st) {
        uint64_t hlen = 0u;
        memcpy(&hlen, imap, sizeof(uint64_t));
        st_entry_t *ents = NULL;
        uint32_t cnt = 0u, cap = 0u;
        if (hlen == 0u || 8u + hlen > fsz ||
            parse_safetensors_header((const char *)imap + 8u, (size_t)hlen, 0u, &ents, &cnt, &cap) != 0) {
            fprintf(stderr, "[ERROR] Failed to parse safetensors for engram table\n");
            free(ents);
            munmap(imap, fsz);
            close(ifd);
            return 1;
        }
        const st_entry_t *found = NULL;
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (tensor_name && strcmp(ents[i].name, tensor_name) == 0) {
                found = &ents[i];
                break;
            }
            if (!tensor_name && ents[i].ndim == 2u && ents[i].shape[1] == head_dim) {
                found = &ents[i];
                break;
            }
        }
        if (!found || found->ndim != 2u || found->shape[1] != head_dim) {
            fprintf(stderr, "[ERROR] Engram 2D tensor [num_slots, %u] not found in %s\n", head_dim, in_path);
            free(ents);
            munmap(imap, fsz);
            close(ifd);
            return 1;
        }
        num_slots = found->shape[0];
        src_data = (const uint8_t *)imap + 8u + hlen + found->data_start;
        if (strcmp(found->dtype, "BF16") == 0)
            src_kind = 1;
        else if (strcmp(found->dtype, "F16") == 0)
            src_kind = 2;
        else
            src_kind = 0;
        free(ents);
    } else {
        num_slots = (uint64_t)fsz / ((uint64_t)head_dim * sizeof(float));
        src_kind = 0;
    }

    if (num_slots == 0u) {
        fprintf(stderr, "[ERROR] Engram input has 0 rows\n");
        munmap(imap, fsz);
        close(ifd);
        return 1;
    }

    const uint32_t row_bytes = (head_dim >> 5) * 18u;
    hxen_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = HXEN_MAGIC;
    hdr.version = HXEN_VERSION;
    hdr.num_heads = num_heads;
    hdr.head_dim = head_dim;
    hdr.num_slots = num_slots;
    hdr.row_bytes = row_bytes;
    hdr.data_offset = 4096u;
    hdr.table_bytes = num_slots * (uint64_t)row_bytes;

    int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) {
        perror("open engram output");
        munmap(imap, fsz);
        close(ifd);
        return 1;
    }
    static uint8_t zpad[4096];
    if (write_all(ofd, &hdr, sizeof(hdr)) != 0 || write_all(ofd, zpad, 4096u - sizeof(hdr)) != 0) {
        perror("write engram header");
        close(ofd);
        munmap(imap, fsz);
        close(ifd);
        return 1;
    }

    /* Stream quantization in bounded 64K-row chunks so multi-GB Engram tables use < 32 MiB RAM */
    const uint32_t chunk_rows = 65536u;
    uint8_t *out_chunk = (uint8_t *)malloc((size_t)chunk_rows * row_bytes);
    if (!out_chunk) {
        close(ofd);
        munmap(imap, fsz);
        close(ifd);
        return 1;
    }
    const size_t in_row_bytes = (size_t)head_dim * ((src_kind == 0) ? sizeof(float) : sizeof(uint16_t));
    uint64_t done = 0u;
    while (done < num_slots) {
        uint32_t n = (num_slots - done > chunk_rows) ? chunk_rows : (uint32_t)(num_slots - done);
        engram_quant_job_t job = {
            (const uint8_t *)src_data + done * in_row_bytes, out_chunk, head_dim, row_bytes, src_kind,
        };
        hexrex_parallel_for(n, engram_quant_worker, &job);
        if (write_all(ofd, out_chunk, (size_t)n * row_bytes) != 0) {
            perror("write engram payload");
            free(out_chunk);
            close(ofd);
            munmap(imap, fsz);
            close(ifd);
            return 1;
        }
        done += n;
    }

    free(out_chunk);
    close(ofd);
    munmap(imap, fsz);
    close(ifd);
    printf("[ENGRAM] Wrote %s: %llu slots x %u dim (heads=%u, %u B/row, %.2f MiB)\n", out_path,
           (unsigned long long)num_slots, head_dim, num_heads, row_bytes,
           (double)(4096u + hdr.table_bytes) / 1048576.0);
    return 0;
}

static void dirname_of(const char *path, char *out, size_t cap) {
    const char *sl = strrchr(path, '/');
    if (!sl) {
        snprintf(out, cap, ".");
    } else if (sl == path) {
        snprintf(out, cap, "/");
    } else {
        size_t n = (size_t)(sl - path);
        if (n >= cap) n = cap - 1u;
        memcpy(out, path, n);
        out[n] = '\0';
    }
}

int main(int argc, char **argv) {
    const char *in_path = NULL;
    const char *out_path = NULL;
    const char *cfg_path = NULL;
    const char *cal_path = NULL;
    const char *arch_str = "lfm3";
    const char *mode = "hx4";
    const char *expert_mode = NULL;
    const char *engram_in = NULL;
    const char *engram_tensor = NULL;
    uint32_t engram_heads = 8u;
    uint32_t engram_dim = 256u;
    int nthreads = 4;
    bool quant_embed = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--input") == 0 && i + 1 < argc)
            in_path = argv[++i];
        else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc)
            out_path = argv[++i];
        else if (strcmp(argv[i], "--config") == 0 && i + 1 < argc)
            cfg_path = argv[++i];
        else if (strcmp(argv[i], "--arch") == 0 && i + 1 < argc)
            arch_str = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc)
            mode = argv[++i];
        else if (strcmp(argv[i], "--calibration") == 0 && i + 1 < argc)
            cal_path = argv[++i];
        else if (strcmp(argv[i], "--expert-mode") == 0 && i + 1 < argc)
            expert_mode = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
            nthreads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--quant-embed") == 0)
            quant_embed = true;
        else if (strcmp(argv[i], "--build-engram") == 0 && i + 1 < argc)
            engram_in = argv[++i];
        else if (strcmp(argv[i], "--engram-tensor") == 0 && i + 1 < argc)
            engram_tensor = argv[++i];
        else if (strcmp(argv[i], "--engram-heads") == 0 && i + 1 < argc)
            engram_heads = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--engram-dim") == 0 && i + 1 < argc)
            engram_dim = (uint32_t)atoi(argv[++i]);
    }

    hexrex_set_num_threads(nthreads);

    if (engram_in) {
        return build_engram_hxen(engram_in, out_path, engram_tensor, engram_heads, engram_dim);
    }

    if (!in_path || !out_path) {
        fprintf(stderr,
                "Usage:\n"
                "  %s --input <dir|model.safetensors.index.json|model.safetensors> --output <out.hxr>\n"
                "     [--config <config.json>] [--arch auto|lfm3|dflash2|qwen4]\n"
                "     [--mode hx4|w4a8|hx2|bf16|f16|f32] [--calibration file] [--expert-mode hx4|hx2|f32] "
                "[--quant-embed] [--threads N]\n"
                "  %s --build-engram <in.safetensors|in.f32> --output <out.hxen>\n"
                "     --engram-heads H --engram-dim D [--engram-tensor <name>] [--threads N]\n",
                argv[0], argv[0]);
        return 1;
    }

    /* 1. Discover input shard(s) and checkpoint directory */
    char resolved_in[1024];
    char ckpt_dir[1024];
    struct stat ist;
    if (stat(in_path, &ist) != 0) {
        perror("stat input");
        return 1;
    }
    if (S_ISDIR(ist.st_mode)) {
        snprintf(ckpt_dir, sizeof(ckpt_dir), "%s", in_path);
        snprintf(resolved_in, sizeof(resolved_in), "%s/model.safetensors.index.json", in_path);
        if (access(resolved_in, R_OK) != 0) {
            snprintf(resolved_in, sizeof(resolved_in), "%s/model.safetensors", in_path);
        }
    } else {
        snprintf(resolved_in, sizeof(resolved_in), "%s", in_path);
        dirname_of(in_path, ckpt_dir, sizeof(ckpt_dir));
    }

    st_shard_t *shards = (st_shard_t *)calloc(QUANT_MAX_SHARDS, sizeof(st_shard_t));
    if (!shards) return 1;
    uint32_t num_shards = 0u;
    size_t rlen = strlen(resolved_in);
    if (rlen >= 11u && strcmp(resolved_in + rlen - 11u, ".index.json") == 0) {
        if (parse_index_json_shards(resolved_in, ckpt_dir, shards, &num_shards) != 0) {
            fprintf(stderr, "[ERROR] Failed to parse safetensors index: %s\n", resolved_in);
            free(shards);
            return 1;
        }
        qsort(shards, num_shards, sizeof(st_shard_t), cmp_shard_path);
    } else {
        snprintf(shards[0].path, sizeof(shards[0].path), "%s", resolved_in);
        num_shards = 1u;
    }

    /* 2. Scan headers of all shards (WITHOUT mapping payloads yet!) */
    st_entry_t *entries = NULL;
    uint32_t num_entries = 0u, cap_entries = 0u;
    uint64_t total_in_bytes = 0u;
    for (uint32_t s = 0u; s < num_shards; ++s) {
        if (scan_shard_header(&shards[s], s, &entries, &num_entries, &cap_entries) != 0) {
            fprintf(stderr, "[ERROR] Failed to scan safetensors shard: %s\n", shards[s].path);
            free(entries);
            free(shards);
            return 1;
        }
        total_in_bytes += shards[s].file_size;
    }
    if (num_entries == 0u) {
        fprintf(stderr, "[ERROR] No tensors found in %s\n", resolved_in);
        free(entries);
        free(shards);
        return 1;
    }
    qsort(entries, num_entries, sizeof(st_entry_t), cmp_st_entry);

    bool arch_is_auto = (strcmp(arch_str, "auto") == 0);
    hxr_arch_t arch = HXR_ARCH_LFM3_1_7B;
    if (strcmp(arch_str, "dflash2") == 0)
        arch = HXR_ARCH_LFM3_DFLASH2;
    else if (strcmp(arch_str, "qwen4") == 0)
        arch = HXR_ARCH_QWEN4_35B_A3B;

    hxr_header_t hdr;
    init_header_for_arch(&hdr, arch);

    char auto_cfg[1200];
    const char *eff_cfg = cfg_path;
    if (!eff_cfg) {
        snprintf(auto_cfg, sizeof(auto_cfg), "%s/config.json", ckpt_dir);
        if (access(auto_cfg, R_OK) == 0) eff_cfg = auto_cfg;
    }
    if (eff_cfg) apply_config_json(eff_cfg, &hdr, &arch, arch_is_auto);

    /* 3. Detect per-expert 2D OR HF 3D fused Qwen3/4 MoE weights to pack into 4096B-aligned .experts.slabs! */
    int32_t *exp_map = (int32_t *)malloc((size_t)QUANT_MAX_LAYERS * QUANT_MAX_EXPERTS * 3u * sizeof(int32_t));
    if (!exp_map) {
        free(entries);
        free(shards);
        return 1;
    }
    for (size_t i = 0u; i < (size_t)QUANT_MAX_LAYERS * QUANT_MAX_EXPERTS * 3u; ++i) exp_map[i] = -1;
    uint32_t layer_max_e[QUANT_MAX_LAYERS];
    int32_t fused3d_gu[QUANT_MAX_LAYERS];
    int32_t fused3d_dn[QUANT_MAX_LAYERS];
    bool layer_is_fused3d[QUANT_MAX_LAYERS];
    uint32_t layer_moe_H[QUANT_MAX_LAYERS];
    uint32_t layer_moe_I[QUANT_MAX_LAYERS];
    bool layer_gu_trans[QUANT_MAX_LAYERS];
    bool layer_dn_trans[QUANT_MAX_LAYERS];
    memset(layer_max_e, 0, sizeof(layer_max_e));
    memset(layer_is_fused3d, 0, sizeof(layer_is_fused3d));
    memset(layer_moe_H, 0, sizeof(layer_moe_H));
    memset(layer_moe_I, 0, sizeof(layer_moe_I));
    memset(layer_gu_trans, 0, sizeof(layer_gu_trans));
    memset(layer_dn_trans, 0, sizeof(layer_dn_trans));
    for (uint32_t l = 0u; l < QUANT_MAX_LAYERS; ++l) {
        fused3d_gu[l] = -1;
        fused3d_dn[l] = -1;
    }
    uint32_t total_slabs = 0u;

    for (uint32_t i = 0u; i < num_entries; ++i) {
        uint32_t l = 0u, e = 0u, p = 0u;
        if (parse_qwen4_expert_name(entries[i].name, &l, &e, &p)) {
            exp_map[((size_t)l * QUANT_MAX_EXPERTS + e) * 3u + p] = (int32_t)i;
            if (e + 1u > layer_max_e[l]) layer_max_e[l] = e + 1u;
        } else if (entries[i].ndim == 3u && parse_qwen4_fused3d_name(entries[i].name, &l, &p)) {
            if (p == 0u)
                fused3d_gu[l] = (int32_t)i;
            else
                fused3d_dn[l] = (int32_t)i;
        }
    }
    for (uint32_t l = 0u; l < QUANT_MAX_LAYERS; ++l) {
        if (layer_max_e[l] > 0u) {
            bool complete = true;
            for (uint32_t e = 0u; e < layer_max_e[l]; ++e) {
                for (uint32_t p = 0u; p < 3u; ++p) {
                    if (exp_map[((size_t)l * QUANT_MAX_EXPERTS + e) * 3u + p] < 0) {
                        complete = false;
                        break;
                    }
                }
                if (!complete) break;
            }
            if (complete) {
                for (uint32_t e = 0u; e < layer_max_e[l]; ++e) {
                    for (uint32_t p = 0u; p < 3u; ++p) {
                        entries[exp_map[((size_t)l * QUANT_MAX_EXPERTS + e) * 3u + p]].consumed_by_slab = true;
                    }
                }
                total_slabs++;
                continue;
            }
            layer_max_e[l] = 0u;
        }

        if (fused3d_gu[l] >= 0 && fused3d_dn[l] >= 0) {
            const st_entry_t *gu = &entries[fused3d_gu[l]];
            const st_entry_t *dn = &entries[fused3d_dn[l]];
            const uint32_t E = gu->shape[0];
            if (E > 0u && E <= QUANT_MAX_EXPERTS && dn->shape[0] == E) {
                const uint32_t s1 = gu->shape[1], s2 = gu->shape[2];
                const uint32_t d1 = dn->shape[1], d2 = dn->shape[2];
                /* Candidate A: gu=[E, 2I, H]; Candidate B: gu=[E, H, 2I] */
                bool cand_a = ((s1 & 1u) == 0u) && ((d1 == s2 && d2 == s1 / 2u) || (d2 == s2 && d1 == s1 / 2u));
                bool cand_b = ((s2 & 1u) == 0u) && ((d1 == s1 && d2 == s2 / 2u) || (d2 == s1 && d1 == s2 / 2u));
                bool use_b = false;
                if (cand_a && cand_b) {
                    if (s1 != s2) {
                        use_b = (s1 == hdr.hidden_size && s2 != hdr.hidden_size);
                    } else {
                        /* Square gate_up (2*I == H): infer orientation from rectangular down_proj! */
                        use_b = (d1 == s1 / 2u && d2 == s1);
                    }
                } else if (cand_b) {
                    use_b = true;
                }
                if (cand_a || cand_b) {
                    uint32_t H = use_b ? s1 : s2;
                    uint32_t I = use_b ? (s2 / 2u) : (s1 / 2u);
                    bool dn_t = (d1 == I && d2 == H && !(d1 == H && d2 == I));
                    layer_max_e[l] = E;
                    layer_is_fused3d[l] = true;
                    layer_moe_H[l] = H;
                    layer_moe_I[l] = I;
                    layer_gu_trans[l] = use_b;
                    layer_dn_trans[l] = dn_t;
                    entries[fused3d_gu[l]].consumed_by_slab = true;
                    entries[fused3d_dn[l]].consumed_by_slab = true;
                    total_slabs++;
                }
            }
        }
    }

    if (total_slabs > 0u) {
        arch = HXR_ARCH_QWEN4_35B_A3B;
        hdr.arch = (uint32_t)arch;
    }

    if (strcmp(mode, "w4a8") == 0 && arch != HXR_ARCH_LFM3_1_7B) {
        fprintf(stderr, "W4A8 requires the LFM3-1.7B BF16 target.\n");
        free(exp_map);
        free(entries);
        free(shards);
        return 1;
    }
    if (cal_path && (strcmp(mode, "w4a8") != 0 || !load_calibration(cal_path))) {
        fprintf(stderr, "Invalid --calibration file or mode (requires w4a8).\n");
        free(calibration);
        free(exp_map);
        free(entries);
        free(shards);
        return 1;
    }
    if (strcmp(mode, "w4a8") == 0) hdr.version = HXR_VERSION_W4A8;
    /* 4. Build unified output tensor plan */
    uint32_t out_count = total_slabs;
    for (uint32_t i = 0u; i < num_entries; ++i) {
        if (!entries[i].consumed_by_slab) out_count++;
    }
    out_plan_t *plans = (out_plan_t *)calloc(out_count, sizeof(out_plan_t));
    hxr_tensor_desc_t *descs = (hxr_tensor_desc_t *)calloc(out_count, sizeof(hxr_tensor_desc_t));
    if (!plans || !descs) {
        free(plans);
        free(descs);
        free(exp_map);
        free(entries);
        free(shards);
        return 1;
    }

    uint64_t cur_off = align_up(sizeof(hxr_header_t) + (uint64_t)out_count * sizeof(hxr_tensor_desc_t), HXR_ALIGN);
    hdr.num_tensors = out_count;
    hdr.data_offset = cur_off;

    uint64_t total_params = 0u, q_params = 0u;
    uint32_t oi = 0u;
    const hxr_dtype_t exp_dt = parse_expert_dtype(expert_mode, mode);

    for (uint32_t i = 0u; i < num_entries; ++i) {
        if (entries[i].consumed_by_slab) continue;
        const st_entry_t *e = &entries[i];
        hxr_tensor_desc_t *d = &descs[oi];
        plans[oi].is_slab = false;
        plans[oi].entry_idx = i;
        snprintf(d->name, HXR_MAX_NAME, "%s", e->name);
        d->ndim = e->ndim;
        uint64_t nelem = 1u;
        for (uint32_t k = 0u; k < e->ndim; ++k) {
            d->shape[k] = e->shape[k];
            nelem *= e->shape[k];
        }
        total_params += nelem;
        hxr_dtype_t dt = target_dtype_for(e, mode, quant_embed);
        plans[oi].dtype = dt;
        d->dtype = (uint32_t)dt;
        d->nbytes = bytes_for_matrix(dt, e->shape[0], e->shape[1], nelem);
        if (dt == HXR_DTYPE_W4A8_V81 || dt == HXR_DTYPE_HX4_V81 || dt == HXR_DTYPE_HX2_V81) q_params += nelem;
        d->offset = cur_off;
        cur_off = align_up(cur_off + d->nbytes, HXR_ALIGN);
        oi++;
    }

    for (uint32_t l = 0u; l < QUANT_MAX_LAYERS; ++l) {
        if (layer_max_e[l] == 0u) continue;
        uint32_t w1_N, w1_K, w3_N, w3_K, w2_N, w2_K;
        if (layer_is_fused3d[l]) {
            w1_N = w3_N = layer_moe_I[l];
            w1_K = w3_K = layer_moe_H[l];
            w2_N = layer_moe_H[l];
            w2_K = layer_moe_I[l];
        } else {
            const st_entry_t *e0_w1 = &entries[exp_map[((size_t)l * QUANT_MAX_EXPERTS + 0u) * 3u + 0u]];
            const st_entry_t *e0_w3 = &entries[exp_map[((size_t)l * QUANT_MAX_EXPERTS + 0u) * 3u + 1u]];
            const st_entry_t *e0_w2 = &entries[exp_map[((size_t)l * QUANT_MAX_EXPERTS + 0u) * 3u + 2u]];
            w1_N = e0_w1->shape[0];
            w1_K = e0_w1->shape[1];
            w3_N = e0_w3->shape[0];
            w3_K = e0_w3->shape[1];
            w2_N = e0_w2->shape[0];
            w2_K = e0_w2->shape[1];
        }
        if (hdr.num_experts == 0u) hdr.num_experts = layer_max_e[l];
        if (hdr.moe_intermediate == 0u) hdr.moe_intermediate = w1_N;

        uint64_t n1 = (uint64_t)w1_N * w1_K;
        uint64_t n3 = (uint64_t)w3_N * w3_K;
        uint64_t n2 = (uint64_t)w2_N * w2_K;
        hxr_dtype_t dt = exp_dt;
        if ((dt == HXR_DTYPE_HX4_V81 || dt == HXR_DTYPE_HX2_V81) && ((w1_N & 31u) != 0u || (w1_K & 31u) != 0u)) {
            dt = HXR_DTYPE_F32;
        }
        uint64_t b1 = bytes_for_matrix(dt, w1_N, w1_K, n1);
        uint64_t b3 = bytes_for_matrix(dt, w3_N, w3_K, n3);
        uint64_t b2 = bytes_for_matrix(dt, w2_N, w2_K, n2);
        uint64_t slab_b = b1 + b3 + b2;

        hxr_tensor_desc_t *d = &descs[oi];
        snprintf(d->name, HXR_MAX_NAME, "model.layers.%u.mlp.experts.slabs", l);
        d->ndim = 2u;
        d->shape[0] = layer_max_e[l];
        d->shape[1] = 3u;
        d->dtype = (uint32_t)dt;
        d->offset = cur_off;
        d->nbytes = (uint64_t)layer_max_e[l] * slab_b;
        cur_off = align_up(cur_off + d->nbytes, HXR_ALIGN);

        plans[oi].is_slab = true;
        plans[oi].is_fused3d = layer_is_fused3d[l];
        plans[oi].layer_idx = l;
        plans[oi].num_experts = layer_max_e[l];
        if (layer_is_fused3d[l]) {
            plans[oi].gu_idx = (uint32_t)fused3d_gu[l];
            plans[oi].dn_idx = (uint32_t)fused3d_dn[l];
            plans[oi].moe_H = layer_moe_H[l];
            plans[oi].moe_I = layer_moe_I[l];
            plans[oi].gu_transposed = layer_gu_trans[l];
            plans[oi].dn_transposed = layer_dn_trans[l];
        }
        plans[oi].dtype = dt;
        plans[oi].w1_bytes = b1;
        plans[oi].w3_bytes = b3;
        plans[oi].w2_bytes = b2;
        total_params += (uint64_t)layer_max_e[l] * (n1 + n3 + n2);
        if (dt == HXR_DTYPE_HX4_V81 || dt == HXR_DTYPE_HX2_V81) q_params += (uint64_t)layer_max_e[l] * (n1 + n3 + n2);
        oi++;
    }
    hdr.total_bytes = cur_off;

    printf("[QUANT] Input: %s (%u shard(s), %.2f MiB, %u source tensors -> %u .hxr tensors, %u MoE slab layers)\n",
           resolved_in, num_shards, (double)total_in_bytes / 1048576.0, num_entries, out_count, total_slabs);
    printf("[QUANT] Arch:  %s | Mode: %s | ExpertMode: %s | Threads: %d\n", arch_str, mode,
           expert_mode ? expert_mode : mode, hexrex_get_num_threads());

    /* 5. Write .hxr header + descriptors + quantized payloads (streaming 1 shard mmap at a time!) */
    int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) {
        perror("open output");
        free(plans);
        free(descs);
        free(exp_map);
        free(entries);
        free(shards);
        return 1;
    }

    double t0 = hexrex_now_sec();
    static uint8_t zero_page[HXR_ALIGN];
    if (write_all(ofd, &hdr, sizeof(hdr)) != 0 ||
        write_all(ofd, descs, (size_t)out_count * sizeof(hxr_tensor_desc_t)) != 0) {
        perror("write header");
        close(ofd);
        return 1;
    }
    uint64_t file_pos = sizeof(hdr) + (uint64_t)out_count * sizeof(hxr_tensor_desc_t);
    if (file_pos < hdr.data_offset) {
        if (write_all(ofd, zero_page, (size_t)(hdr.data_offset - file_pos)) != 0) {
            perror("pad");
            close(ofd);
            return 1;
        }
        file_pos = hdr.data_offset;
    }

    shard_mapper_t sm;
    shard_mapper_init(&sm, shards, num_shards);
    uint8_t *work_buf = NULL;
    size_t work_cap = 0u;
    float *slice_f32 = NULL;
    size_t slice_cap = 0u;

    for (uint32_t i = 0u; i < out_count; ++i) {
        const out_plan_t *pl = &plans[i];
        const hxr_tensor_desc_t *d = &descs[i];
        if (d->nbytes == 0u) continue;

        if (!pl->is_slab) {
            const st_entry_t *e = &entries[pl->entry_idx];
            const uint8_t *src = shard_mapper_get(&sm, e);
            if (!src) {
                fprintf(stderr, "[ERROR] Failed to read tensor %s from shard\n", e->name);
                goto fail;
            }
            if (d->nbytes > work_cap) {
                free(work_buf);
                work_cap = (size_t)d->nbytes;
                if (posix_memalign((void **)&work_buf, 64u, work_cap) != 0) goto fail;
            }
            if (convert_tensor_payload(e, src, pl->dtype, work_buf) != 0) {
                fprintf(stderr, "[ERROR] Unsupported dtype %s for %s\n", e->dtype, e->name);
                goto fail;
            }
            if (write_all(ofd, work_buf, (size_t)d->nbytes) != 0) goto fail;
            file_pos += d->nbytes;
        } else if (pl->is_fused3d) {
            /* Stream-slice 3D HF fused gate_up_proj & down_proj one expert [w1 | w3 | w2] at a time! */
            uint64_t max_part = pl->w1_bytes;
            if (pl->w3_bytes > max_part) max_part = pl->w3_bytes;
            if (pl->w2_bytes > max_part) max_part = pl->w2_bytes;
            if (max_part > work_cap) {
                free(work_buf);
                work_cap = (size_t)max_part;
                if (posix_memalign((void **)&work_buf, 64u, work_cap) != 0) goto fail;
            }
            size_t need_elems = (size_t)pl->moe_I * pl->moe_H;
            if (need_elems > slice_cap) {
                free(slice_f32);
                slice_cap = need_elems;
                slice_f32 = (float *)malloc(slice_cap * sizeof(float));
                if (!slice_f32) goto fail;
            }
            const st_entry_t *gu = &entries[pl->gu_idx];
            const st_entry_t *dn = &entries[pl->dn_idx];
            st_entry_t syn_gu, syn_dn;
            memset(&syn_gu, 0, sizeof(syn_gu));
            memset(&syn_dn, 0, sizeof(syn_dn));
            snprintf(syn_gu.dtype, sizeof(syn_gu.dtype), "F32");
            syn_gu.ndim = 2u;
            syn_gu.shape[0] = pl->moe_I;
            syn_gu.shape[1] = pl->moe_H;
            snprintf(syn_dn.dtype, sizeof(syn_dn.dtype), "F32");
            syn_dn.ndim = 2u;
            syn_dn.shape[0] = pl->moe_H;
            syn_dn.shape[1] = pl->moe_I;

            for (uint32_t e_idx = 0u; e_idx < pl->num_experts; ++e_idx) {
                const uint8_t *gu_src = shard_mapper_get(&sm, gu);
                if (!gu_src) goto fail;
                if (extract_3d_slice_to_f32(gu, gu_src, e_idx, 0u, pl->moe_I, pl->moe_H, pl->gu_transposed,
                                            slice_f32) != 0 ||
                    convert_tensor_payload(&syn_gu, slice_f32, pl->dtype, work_buf) != 0 ||
                    write_all(ofd, work_buf, (size_t)pl->w1_bytes) != 0)
                    goto fail;
                file_pos += pl->w1_bytes;

                if (extract_3d_slice_to_f32(gu, gu_src, e_idx, pl->moe_I, pl->moe_I, pl->moe_H, pl->gu_transposed,
                                            slice_f32) != 0 ||
                    convert_tensor_payload(&syn_gu, slice_f32, pl->dtype, work_buf) != 0 ||
                    write_all(ofd, work_buf, (size_t)pl->w3_bytes) != 0)
                    goto fail;
                file_pos += pl->w3_bytes;

                const uint8_t *dn_src = shard_mapper_get(&sm, dn);
                if (!dn_src) goto fail;
                if (extract_3d_slice_to_f32(dn, dn_src, e_idx, 0u, pl->moe_H, pl->moe_I, pl->dn_transposed,
                                            slice_f32) != 0 ||
                    convert_tensor_payload(&syn_dn, slice_f32, pl->dtype, work_buf) != 0 ||
                    write_all(ofd, work_buf, (size_t)pl->w2_bytes) != 0)
                    goto fail;
                file_pos += pl->w2_bytes;
            }
        } else {
            /* Stream-pack one expert [w1 | w3 | w2] at a time into the contiguous layer slab! */
            uint64_t max_part = pl->w1_bytes;
            if (pl->w3_bytes > max_part) max_part = pl->w3_bytes;
            if (pl->w2_bytes > max_part) max_part = pl->w2_bytes;
            if (max_part > work_cap) {
                free(work_buf);
                work_cap = (size_t)max_part;
                if (posix_memalign((void **)&work_buf, 64u, work_cap) != 0) goto fail;
            }
            const uint64_t pbytes[3] = {pl->w1_bytes, pl->w3_bytes, pl->w2_bytes};
            for (uint32_t e_idx = 0u; e_idx < pl->num_experts; ++e_idx) {
                for (uint32_t p = 0u; p < 3u; ++p) {
                    int32_t ei = exp_map[((size_t)pl->layer_idx * QUANT_MAX_EXPERTS + e_idx) * 3u + p];
                    const st_entry_t *e = &entries[ei];
                    const uint8_t *src = shard_mapper_get(&sm, e);
                    if (!src || convert_tensor_payload(e, src, pl->dtype, work_buf) != 0) goto fail;
                    if (write_all(ofd, work_buf, (size_t)pbytes[p]) != 0) goto fail;
                    file_pos += pbytes[p];
                }
            }
        }

        uint64_t next_off = align_up(file_pos, HXR_ALIGN);
        if (next_off > file_pos) {
            if (write_all(ofd, zero_page, (size_t)(next_off - file_pos)) != 0) goto fail;
            file_pos = next_off;
        }
    }

    double elapsed = hexrex_now_sec() - t0;
    shard_mapper_close(&sm);
    close(ofd);
    free(calibration);
    free(slice_f32);
    free(work_buf);
    free(plans);
    free(descs);
    free(exp_map);
    free(entries);
    free(shards);

    printf("[QUANT] Wrote %s: %.2f MiB (%.2f bpw avg | %llu / %llu params quantized) in %.2f s\n", out_path,
           (double)hdr.total_bytes / 1048576.0,
           (double)hdr.total_bytes * 8.0 / (double)(total_params ? total_params : 1), (unsigned long long)q_params,
           (unsigned long long)total_params, elapsed);
    printf("[QUANT] Peak RSS (VmHWM): %.2f MiB\n", hexrex_get_peak_rss_bytes() / 1048576.0);
    return 0;

fail:
    shard_mapper_close(&sm);
    close(ofd);
    free(calibration);
    free(slice_f32);
    free(work_buf);
    free(plans);
    free(descs);
    free(exp_map);
    free(entries);
    free(shards);
    return 1;
}
