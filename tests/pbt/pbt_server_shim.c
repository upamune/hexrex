/*
 * pbt_server_shim.c — Exposes host/hexrex_server.c's exact internal JSON & LFM3
 * structured-response parsers into a shared library for Hypothesis + ASan/UBSan PBT!
 */
#define main hexrex_server_unused_main
#include "../../host/hexrex_server.c"
#undef main

#include <setjmp.h>
#include <sys/time.h>

static sigjmp_buf g_watchdog_jmp;
static volatile sig_atomic_t g_watchdog_armed = 0;

static void pbt_watchdog_handler(int sig) {
    (void)sig;
    if (g_watchdog_armed) {
        g_watchdog_armed = 0;
        siglongjmp(g_watchdog_jmp, 1);
    }
}

static void pbt_arm_watchdog_ms(int ms) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = pbt_watchdog_handler;
    sigaction(SIGALRM, &sa, NULL);
    struct itimerval it;
    memset(&it, 0, sizeof(it));
    it.it_value.tv_usec = ms * 1000;
    g_watchdog_armed = 1;
    setitimer(ITIMER_REAL, &it, NULL);
}

static void pbt_disarm_watchdog(void) {
    g_watchdog_armed = 0;
    struct itimerval it;
    memset(&it, 0, sizeof(it));
    setitimer(ITIMER_REAL, &it, NULL);
}

int hexrex_pbt_parse_chat(const char *body, char *out_prompt, size_t cap, int *out_max_tokens, int *out_stream) {
    if (sigsetjmp(g_watchdog_jmp, 1) != 0) {
        return -99; /* C-level infinite loop caught! */
    }
    pbt_arm_watchdog_ms(100);
    sbuf_t sb;
    sb_init(&sb, 512);
    bool st = false;
    int mt = 0;
    int rc = parse_chat_request(body, &sb, &mt, &st);
    pbt_disarm_watchdog();
    if (out_max_tokens) *out_max_tokens = mt;
    if (out_stream) *out_stream = st ? 1 : 0;
    if (out_prompt && cap > 0) {
        size_t n = (sb.len < cap - 1) ? sb.len : (cap - 1);
        if (sb.data && n > 0) memcpy(out_prompt, sb.data, n);
        out_prompt[n] = '\0';
    }
    sb_free(&sb);
    return rc;
}

int hexrex_pbt_extract_structured(const char *raw_text, char *out_reasoning, size_t r_cap, char *out_content,
                                  size_t c_cap, char *out_tools, size_t t_cap) {
    sbuf_t r, c, t;
    sb_init(&r, 256);
    sb_init(&c, 256);
    sb_init(&t, 256);
    int n_tc = 0;
    extract_lfm3_structured_response(raw_text, &r, &c, &t, &n_tc);

    if (out_reasoning && r_cap > 0) {
        size_t n = (r.len < r_cap - 1) ? r.len : (r_cap - 1);
        if (r.data && n > 0) memcpy(out_reasoning, r.data, n);
        out_reasoning[n] = '\0';
    }
    if (out_content && c_cap > 0) {
        size_t n = (c.len < c_cap - 1) ? c.len : (c_cap - 1);
        if (c.data && n > 0) memcpy(out_content, c.data, n);
        out_content[n] = '\0';
    }
    if (out_tools && t_cap > 0) {
        size_t n = (t.len < t_cap - 1) ? t.len : (t_cap - 1);
        if (t.data && n > 0) memcpy(out_tools, t.data, n);
        out_tools[n] = '\0';
    }
    sb_free(&r);
    sb_free(&c);
    sb_free(&t);
    return n_tc;
}

uint16_t hexrex_pbt_f32_to_bf16(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } v = {.u = bits};
    return hexrex_f32_to_bf16(v.f);
}

uint32_t hexrex_pbt_bf16_to_f32(uint16_t b) {
    union {
        uint32_t u;
        float f;
    } v = {.f = hexrex_bf16_to_f32(b)};
    return v.u;
}

uint16_t hexrex_pbt_f32_to_fp16(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } v = {.u = bits};
    return hexrex_f32_to_fp16(v.f);
}

uint32_t hexrex_pbt_fp16_to_f32(uint16_t h) {
    union {
        uint32_t u;
        float f;
    } v = {.f = hexrex_fp16_to_f32(h)};
    return v.u;
}

uint32_t hexrex_pbt_hxr_hdr_size(void) {
    return (uint32_t)sizeof(hxr_header_t);
}
uint32_t hexrex_pbt_hxr_desc_size(void) {
    return (uint32_t)sizeof(hxr_tensor_desc_t);
}
