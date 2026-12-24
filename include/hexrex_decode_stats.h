/* Worker-side timing for generated answer IDs, independent of HTTP buffering. */
#ifndef HEXREX_DECODE_STATS_H
#define HEXREX_DECODE_STATS_H

#include <stdbool.h>
#include <stdint.h>

#define HEXREX_ANSWER_WINDOW 32u

typedef struct {
    uint32_t tokens;
    double first, start[HEXREX_ANSWER_WINDOW], slowest;
    bool thinking;
} hexrex_answer_clock_t;

typedef struct {
    uint32_t tokens;
    double rate, tail_rate, min_rate;
} hexrex_answer_stats_t;

/* The first completion token came from prefill. It sets the initial
 * reasoning state but never contributes to the decode numerator. A
 * speculative step is indivisible, so charge its entire time even if a
 * window or the </think> boundary cuts through it. */
static inline void hexrex_answer_step(hexrex_answer_clock_t *c, const int32_t *ids, uint32_t n, int32_t open,
                                      int32_t close, double begin, double end) {
    for (uint32_t i = 0; i < n; ++i) {
        if (ids[i] == open || ids[i] == close) {
            c->thinking = ids[i] == open;
        } else if (!c->thinking) {
            if (!c->tokens) c->first = begin;
            c->start[c->tokens++ % HEXREX_ANSWER_WINDOW] = begin;
            if (c->tokens >= HEXREX_ANSWER_WINDOW) {
                double elapsed = end - c->start[c->tokens % HEXREX_ANSWER_WINDOW];
                if (elapsed > c->slowest) c->slowest = elapsed;
            }
        }
    }
}

static inline hexrex_answer_stats_t hexrex_answer_finish(const hexrex_answer_clock_t *c, double end) {
    hexrex_answer_stats_t result = {.tokens = c->tokens};
    if (c->tokens && end > c->first) result.rate = c->tokens / (end - c->first);
    /* Include the final EOS check and cache flush without counting EOS.
     * For shorter replies the only measured window is the whole body. */
    result.tail_rate = result.min_rate = result.rate;
    if (c->tokens >= HEXREX_ANSWER_WINDOW) {
        double tail = end - c->start[c->tokens % HEXREX_ANSWER_WINDOW];
        double slowest = tail > c->slowest ? tail : c->slowest;
        if (tail > 0.0) result.tail_rate = HEXREX_ANSWER_WINDOW / tail;
        if (slowest > 0.0) result.min_rate = HEXREX_ANSWER_WINDOW / slowest;
    }
    return result;
}
#endif
