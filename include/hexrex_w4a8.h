#ifndef HEXREX_W4A8_H
#define HEXREX_W4A8_H
#include "hexrex_types.h"

/* One 32-channel block of 256 inputs. Four consecutive nibbles in each
 * half of a word serve the same output channel. Blocks are ordered by
 * output tile then K group. HMX consumes qs directly with weight.n. */
#define W4A8_GROUP 256u
typedef struct {
    uint8_t qs[W4A8_GROUP * 16u];
    float scale[32];
    int32_t correction[32]; /* 128 * sum(qw) / 16, in readout units */
} hexrex_w4a8_t;
_Static_assert(sizeof(hexrex_w4a8_t) == 4352, "HMX panel stride");

static inline uint32_t w4a8_offset(uint32_t n, uint32_t k) {
    return (k / 8u) * 128u + 4u * n + (k & 3u);
}
static inline int w4a8_weight(const hexrex_w4a8_t *p, uint32_t n, uint32_t k) {
    unsigned nibble = (p->qs[w4a8_offset(n, k)] >> (k & 4u)) & 15u;
    return (int)(nibble ^ 8u) - 8;
}
static inline uint64_t w4a8_bytes(uint32_t n, uint32_t k) {
    if (!n || !k || (n & 31u) || (k % W4A8_GROUP)) return 0;
    return (uint64_t)(n / 32u) * (k / W4A8_GROUP) * sizeof(hexrex_w4a8_t);
}
#endif
