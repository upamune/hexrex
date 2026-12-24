#ifndef HEXREX_W4A8_REF_H
#define HEXREX_W4A8_REF_H
#include <math.h>
#include "hexrex_w4a8.h"

/* Scalar reference for the paired HMX readout, also used in loopback.
 * Discard the low four product bits before subtracting the zero point. */
static inline int hexrex_w4a8_ref(const float *x, const hexrex_w4a8_t *w, float *out, uint32_t m, uint32_t n,
                                  uint32_t k) {
    if (!x || !w || !out || !m || !w4a8_bytes(n, k)) return HEXREX_ERR_INVALID;
    const uint32_t ng = k / W4A8_GROUP;
    for (uint32_t r = 0; r < m; r++) {
        for (uint32_t g = 0; g < ng; g++) {
            const float *src = x + (size_t)r * k + g * W4A8_GROUP;
            float peak = 0;
            for (uint32_t i = 0; i < W4A8_GROUP; i++) peak = fmaxf(peak, fabsf(src[i]));
            const float inv = peak > 1e-20f ? 127.f / peak : 0.f;
            int a[W4A8_GROUP];
            for (uint32_t i = 0; i < W4A8_GROUP; i++) {
                float u = fminf(127.f, fmaxf(-127.f, src[i] * inv));
                a[i] = 128 + (int)(u + copysignf(.5f, u));
            }
            for (uint32_t t = 0; t < n / 32; t++) {
                const hexrex_w4a8_t *p = w + t * ng + g;
                int acc[32] = {0};
                for (uint32_t i = 0; i < W4A8_GROUP; i++)
                    for (uint32_t c = 0; c < 32; c++) acc[c] += w4a8_weight(p, c, i) * a[i];
                for (uint32_t c = 0; c < 32; c++) {
                    int v = (acc[c] >> 4) - p->correction[c];
                    float *y = out + (size_t)r * n + t * 32 + c;
                    float scale = inv == 0 ? 0 : peak * (16.f / 127.f) * p->scale[c];
                    *y = (g ? *y : 0) + v * scale;
                }
            }
        }
    }
    return HEXREX_OK;
}
#endif
