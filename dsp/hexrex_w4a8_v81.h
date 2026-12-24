#ifndef HEXREX_W4A8_V81_H
#define HEXREX_W4A8_V81_H

#include "../include/hexrex_w4a8.h"

/* A byte in the high lane of each activation pair, low lane zero.
 * The paired readout shifts out the zero byte. With the additional
 * shift by 4, even 256 * 255 * -8 fits signed 16 bits. */
static inline void w4_dot(const void *a, const void *w, void *out, const void *bias) {
    __asm__ __volatile__("{ mxclracc }\n"
                         "{ activation.ub = mxmem(%0,%1):deep\n"
                         "  weight.n = mxmem(%2,%3) }\n"
                         "{ bias = mxmem2(%6) }\n"
                         "{ cvt.uh = acc(%7):2x1 }\n"
                         "{ mxmem(%4,%5)=cvt }\n" ::"r"(a),
                         "r"(0x387cu), "r"(w), "r"(4095u), "r"(out), "r"(0u), "r"(bias), "r"(2u)
                         : "memory");
}

enum { W4_MAX_GROUPS = 40, W4_PANEL = 96, W4_ACT_BYTES = 32 * W4A8_GROUP * 2 };
_Static_assert(4u * W4_PANEL * sizeof(hexrex_w4a8_t) <= 2u * VTCM_SIZE_WGT_SLOT, "W4A8 weights");
_Static_assert(4u * W4_PANEL * 2048u <= VTCM_SIZE_OUT, "W4A8 output");
_Static_assert(2u * W4_MAX_GROUPS * W4_ACT_BYTES <= VTCM_SIZE_ACT, "W4A8 inputs");

_Static_assert(4u * W4_PANEL * 2048u + 2u * 32u * W4_MAX_GROUPS * sizeof(HVX_Vector) <= VTCM_SIZE_OUT, "W4A8 scales");
typedef struct {
    const float *x;
    float *y;
    uint8_t *act;

    uint32_t groups, rows, n;
    HVX_Vector *scales;
} w4_job_t;

static void w4_pack(uint32_t start, uint32_t end, void *arg) {
    w4_job_t *j = arg;
    for (uint32_t g = start; g < end; g++) {
        float scales[32];
        hexrex_pack_act_f32_to_u16_vtcm(j->act + g * W4_ACT_BYTES, j->x + g * W4A8_GROUP, j->rows, W4A8_GROUP,
                                        j->groups * W4A8_GROUP, scales);
        /* Broadcast once per input row instead of once per output tile. */
        for (uint32_t m = 0; m < ((j->rows + 1u) & ~1u); m++)
            j->scales[m * j->groups + g] = hexrex_hvx_splat_f32(scales[m] * 16.f);
    }
}

/* Each worker owns a pair of rows for one output tile. Reduce groups in
 * increasing K order for both sequential and speculative decoding. */
static inline void w4_finish(w4_job_t *j, const hexrex_w4a8_t *weights, const uint8_t *out, uint32_t col,
                             uint32_t start, uint32_t end) {
    const uint32_t pairs = (j->rows + 1u) / 2u;
    typedef HVX_Vector unaligned_vec __attribute__((aligned(1)));
    for (uint32_t t = start; t < end; t++) {
        uint32_t nt = t / pairs, pair = t % pairs, m = pair * 2;
        HVX_Vector sum0 = Q6_V_vzero(), sum1 = Q6_V_vzero();
#pragma clang loop unroll_count(2)
        for (uint32_t g = 0; g < j->groups; g++) {
            const uint32_t id = nt * j->groups + g;
            const hexrex_w4a8_t *w = weights + id;
            HVX_VectorPair y = Q6_Ww_vsxt_Vh(((const HVX_Vector *)(out + id * 2048u))[pair]);
            HVX_Vector off = *(const HVX_Vector *)w->correction;
            HVX_Vector scale = *(const HVX_Vector *)w->scale;
            HVX_Vector x0 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_lo_W(y), off));
            HVX_Vector x1 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_hi_W(y), off));
            HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(scale, j->scales[m * j->groups + g]);
            HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(scale, j->scales[(m + 1) * j->groups + g]);
            sum0 = Q6_Vsf_vadd_VsfVsf(sum0, Q6_Vsf_vmpy_VsfVsf(x0, s0));
            sum1 = Q6_Vsf_vadd_VsfVsf(sum1, Q6_Vsf_vmpy_VsfVsf(x1, s1));
        }
        float *dst = j->y + (size_t)m * j->n + (col + nt) * 32;
        *(unaligned_vec *)dst = sum0;
        if (m + 1 < j->rows) *(unaligned_vec *)(dst + j->n) = sum1;
    }
}

/* DMA panel i+1, multiply i on HMX, reduce i-1 on HVX. Weights stay
 * resident through reduction for the per-channel scales and offsets.
 * Two row tiles share the same DMA, including the 34-row verifier. */
typedef struct {
    w4_job_t tile[2];
    const hexrex_w4a8_t *src;
    uint8_t *bank, *out;
    void *bias;
    uint32_t blocks, threads;
    int reuse;
    atomic_uint ready, done[HEXREX_DSP_MAX_WORKERS];
    atomic_int error;
} w4_pipeline_t;

static void w4_run(uint32_t lane, uint32_t end, void *arg) {
    (void)end;
    w4_pipeline_t *p = arg;
    uint32_t ng = p->tile->groups, tiles = p->tile->n / 32u, width = W4_PANEL / ng;
    uint32_t bytes = ng * sizeof(hexrex_w4a8_t), stride = width * bytes;

    const uint32_t workers = p->threads > 1u ? p->threads - 1u : 1u, id = lane ? lane - 1u : 0u;
    const int worker = lane || p->threads == 1;
    /* Distribute DMA across HVX contexts. In iteration i, announce
     * weights i, issue i+1 and reduce i-1 while HMX multiplies i.
     * Only reuse a weight bank after all readers have moved on. */
    const uint32_t blocks = (tiles + width - 1u) / width;
    const uint32_t lo = width * ng * id / workers, hi = width * ng * (id + 1u) / workers;
    fold8_dma_slot_t slots[2];
    if (worker && lo < ng * tiles) {
        const uint32_t stop = hi < ng * tiles ? hi : ng * tiles;
        fold8_submit(slots, NULL, p->bank + lo * sizeof(*p->src), (const uint8_t *)(p->src + lo),
                     (stop - lo) * sizeof(*p->src));
    }
    if (!p->reuse)
        for (uint32_t t = 0; t < p->blocks; t++) {
            w4_job_t *j = p->tile + t;
            w4_pack(ng * lane / p->threads, ng * (lane + 1u) / p->threads, j);
        }
    for (uint32_t i = 0; i <= blocks; i++) {
        if (i < blocks) {
            uint32_t col = i * width, left = tiles - col, count = left < width ? left : width;
            if (worker) {
                if (lo < count * ng && !fold8_ready(slots + (i & 1u))) atomic_store(&p->error, HEXREX_ERR_IO);
                if (left > width && (left - width) * ng > lo) {
                    uint32_t rem = (left - width) * ng, limit = rem < hi ? rem : hi;
                    fold8_submit(slots + ((i + 1u) & 1u), NULL,
                                 p->bank + ((i + 1u) & 3u) * stride + lo * sizeof(*p->src),
                                 (const uint8_t *)(p->src + (col + width) * ng + lo), (limit - lo) * sizeof(*p->src));
                }
                atomic_store_explicit(p->done + id, i + 1u, memory_order_release);
            }
            if (!lane) {
                for (uint32_t l = 0; l < workers; l++)
                    while (atomic_load_explicit(p->done + l, memory_order_acquire) <= i) {}
                const hexrex_w4a8_t *w = (const hexrex_w4a8_t *)(p->bank + (i & 3u) * stride);
                uint8_t *out = p->out + (i & 1u) * 2u * W4_PANEL * 2048u;
                if (!atomic_load(&p->error))
                    for (uint32_t t = 0; t < p->blocks; t++) {
                        for (uint32_t c = 0; c < count; c++)
                            for (uint32_t g = 0; g < ng; g++) {
                                uint32_t index = c * ng + g;
                                w4_dot(p->tile[t].act + g * W4_ACT_BYTES, w[index].qs,
                                       out + (t * W4_PANEL + index) * 2048u, p->bias);
                            }
                    }
                atomic_store_explicit(&p->ready, i + 1u, memory_order_release);
            }
        }
        if (worker && i) {
            uint32_t col = (i - 1u) * width, left = tiles - col, count = left < width ? left : width;
            const hexrex_w4a8_t *w = (const hexrex_w4a8_t *)(p->bank + ((i - 1u) & 3u) * stride);
            uint8_t *out = p->out + ((i - 1u) & 1u) * 2u * W4_PANEL * 2048u;
            if (!atomic_load(&p->error))
                for (uint32_t t = 0; t < p->blocks; t++) {
                    uint32_t tasks = count * ((p->tile[t].rows + 1u) / 2u);
                    w4_finish(p->tile + t, w, out + t * W4_PANEL * 2048u, col, tasks * id / workers,
                              tasks * (id + 1u) / workers);
                }
        }
        if (lane && i < blocks)
            while (atomic_load_explicit(&p->ready, memory_order_acquire) <= i) {}
    }
    if (worker) (void)Q6_R_dmwait();
}

int hexrex_v81_w4a8(const hexrex_vtcm_t *v, const float *x, const hexrex_w4a8_t *w, float *y, uint32_t m, uint32_t n,
                    uint32_t k, int reuse) {
    if (!x || !w || !y || !m || !w4a8_bytes(n, k) || k > W4_MAX_GROUPS * W4A8_GROUP) return HEXREX_ERR_INVALID;
    if (!g_hmx_enabled || !v || !v->base || v->size < VTCM_OFF_STATE) return HEXREX_ERR_UNSUPP;
    void *bias = hexrex_vtcm_bias_ptr(v);
    hexrex_hmx_init_w8a16_bias(bias, 0x3000);
    const uint32_t ng = k / W4A8_GROUP;
    for (uint32_t r = 0; r < m; r += 64u) {
        w4_pipeline_t p = {.bias = bias,
                           .reuse = reuse,
                           .bank = hexrex_vtcm_wgt_a(v),
                           .out = hexrex_vtcm_out_ptr(v),
                           .src = w,
                           .blocks = m - r <= 32u ? 1u : 2u,
                           .threads = g_active_hvx_pool ? g_active_hvx_pool->active_workers + 1u : 1u};
        for (uint32_t t = 0; t < p.blocks; t++) {
            uint32_t row = r + 32u * t;
            w4_job_t *j = p.tile + t;
            j->x = x + (size_t)row * k;
            j->y = y + (size_t)row * n;
            j->rows = m - row < 32u ? m - row : 32u;
            j->groups = ng;
            j->n = n;
            j->act = hexrex_vtcm_act_ptr(v) + t * ng * W4_ACT_BYTES;
            j->scales = (HVX_Vector *)(p.out + 4u * W4_PANEL * 2048u) + t * ng * 32u;
        }
        hexrex_dsp_pool_parallel_for(g_active_hvx_pool, p.threads, 1u, w4_run, &p);
        if (p.error) return p.error;
    }
    return HEXREX_OK;
}
#endif
