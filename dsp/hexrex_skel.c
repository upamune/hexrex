/*
 * hexrex_skel.c — Bare-metal Hexagon v81 CDSP FastRPC Skeleton (libhexrex_dsp_skel.so)
 * for Samsung Galaxy Z Fold8 Ultra (Snapdragon 8 Elite Gen 5, Hexagon v81).
 *
 * Runs inside an Unsigned PD on unrooted Android via libcdsprpc.so:
 *   - Votes DCVS Turbo+ / TURBO_L5 clocks via HAP_power_set()
 *   - Acquires 8 MiB VTCM via HAP_compute_res_acquire()
 *   - Locks Hexagon v81 HMX via weak HAP CRM APIs (lock4 / lock3 / lock / lock2;
 *     zero strong qurt_hmx_lock/unlock UND symbols for SM8850 CDSP ROM compatibility)
 *   - Executes Phase 0..3 HMX + HVX-128B kernels directly inside VTCM
 *   - Runs a persistent low-latency consumer over the lock-free C11 SPSC ring
 *     buffer in shared DMA-BUF (with explicit qurt_mem_cache_clean SMMU sync)
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdatomic.h>

#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "HAP_power.h"
#include "HAP_compute_res.h"
#include "HAP_vtcm_mgr.h"
#include "HAP_mem.h"
#include "qurt.h"
#include "qurt_hvx.h"
#include "qurt_cycles.h"
#include "qurt_memory.h"
#include "qurt_timer.h"

#include "hexrex_dsp.h"
#include "../include/hexrex_types.h"
#include "../include/hexrex_dsp_abi.h"
#include "../include/hexrex_ring.h"
#include "hexrex_vtcm.h"
#include "hexrex_hmx_v81.h"
#include "hexrex_hvx_v81.h"
#include "hexrex_dsp_pool.h"

extern void hexrex_v81_set_active_pool(hexrex_dsp_pool_t *pool);
extern void hexrex_v81_set_hmx_active(int active);
extern int hexrex_v81_ffn_hx4(const hexrex_vtcm_t *vtcm, const float *x, const void *gate, const void *up,
                              const void *down, float *out, uint32_t rows, uint32_t width);

extern int hexrex_v81_matmul_fp16_hmx(const hexrex_vtcm_t *vtcm, const uint16_t *a_fp16, const uint16_t *b_kn_fp16,
                                      uint16_t *c_fp16, uint32_t M, uint32_t N, uint32_t K);

extern int hexrex_v81_matmul_hx4_hmx(const hexrex_vtcm_t *vtcm, const uint16_t *a_fp16, const hx4_v81_tile_t *w_hx4,
                                     float *c_fp32, uint32_t M, uint32_t N, uint32_t K);

extern int hexrex_v81_matmul_hx4_f32_hmx(const hexrex_vtcm_t *vtcm, const float *a_f32, const hx4_v81_tile_t *w_hx4,
                                         float *c_fp32, uint32_t M, uint32_t N, uint32_t K);

#include "../include/hexrex_w4a8.h"
extern int hexrex_v81_w4a8(const hexrex_vtcm_t *, const float *, const hexrex_w4a8_t *, float *, uint32_t, uint32_t,
                           uint32_t, int);
extern int hexrex_v81_matmul_hx4_w8a8_hmx(const hexrex_vtcm_t *vtcm, const float *a_f32, const hx4_v81_tile_t *w_hx4,
                                          float *c_fp32, uint32_t M, uint32_t N, uint32_t K);

extern int hexrex_v81_matmul_hx2_f32_hmx(const hexrex_vtcm_t *vtcm, const float *a_f32, const hx2_v81_tile_t *w_hx2,
                                         float *c_fp32, uint32_t M, uint32_t N, uint32_t K);

extern int hexrex_v81_linear_f16_f32_hvx(const float *x_f32, const uint16_t *w_f16, float *y_f32, uint32_t M,
                                         uint32_t N, uint32_t K);

extern int hexrex_v81_linear_f16_f32_hmx(const hexrex_vtcm_t *vtcm, const float *x_f32, const uint16_t *w_f16,
                                         float *y_f32, uint32_t M, uint32_t N, uint32_t K);

extern int hexrex_v81_linear_f32_f32_hvx(const float *x_f32, const float *w_f32, float *y_f32, uint32_t M, uint32_t N,
                                         uint32_t K);

extern int hexrex_v81_moe_vtcm_fused_expert(const hexrex_vtcm_t *vtcm, const float *x_in_f32,
                                            const hx4_v81_tile_t *w_gate_hx4, const hx4_v81_tile_t *w_up_hx4,
                                            const hx4_v81_tile_t *w_down_hx4, float router_weight,
                                            float *y_accum_vtcm_f32, uint32_t H, uint32_t I);

extern int hexrex_v81_moe_vtcm_fused_expert_hx2(const hexrex_vtcm_t *vtcm, const float *x_in_f32,
                                                const hx2_v81_tile_t *w_gate_hx2, const hx2_v81_tile_t *w_up_hx2,
                                                const hx2_v81_tile_t *w_down_hx2, float router_weight,
                                                float *y_accum_f32, uint32_t H, uint32_t I);

extern int hexrex_v81_moe_vtcm_fused_expert_f32(const hexrex_vtcm_t *vtcm, const float *x_in_f32,
                                                const float *w_gate_f32, const float *w_up_f32, const float *w_down_f32,
                                                float router_weight, float *y_accum_f32, uint32_t H, uint32_t I);

extern int hexrex_v81_gdn_hmx_chunk32(const hexrex_vtcm_t *vtcm, const uint16_t *q_fp16, const uint16_t *k_fp16,
                                      const uint16_t *v_fp16, const float *decay_g, const float *beta, float *state_f32,
                                      float *out_f32);

extern int hexrex_v81_gqa_attn_hvx(const hexrex_vtcm_t *vtcm, const hexrex_gqa_desc_t *desc, const uint8_t *w_base,
                                   uint8_t *a_base, uint32_t M, uint32_t cur_pos, uint32_t pos0, uint32_t flags);

extern int hexrex_v81_gdn_step_hvx_vtcm(const hexrex_vtcm_t *vtcm, const hexrex_gdn_desc_t *desc, const uint8_t *w_base,
                                        uint8_t *a_base, uint32_t M);

extern int hexrex_v81_mhc_hvx(uint32_t mode, uint32_t M, uint32_t S, uint32_t H, float *streams, const float *coeffs,
                              float *out_or_y, float *tmp);

extern int hexrex_v81_engram_gate_hvx(const float *norm_all, const float *k_all, const float *v_all, float *u_all,
                                      uint32_t M, uint32_t H, float inv_sqH);

extern int hexrex_v81_moe_batch_hmx(const hexrex_vtcm_t *vtcm, const hexrex_moe_batch_desc_t *desc,
                                    const uint8_t *w_base, uint8_t *a_base, uint32_t flags);

extern int hexrex_v81_lm_head_topk_hvx(const hexrex_vtcm_t *vtcm, const float *x_f32, const void *w_ptr, void *c_out,
                                       void *d_out, uint32_t M, uint32_t V, uint32_t K, uint32_t k_top, uint32_t flags);

typedef struct {
    void *power_ctx;
    hexrex_vtcm_t vtcm;
    int hmx_available;
    int turbo_voted;
    uint32_t preempt_cap;
    uint32_t vtcm_total;
    uint32_t vtcm_avail;
    uint32_t max_hw_threads;
    hexrex_dsp_pool_t hvx_pool;
    _Atomic uint32_t pool_in_use;
} hexrex_skel_ctx_t;

typedef struct {
    int hvx_locked;
    int hmx_mode; /* 0=unlocked, 2=HAP lock, 3=HAP lock3, 4=HAP lock4, 5=HAP lock2 */
    unsigned int *hmx_busy;
    compute_res_hmx_mutex_t hmx_mutex;
} skel_coproc_guard_t;

static inline void skel_hmx_cs_enter(skel_coproc_guard_t *g) {
    if (g->hmx_mode == 4 && g->hmx_busy) {
        *(volatile unsigned int *)g->hmx_busy = 1u;
        __asm__ __volatile__("" ::: "memory");
    } else if (g->hmx_mode == 3 && g->hmx_mutex.lock) {
        g->hmx_mutex.lock(g->hmx_mutex.mutex);
    }
}

static inline void skel_hmx_cs_exit(skel_coproc_guard_t *g) {
    if (g->hmx_mode == 4 && g->hmx_busy) {
        __asm__ __volatile__("" ::: "memory");
        *(volatile unsigned int *)g->hmx_busy = 0u;
    } else if (g->hmx_mode == 3 && g->hmx_mutex.unlock) {
        g->hmx_mutex.unlock(g->hmx_mutex.mutex);
    }
}

/*
 * FastRPC dispatches each RPC on an arbitrary QuRT thread, and both HVX-128B
 * (qurt_hvx_lock) and HMX (HAP_compute_res_hmx_lock4/3/2/1) are per-thread
 * locks on Hexagon v81. Uses only weak HAP CRM symbols so SM8850 CDSP ROM
 * dynamic loading never fails on removed qurt_hmx_lock/unlock symbols.
 */
static int skel_coproc_acquire(const hexrex_skel_ctx_t *ctx, skel_coproc_guard_t *g, bool need_hmx) {
    memset(g, 0, sizeof(*g));
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != QURT_EOK) {
        return HEXREX_ERR_VTCM;
    }
    g->hvx_locked = 1;
    if (need_hmx) {
        int rc4 = HAP_COMPUTE_RES_NOT_SUPPORTED;
        int rc3 = HAP_COMPUTE_RES_NOT_SUPPORTED;
        int rc1 = HAP_COMPUTE_RES_NOT_SUPPORTED;
        int rc2 = HAP_COMPUTE_RES_NOT_SUPPORTED;
        if (ctx->vtcm.acquired_via_hap) {
            rc4 = HAP_compute_res_hmx_lock4(ctx->vtcm.ctx_handle, &g->hmx_busy, 1000000u);
            if (rc4 == 0) {
                g->hmx_mode = 4;
            } else {
                rc3 = HAP_compute_res_hmx_lock3(ctx->vtcm.ctx_handle, HAP_COMPUTE_RES_HMX_NON_SHARED, &g->hmx_mutex,
                                                1000000u);
                if (rc3 == 0) {
                    g->hmx_mode = 3;
                } else {
                    rc1 = HAP_compute_res_hmx_lock(ctx->vtcm.ctx_handle);
                    if (rc1 == 0) {
                        g->hmx_mode = 2;
                    } else {
                        rc2 = HAP_compute_res_hmx_lock2(ctx->vtcm.ctx_handle, HAP_COMPUTE_RES_HMX_NON_SHARED);
                        if (rc2 == 0) {
                            g->hmx_mode = 5;
                        }
                    }
                }
            }
        }
        if (g->hmx_mode == 0) {
            FARF(HIGH, "skel_coproc_acquire: HMX lock failed (hap=%d cid=%u cap=0x%x rc4=%d rc3=%d rc1=%d rc2=%d)",
                 ctx->vtcm.acquired_via_hap, (unsigned)ctx->vtcm.ctx_handle, (unsigned)ctx->preempt_cap, rc4, rc3, rc1,
                 rc2);
            qurt_hvx_unlock();
            g->hvx_locked = 0;
            return HEXREX_ERR_HMX;
        }
    }
    hexrex_v81_set_hmx_active(g->hmx_mode != 0);
    return HEXREX_OK;
}

static void skel_coproc_release(const hexrex_skel_ctx_t *ctx, skel_coproc_guard_t *g) {
    hexrex_v81_set_hmx_active(0);
    if (g->hmx_mode == 4) {
        skel_hmx_cs_exit(g);
        HAP_compute_res_hmx_unlock4(ctx->vtcm.ctx_handle, g->hmx_busy);
        g->hmx_busy = NULL;
    } else if (g->hmx_mode == 3) {
        HAP_compute_res_hmx_unlock3(ctx->vtcm.ctx_handle, HAP_COMPUTE_RES_HMX_NON_SHARED, &g->hmx_mutex);
    } else if (g->hmx_mode == 2) {
        HAP_compute_res_hmx_unlock(ctx->vtcm.ctx_handle);
    } else if (g->hmx_mode == 5) {
        HAP_compute_res_hmx_unlock2(ctx->vtcm.ctx_handle, HAP_COMPUTE_RES_HMX_NON_SHARED);
    }
    g->hmx_mode = 0;
    if (g->hvx_locked) {
        qurt_hvx_unlock();
        g->hvx_locked = 0;
    }
}

static int skel_vote_active(hexrex_skel_ctx_t *ctx) {
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = FALSE;
    req.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.set_sleep_disable = TRUE;
    req.dcvs_v3.sleep_disable = TRUE;

    int rc = HAP_power_set(ctx->power_ctx, &req);
    if (rc != 0) {
        /* Fallback to TURBO_PLUS if TURBO_L5 is rejected by platform power HAL */
        req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
        req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
        req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
        req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
        req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
        req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
        rc = HAP_power_set(ctx->power_ctx, &req);
    }

    ctx->turbo_voted = (rc == 0) ? 1 : 0;
    return rc;
}

static void skel_vote_turbo(hexrex_skel_ctx_t *ctx) {
    ctx->power_ctx = HAP_utils_create_context();
    (void)skel_vote_active(ctx);
    /* Keep the HMX power rail across DCVS changes. */
    HAP_power_request_t hmx_req;
    memset(&hmx_req, 0, sizeof(hmx_req));
    hmx_req.type = HAP_power_set_HMX;
    hmx_req.hmx.power_up = TRUE;
    (void)HAP_power_set(ctx->power_ctx, &hmx_req);
}

static int skel_try_acquire_vtcm_once(hexrex_skel_ctx_t *ctx, uint32_t req_vtcm, unsigned char single_page,
                                      unsigned char with_hmx) {
    compute_res_attr_t attr;
    if (HAP_compute_res_attr_init(&attr) != 0) return HEXREX_ERR_VTCM;
    (void)HAP_compute_res_attr_set_serialize(&attr, 0);
    (void)HAP_compute_res_attr_set_vtcm_param(&attr, req_vtcm, single_page);
    if (with_hmx) {
        (void)HAP_compute_res_attr_set_hmx_param(&attr, 1);
    }
    uint32_t cid = HAP_compute_res_acquire(&attr, 1000000u);
    if (cid != 0u) {
        void *vptr = HAP_compute_res_attr_get_vtcm_ptr(&attr);
        if (vptr != NULL) {
            ctx->vtcm.base = (uint8_t *)vptr;
            ctx->vtcm.size = req_vtcm;
            ctx->vtcm.ctx_handle = cid;
            ctx->vtcm.acquired_via_hap = 1;
            return 0;
        }
        HAP_compute_res_release(cid);
    }
    return HEXREX_ERR_VTCM;
}

static int skel_acquire_vtcm(hexrex_skel_ctx_t *ctx) {
    unsigned int page_sz = 0, page_cnt = 0;
    if (HAP_query_total_VTCM(&page_sz, &page_cnt) == 0) {
        ctx->vtcm_total = page_sz * page_cnt;
    }
    unsigned int avail_blk = 0, max_pg = 0, num_pg = 0;
    if (HAP_query_avail_VTCM(&avail_blk, &max_pg, &num_pg) == 0) {
        ctx->vtcm_avail = avail_blk;
    }
    unsigned int cap = 0u;
    if (HAP_compute_res_query_capability(HAP_COMPUTE_RES_PREEMPTION_CAPABILITY, &cap) == 0) {
        ctx->preempt_cap = cap;
    }

    uint32_t req_vtcm = (ctx->vtcm_avail >= HEXREX_VTCM_BYTES)
                            ? HEXREX_VTCM_BYTES
                            : (ctx->vtcm_avail > 0u ? ctx->vtcm_avail : (4u * 1024u * 1024u));

    /* On autonomous preemption architectures (Hexagon v79/v81 SM8850), HMX is locked
     * directly via HAP_compute_res_hmx_lock4()/lock3() without hmx_param on acquire. */
    if (ctx->preempt_cap & HAP_COMPUTE_RES_AUTONOMOUS_PREEMPTION) {
        if (skel_try_acquire_vtcm_once(ctx, req_vtcm, 1u, 0u) == 0) return 0;
        if (skel_try_acquire_vtcm_once(ctx, req_vtcm, 1u, 1u) == 0) return 0;
        if (skel_try_acquire_vtcm_once(ctx, req_vtcm, 0u, 0u) == 0) return 0;
    } else {
        if (skel_try_acquire_vtcm_once(ctx, req_vtcm, 1u, 1u) == 0) return 0;
        if (skel_try_acquire_vtcm_once(ctx, req_vtcm, 1u, 0u) == 0) return 0;
        if (skel_try_acquire_vtcm_once(ctx, req_vtcm, 0u, 1u) == 0) return 0;
        if (skel_try_acquire_vtcm_once(ctx, req_vtcm, 0u, 0u) == 0) return 0;
    }
    return HEXREX_ERR_VTCM;
}

int hexrex_dsp_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    hexrex_skel_ctx_t *ctx = (hexrex_skel_ctx_t *)calloc(1, sizeof(hexrex_skel_ctx_t));
    if (!ctx) return AEE_ENOMEMORY;

    qurt_sysenv_max_hthreads_t mhwt;
    mhwt.max_hthreads = 0;
    qurt_sysenv_get_max_hw_threads(&mhwt);
    ctx->max_hw_threads = (uint32_t)mhwt.max_hthreads;

    skel_vote_turbo(ctx);
    (void)skel_acquire_vtcm(ctx);

    /* Probe HVX+HMX availability then immediately release (locks are per-thread on QuRT) */
    skel_coproc_guard_t probe_g;
    if (skel_coproc_acquire(ctx, &probe_g, true) == HEXREX_OK) {
        ctx->hmx_available = probe_g.hmx_mode;
        skel_coproc_release(ctx, &probe_g);
    }

    (void)hexrex_dsp_pool_init(&ctx->hvx_pool, HEXREX_DSP_MAX_WORKERS);
    atomic_init(&ctx->pool_in_use, 0u);

    *h = (remote_handle64)(uintptr_t)ctx;
    FARF(HIGH, "hexrex_dsp_open: threads=%u workers=%u vtcm=%u cap=0x%x hmx=%d turbo=%d", (unsigned)ctx->max_hw_threads,
         (unsigned)ctx->hvx_pool.num_workers, (unsigned)ctx->vtcm.size, (unsigned)ctx->preempt_cap, ctx->hmx_available,
         ctx->turbo_voted);
    return AEE_SUCCESS;
}

int hexrex_dsp_close(remote_handle64 h) {
    hexrex_skel_ctx_t *ctx = (hexrex_skel_ctx_t *)(uintptr_t)h;
    if (!ctx) return AEE_SUCCESS;

    hexrex_v81_set_active_pool(NULL);
    hexrex_dsp_pool_destroy(&ctx->hvx_pool);

    if (ctx->vtcm.acquired_via_hap && ctx->vtcm.ctx_handle != 0u) {
        HAP_compute_res_release(ctx->vtcm.ctx_handle);
    }
    if (ctx->power_ctx) {
        HAP_power_request_t hmx_req;
        memset(&hmx_req, 0, sizeof(hmx_req));
        hmx_req.type = HAP_power_set_HMX;
        hmx_req.hmx.power_up = FALSE;
        (void)HAP_power_set(ctx->power_ctx, &hmx_req);
        HAP_utils_destroy_context(ctx->power_ctx);
    }
    free(ctx);
    return AEE_SUCCESS;
}

AEEResult hexrex_dsp_query_hw(remote_handle64 h, uint32_t *hw_info_words, int hw_info_wordsLen) {
    hexrex_skel_ctx_t *ctx = (hexrex_skel_ctx_t *)(uintptr_t)h;
    if (!ctx || !hw_info_words || hw_info_wordsLen < 8) return AEE_EBADPARM;

    hw_info_words[0] = 0x81u;                /* Hexagon v81 */
    hw_info_words[1] = ctx->max_hw_threads;
    hw_info_words[2] = 6u;                   /* 6 HVX-128B contexts on v79/v81 */
    hw_info_words[3] = ctx->vtcm_total ? ctx->vtcm_total : ctx->vtcm.size;
    hw_info_words[4] = ctx->vtcm.size;
    hw_info_words[5] = (uint32_t)ctx->hmx_available;
    hw_info_words[6] = 1u;                   /* Unsigned PD */
    hw_info_words[7] = (uint32_t)ctx->turbo_voted;
    return AEE_SUCCESS;
}

AEEResult hexrex_dsp_probe_hmx_matmul_fp16(remote_handle64 h, const uint16_t *a_fp16, int a_fp16Len,
                                           const uint16_t *b_fp16, int b_fp16Len, uint32_t m, uint32_t n, uint32_t k,
                                           uint16_t *c_fp16, int c_fp16Len, uint64_t *elapsed_pcycles) {
    hexrex_skel_ctx_t *ctx = (hexrex_skel_ctx_t *)(uintptr_t)h;
    if (!ctx || !ctx->vtcm.base || !ctx->hmx_available) return AEE_ERESOURCENOTFOUND;
    if ((uint64_t)m * k > (uint64_t)a_fp16Len || (uint64_t)k * n > (uint64_t)b_fp16Len ||
        (uint64_t)m * n > (uint64_t)c_fp16Len)
        return AEE_EBADPARM;

    skel_coproc_guard_t g;
    if (skel_coproc_acquire(ctx, &g, true) != HEXREX_OK) return AEE_ERESOURCENOTFOUND;

    skel_hmx_cs_enter(&g);
    uint64_t c0 = qurt_get_core_pcycles();
    int rc = hexrex_v81_matmul_fp16_hmx(&ctx->vtcm, a_fp16, b_fp16, c_fp16, m, n, k);
    uint64_t c1 = qurt_get_core_pcycles();
    skel_hmx_cs_exit(&g);

    skel_coproc_release(ctx, &g);
    if (elapsed_pcycles) *elapsed_pcycles = c1 - c0;
    return (rc == HEXREX_OK) ? AEE_SUCCESS : AEE_EFAILED;
}

AEEResult hexrex_dsp_probe_hx4_matmul(remote_handle64 h, const uint16_t *a_fp16, int a_fp16Len, const uint8_t *w_hx4,
                                      int w_hx4Len, uint32_t m, uint32_t n, uint32_t k, float *c_fp32, int c_fp32Len,
                                      uint64_t *elapsed_pcycles) {
    hexrex_skel_ctx_t *ctx = (hexrex_skel_ctx_t *)(uintptr_t)h;
    if (!ctx || !ctx->vtcm.base || !ctx->hmx_available) return AEE_ERESOURCENOTFOUND;
    const size_t need_w = (size_t)(n >> 5) * (size_t)(k >> 5) * sizeof(hx4_v81_tile_t);
    if ((uint64_t)m * k > (uint64_t)a_fp16Len || (size_t)w_hx4Len < need_w || (uint64_t)m * n > (uint64_t)c_fp32Len)
        return AEE_EBADPARM;

    skel_coproc_guard_t g;
    if (skel_coproc_acquire(ctx, &g, true) != HEXREX_OK) return AEE_ERESOURCENOTFOUND;

    skel_hmx_cs_enter(&g);
    uint64_t c0 = qurt_get_core_pcycles();
    int rc = hexrex_v81_matmul_hx4_hmx(&ctx->vtcm, a_fp16, (const hx4_v81_tile_t *)w_hx4, c_fp32, m, n, k);
    uint64_t c1 = qurt_get_core_pcycles();
    skel_hmx_cs_exit(&g);

    skel_coproc_release(ctx, &g);
    if (elapsed_pcycles) *elapsed_pcycles = c1 - c0;
    return (rc == HEXREX_OK) ? AEE_SUCCESS : AEE_EFAILED;
}

static inline void copy_row(void *dst, const void *src, size_t bytes) {
    if (((uintptr_t)dst | (uintptr_t)src | bytes) & 127u) {
        memcpy(dst, src, bytes);
        return;
    }
    HVX_Vector *out = dst;
    const HVX_Vector *in = src;
#pragma unroll 4
    for (size_t v = 0; v < bytes / sizeof(HVX_Vector); ++v) out[v] = in[v];
}

typedef struct {
    const hexrex_commit_tree_desc_t *desc;
    uint8_t *base;
    uint32_t accepted, pos;
} commit_job_t;

/* Each layer has separate storage. Keep all six rows of an individual
 * convolution on the same worker so the left shift stays ordered. */
static void commit_layers(uint32_t begin, uint32_t end, void *arg) {
    const commit_job_t *j = arg;
    const hexrex_commit_tree_desc_t *desc = j->desc;
    uint8_t *base = j->base;
    const uint32_t count = j->accepted;
    const size_t bytes = (size_t)desc->conv_dim * sizeof(float);
    const uint32_t use = count < 6u ? count : 6u;
    for (uint32_t i = begin; i < end; ++i) {
        if (i < desc->num_conv_layers) {
            uint8_t *state = base + desc->conv_state_off[i];
            const uint8_t *bx = base + desc->tree_bx_off[i];
            for (uint32_t r = 0; r < 6u - use; ++r) copy_row(state + r * bytes, state + (r + use) * bytes, bytes);
            for (uint32_t r = 0; r < use; ++r) {
                uint32_t node = desc->accepted_nodes[count - use + r];
                copy_row(state + (6u - use + r) * bytes, bx + node * bytes, bytes);
            }
        }
        if (i < desc->num_attn_layers) {
            const size_t stride = desc->kv_row_bytes;
            for (uint32_t r = 0; r < count; ++r) {
                size_t in = desc->accepted_nodes[r] * stride, out = (j->pos + r) * stride;
                copy_row(base + desc->k_cache_off[i] + out, base + desc->tree_k_off[i] + in, stride);
                copy_row(base + desc->v_cache_off[i] + out, base + desc->tree_v_off[i] + in, stride);
            }
        }
    }
}

typedef struct {
    float *out;
    const float *gate, *up;
} swiglu_job_t;

static void swiglu_worker(uint32_t begin, uint32_t end, void *arg) {
    const swiglu_job_t *j = arg;
    if (((uintptr_t)j->out | (uintptr_t)j->gate | (uintptr_t)j->up) & 127u) {
        hexrex_hvx_swiglu_array_f32(j->out + begin * 32u, j->gate + begin * 32u, j->up + begin * 32u,
                                    (end - begin) * 32u);
        return;
    }
    /* Four independent dependency chains per worker. Keep the same
     * qfloat rounding at each stage and allow in-place output. */
    const HVX_Vector *gate = (const HVX_Vector *)j->gate;
    const HVX_Vector *up = (const HVX_Vector *)j->up;
    HVX_Vector *out = (HVX_Vector *)j->out;
    uint32_t i = begin;
    for (; i + 4u <= end; i += 4u) {
        HVX_Vector values[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) values[k] = hexrex_hvx_swiglu_f32(gate[i + k], up[i + k]);
#pragma unroll
        for (int k = 0; k < 4; ++k) out[i + k] = values[k];
    }
    for (; i < end; ++i) out[i] = hexrex_hvx_swiglu_f32(gate[i], up[i]);
}

typedef struct {
    float *out;
    const float *x, *weight;
    uint32_t dim;
    float eps;
    int add;
} norm_job_t;

static void norm_worker(uint32_t begin, uint32_t end, void *arg) {
    const norm_job_t *j = arg;
    for (uint32_t r = begin; r < end; ++r) {
        size_t off = (size_t)r * j->dim;
        if (j->add)
            hexrex_hvx_rmsnorm_residual_add_f32(j->out + off, j->x + off, j->weight, j->dim, j->eps);
        else
            hexrex_hvx_rmsnorm_f32(j->out + off, j->x + off, j->weight, j->dim, j->eps);
    }
}

/* Split by channel so all dependencies between rows stay on the same worker. */
typedef struct {
    float *out, *tree_bx;
    const float *x, *weight, *state;
    const int32_t *parent;
    uint32_t rows, dim;
    int add;
} conv_job_t;

static void conv_worker(uint32_t begin, uint32_t end, void *arg) {
    const conv_job_t *j = arg;
    if (j->parent) {
        hexrex_hvx_lfm3_shortconv7_tree_range(j->out, j->x, j->weight, j->state, j->tree_bx, j->parent, j->rows, j->dim,
                                              begin, end);
    } else {
        hexrex_hvx_dconv2_block_range(j->x, j->state, j->weight, j->out, j->rows, j->dim, 16u, j->add, begin, end);
    }
}

static int dispatch_cmd(hexrex_skel_ctx_t *ctx, const hexrex_cmd_t *cmd, uint8_t *weights_base, uint8_t *acts_base,
                        hexrex_cpl_t *cpl) {
    memset(cpl, 0, sizeof(*cpl));
    cpl->seq = cmd->seq;
    uint64_t c0 = qurt_get_core_pcycles();
    int rc = HEXREX_OK;

    uint8_t *w_eff = (cmd->flags & HEXREX_FLAG_WEIGHTS_IN_ACTS) ? acts_base : weights_base;

    switch (cmd->opcode) {
    case HEXREX_OP_NOP:
        rc = HEXREX_OK;
        break;
    case HEXREX_OP_MATMUL_FP16_HMX:
        rc = hexrex_v81_matmul_fp16_hmx(&ctx->vtcm, (const uint16_t *)(acts_base + cmd->a_va),
                                        (const uint16_t *)(w_eff + cmd->b_va), (uint16_t *)(acts_base + cmd->c_va),
                                        cmd->m, cmd->n, cmd->k);
        break;
    case HEXREX_OP_MATMUL_HX4_HMX:
    case HEXREX_OP_GEMV_HX4_HVX:
        if ((cmd->flags & HEXREX_FLAG_USE_W8A8_HMX) && (cmd->flags & HEXREX_FLAG_ACT_F32)) {
            rc = hexrex_v81_matmul_hx4_w8a8_hmx(&ctx->vtcm, (const float *)(acts_base + cmd->a_va),
                                                (const hx4_v81_tile_t *)(w_eff + cmd->b_va),
                                                (float *)(acts_base + cmd->c_va), cmd->m, cmd->n, cmd->k);
        } else if (cmd->flags & HEXREX_FLAG_ACT_F32) {
            rc = hexrex_v81_matmul_hx4_f32_hmx(&ctx->vtcm, (const float *)(acts_base + cmd->a_va),
                                               (const hx4_v81_tile_t *)(w_eff + cmd->b_va),
                                               (float *)(acts_base + cmd->c_va), cmd->m, cmd->n, cmd->k);
        } else {
            rc = hexrex_v81_matmul_hx4_hmx(&ctx->vtcm, (const uint16_t *)(acts_base + cmd->a_va),
                                           (const hx4_v81_tile_t *)(w_eff + cmd->b_va),
                                           (float *)(acts_base + cmd->c_va), cmd->m, cmd->n, cmd->k);
        }
        break;
    case HEXREX_OP_MATMUL_W4A8:
        rc = hexrex_v81_w4a8(&ctx->vtcm, (const float *)(acts_base + cmd->a_va),
                             (const hexrex_w4a8_t *)(w_eff + cmd->b_va), (float *)(acts_base + cmd->c_va), cmd->m,
                             cmd->n, cmd->k, 0);
        break;
    case HEXREX_OP_MATMUL_W8A8_HMX:
        rc = hexrex_v81_matmul_hx4_w8a8_hmx(&ctx->vtcm, (const float *)(acts_base + cmd->a_va),
                                            (const hx4_v81_tile_t *)(w_eff + cmd->b_va),
                                            (float *)(acts_base + cmd->c_va), cmd->m, cmd->n, cmd->k);
        break;
    case HEXREX_OP_RMSNORM_HVX: {
        const uint32_t rows = (cmd->m > 0u) ? cmd->m : 1u;
        const uint32_t dim = cmd->k;
        const float *in_p = (const float *)(acts_base + cmd->a_va);
        const float *w_p = (const float *)(w_eff + cmd->b_va);
        float *out_p = (float *)(acts_base + cmd->c_va);
        norm_job_t job = {out_p, in_p, w_p, dim, cmd->fparam0, (cmd->flags & HEXREX_FLAG_FUSE_RESIDUAL) != 0u};
        hexrex_dsp_pool_parallel_for(&ctx->hvx_pool, rows, 2u, norm_worker, &job);
        break;
    }
    case HEXREX_OP_SHORTCONV7_HVX: {
        const uint32_t rows = (cmd->m > 0u) ? cmd->m : 1u;
        const uint32_t dim = cmd->k;
        const float *bcx_all = (const float *)(acts_base + cmd->a_va);
        const float *w_tap = (const float *)(w_eff + cmd->b_va);
        float *y_all = (float *)(acts_base + cmd->c_va);
        float *state_6xD = (float *)(acts_base + cmd->d_va);
        if (cmd->flags & HEXREX_FLAG_RESET_CONV7) memset(state_6xD, 0, (size_t)6u * dim * sizeof(float));
        if (cmd->flags & HEXREX_FLAG_TREE_VERIFY) {
            const hexrex_tree_meta_t *tm = (const hexrex_tree_meta_t *)(acts_base + cmd->aux0);
            conv_job_t job = {
                y_all, (float *)(acts_base + cmd->e_va), bcx_all, w_tap, state_6xD, tm->parent_idx, rows, dim, 0};
            hexrex_dsp_pool_parallel_for(&ctx->hvx_pool, dim >> 5, 4u, conv_worker, &job);
        } else {
            for (uint32_t r = 0u; r < rows; ++r) {
                const float *bcx = bcx_all + (size_t)r * (3u * dim);
                hexrex_hvx_lfm3_shortconv7_step(y_all + (size_t)r * dim, bcx, bcx + dim, bcx + 2u * dim, w_tap,
                                                state_6xD, dim);
            }
        }
        break;
    }
    case HEXREX_OP_FFN_W4A8: {
        /* 34 x 7680 gates and up values fit together with 8 KiB spare.
         * Reuse the normalized activation tiles and scales for up. */
        _Static_assert(2u * 34u * 7680u * sizeof(float) <= VTCM_SIZE_MOE, "W4A8 FFN");
        if (!cmd->m || cmd->m > 34u || cmd->k != 2048u || cmd->n != 7680u ||
            (cmd->flags & HEXREX_FLAG_WEIGHTS_IN_ACTS)) {
            rc = HEXREX_ERR_INVALID;
            break;
        }
        const float *x = (const float *)(acts_base + cmd->a_va);
        float *gate = (float *)hexrex_vtcm_moe_ptr(&ctx->vtcm), *up = gate + cmd->m * cmd->n;
        rc =
            hexrex_v81_w4a8(&ctx->vtcm, x, (const hexrex_w4a8_t *)(w_eff + cmd->b_va), gate, cmd->m, cmd->n, cmd->k, 0);
        if (rc != HEXREX_OK) break;
        rc = hexrex_v81_w4a8(&ctx->vtcm, x, (const hexrex_w4a8_t *)(w_eff + cmd->d_va), up, cmd->m, cmd->n, cmd->k, 1);
        if (rc != HEXREX_OK) break;
        swiglu_job_t job = {gate, gate, up};
        hexrex_dsp_pool_parallel_for(&ctx->hvx_pool, cmd->m * cmd->n / 32u, 32u, swiglu_worker, &job);
        rc = hexrex_v81_w4a8(&ctx->vtcm, gate, (const hexrex_w4a8_t *)(w_eff + cmd->e_va),
                             (float *)(acts_base + cmd->c_va), cmd->m, cmd->k, cmd->n, 0);
        break;
    }
    case HEXREX_OP_FFN_HX4:
        if (cmd->k != 2048u || (cmd->flags & HEXREX_FLAG_WEIGHTS_IN_ACTS)) {
            rc = HEXREX_ERR_INVALID;
            break;
        }
        rc = hexrex_v81_ffn_hx4(&ctx->vtcm, (const float *)(acts_base + cmd->a_va), w_eff + cmd->b_va,
                                w_eff + cmd->d_va, w_eff + cmd->e_va, (float *)(acts_base + cmd->c_va), cmd->m, cmd->n);
        break;
    case HEXREX_OP_SWIGLU_HVX: {
        const uint32_t rows = (cmd->m > 0u) ? cmd->m : 1u;
        const uint32_t total = rows * cmd->k;
        swiglu_job_t job = {(float *)(acts_base + cmd->c_va), (const float *)(acts_base + cmd->a_va),
                            (const float *)(acts_base + cmd->b_va)};
        hexrex_dsp_pool_parallel_for(&ctx->hvx_pool, total / 32u, 32u, swiglu_worker, &job);
        break;
    }
    case HEXREX_OP_RESIDUAL_ADD_HVX: {
        const uint32_t rows = (cmd->m > 0u) ? cmd->m : 1u;
        const uint32_t total = rows * cmd->k;
        if (cmd->flags & HEXREX_FLAG_SCALE_ADD) {
            hexrex_hvx_scaled_add_f32((float *)(acts_base + cmd->c_va), (const float *)(acts_base + cmd->a_va),
                                      cmd->fparam0, total);
        } else {
            hexrex_hvx_residual_add_f32((float *)(acts_base + cmd->c_va), (const float *)(acts_base + cmd->a_va),
                                        total);
        }
        break;
    }
    case HEXREX_OP_LINEAR_F16_HVX:
        rc = hexrex_v81_linear_f16_f32_hmx(&ctx->vtcm, (const float *)(acts_base + cmd->a_va),
                                           (const uint16_t *)(w_eff + cmd->b_va), (float *)(acts_base + cmd->c_va),
                                           cmd->m, cmd->n, cmd->k);
        break;
    case HEXREX_OP_LINEAR_F32_HVX:
        rc = hexrex_v81_linear_f32_f32_hvx((const float *)(acts_base + cmd->a_va), (const float *)(w_eff + cmd->b_va),
                                           (float *)(acts_base + cmd->c_va), cmd->m, cmd->n, cmd->k);
        break;
    case HEXREX_OP_GQA_ATTN_HVX:
        rc = hexrex_v81_gqa_attn_hvx(&ctx->vtcm, (const hexrex_gqa_desc_t *)(acts_base + cmd->a_va), w_eff, acts_base,
                                     cmd->m, cmd->aux0, cmd->aux1, cmd->flags);
        break;
    case HEXREX_OP_DCONV2_HVX:
        if (cmd->m > 1u && !(cmd->k & 31u) && (!cmd->aux0 || cmd->aux0 == 16u)) {
            conv_job_t job = {(float *)(acts_base + cmd->c_va),
                              NULL,
                              (const float *)(acts_base + cmd->a_va),
                              (const float *)(w_eff + cmd->b_va),
                              (const float *)(acts_base + cmd->d_va),
                              NULL,
                              cmd->m,
                              cmd->k,
                              (cmd->flags & HEXREX_FLAG_FUSE_RESIDUAL) != 0u};
            hexrex_dsp_pool_parallel_for(&ctx->hvx_pool, cmd->k >> 5, 4u, conv_worker, &job);
            break;
        }
        hexrex_hvx_dconv2_block((const float *)(acts_base + cmd->a_va), (const float *)(acts_base + cmd->d_va),
                                (const float *)(w_eff + cmd->b_va), (float *)(acts_base + cmd->c_va), cmd->m, cmd->k,
                                cmd->aux0 ? cmd->aux0 : 16u, (cmd->flags & HEXREX_FLAG_FUSE_RESIDUAL) != 0u);
        break;
    case HEXREX_OP_GDN_STEP_HVX:
        rc = hexrex_v81_gdn_step_hvx_vtcm(&ctx->vtcm, (const hexrex_gdn_desc_t *)(acts_base + cmd->a_va), w_eff,
                                          acts_base, (cmd->m > 0u) ? cmd->m : 1u);
        break;
    case HEXREX_OP_COPY_HVX: {
        const uint32_t rows = (cmd->m > 0u) ? cmd->m : 1u;
        const uint32_t row_bytes = cmd->k;
        const uint32_t src_stride = cmd->aux0 ? cmd->aux0 : row_bytes;
        const uint32_t dst_stride = cmd->aux1 ? cmd->aux1 : row_bytes;
        const uint8_t *src = acts_base + cmd->a_va;
        uint8_t *dst = acts_base + cmd->c_va;
        for (uint32_t r = 0u; r < rows; ++r) {
            copy_row(dst + (size_t)r * dst_stride, src + (size_t)r * src_stride, row_bytes);
        }
        break;
    }
    case HEXREX_OP_COMMIT_TREE_HVX: {
        const hexrex_commit_tree_desc_t *desc = (const hexrex_commit_tree_desc_t *)(acts_base + cmd->a_va);
        uint32_t layers = desc->num_conv_layers > desc->num_attn_layers ? desc->num_conv_layers : desc->num_attn_layers;
        commit_job_t job = {desc, acts_base, cmd->m, cmd->aux0};
        hexrex_dsp_pool_parallel_for(&ctx->hvx_pool, layers, 1u, commit_layers, &job);
        break;
    }
    case HEXREX_OP_MOE_VTCM_FUSED: {
        float *y_acc = (float *)(acts_base + cmd->c_va);
        if (cmd->flags & HEXREX_FLAG_ZERO_ACCUM) {
            memset(y_acc, 0, (size_t)cmd->k * sizeof(float));
        }
        if (cmd->flags & HEXREX_FLAG_WGT_F32) {
            rc = hexrex_v81_moe_vtcm_fused_expert_f32(
                &ctx->vtcm, (const float *)(acts_base + cmd->a_va), (const float *)(w_eff + cmd->b_va),
                (const float *)(w_eff + cmd->d_va), (const float *)(w_eff + cmd->e_va), cmd->fparam0, y_acc, cmd->k,
                cmd->n);
        } else if (cmd->flags & HEXREX_FLAG_WGT_HX2) {
            rc = hexrex_v81_moe_vtcm_fused_expert_hx2(
                &ctx->vtcm, (const float *)(acts_base + cmd->a_va), (const hx2_v81_tile_t *)(w_eff + cmd->b_va),
                (const hx2_v81_tile_t *)(w_eff + cmd->d_va), (const hx2_v81_tile_t *)(w_eff + cmd->e_va), cmd->fparam0,
                y_acc, cmd->k, cmd->n);
        } else {
            rc = hexrex_v81_moe_vtcm_fused_expert(
                &ctx->vtcm, (const float *)(acts_base + cmd->a_va), (const hx4_v81_tile_t *)(w_eff + cmd->b_va),
                (const hx4_v81_tile_t *)(w_eff + cmd->d_va), (const hx4_v81_tile_t *)(w_eff + cmd->e_va), cmd->fparam0,
                y_acc, cmd->k, cmd->n);
        }
        break;
    }
    case HEXREX_OP_GDN_HMX_CHUNK:
        rc = hexrex_v81_gdn_hmx_chunk32(
            &ctx->vtcm, (const uint16_t *)(acts_base + cmd->a_va), (const uint16_t *)(acts_base + cmd->b_va),
            (const uint16_t *)(acts_base + cmd->d_va), (const float *)(acts_base + cmd->e_va),
            (const float *)(acts_base + cmd->e_va + 32u * sizeof(float)), (float *)(acts_base + cmd->c_va),
            (float *)(acts_base + cmd->c_va + 128u * 128u * sizeof(float)));
        break;
    case HEXREX_OP_LM_HEAD_TOPK_HVX: {
        void *d_out =
            (cmd->flags & (HEXREX_FLAG_LM_DUAL_OUT | HEXREX_FLAG_LM_OUT_LSE)) ? (void *)(acts_base + cmd->d_va) : NULL;
        rc = hexrex_v81_lm_head_topk_hvx(&ctx->vtcm, (const float *)(acts_base + cmd->a_va),
                                         (const void *)(w_eff + cmd->b_va), (void *)(acts_base + cmd->c_va), d_out,
                                         cmd->m, cmd->n, cmd->k, cmd->aux0, cmd->flags);
        break;
    }
    case HEXREX_OP_MATMUL_HX2_HMX:
        rc = hexrex_v81_matmul_hx2_f32_hmx(&ctx->vtcm, (const float *)(acts_base + cmd->a_va),
                                           (const hx2_v81_tile_t *)(w_eff + cmd->b_va),
                                           (float *)(acts_base + cmd->c_va), cmd->m, cmd->n, cmd->k);
        break;
    case HEXREX_OP_MHC_HVX:
        rc = hexrex_v81_mhc_hvx(cmd->aux0, cmd->m, cmd->aux1, cmd->k, (float *)(acts_base + cmd->a_va),
                                (const float *)(acts_base + cmd->b_va), (float *)(acts_base + cmd->c_va),
                                (float *)(acts_base + cmd->d_va));
        break;
    case HEXREX_OP_ENGRAM_GATE_HVX:
        rc = hexrex_v81_engram_gate_hvx((const float *)(acts_base + cmd->a_va), (const float *)(acts_base + cmd->b_va),
                                        (const float *)(acts_base + cmd->d_va), (float *)(acts_base + cmd->c_va),
                                        cmd->m, cmd->k, cmd->fparam0);
        break;
    case HEXREX_OP_MOE_BATCH_HMX:
        rc = hexrex_v81_moe_batch_hmx(&ctx->vtcm, (const hexrex_moe_batch_desc_t *)(acts_base + cmd->a_va), w_eff,
                                      acts_base, cmd->flags);
        break;
    default:
        rc = HEXREX_ERR_UNSUPP;
        break;
    }

    cpl->pcycles = qurt_get_core_pcycles() - c0;
    cpl->vtcm_used = ctx->vtcm.size;
    cpl->status = rc;
    return rc;
}

static int skel_pool_try_activate(hexrex_skel_ctx_t *ctx) {
    if (atomic_exchange_explicit(&ctx->pool_in_use, 1u, memory_order_acq_rel) == 0u) {
        (void)hexrex_dsp_pool_acquire_hvx(&ctx->hvx_pool);
        hexrex_v81_set_active_pool(&ctx->hvx_pool);
        return 1;
    }
    return 0;
}

static void skel_pool_deactivate(hexrex_skel_ctx_t *ctx, int owned) {
    if (owned) {
        hexrex_v81_set_active_pool(NULL);
        hexrex_dsp_pool_release_hvx(&ctx->hvx_pool);
        atomic_store_explicit(&ctx->pool_in_use, 0u, memory_order_release);
    }
}

typedef struct {
    int32_t w_fd;
    int32_t a_fd;
    uint8_t *w_va;
    uint8_t *a_va;
    uint64_t w_bytes;
    uint64_t a_bytes;
} skel_arena_t;

static void skel_arena_unbind(skel_arena_t *ar) {
    if (ar->a_va) {
        HAP_mmap_put(ar->a_fd);
        ar->a_va = NULL;
    }
    if (ar->w_va) {
        HAP_mmap_put(ar->w_fd);
        ar->w_va = NULL;
    }
    ar->w_fd = -1;
    ar->a_fd = -1;
    ar->w_bytes = 0u;
    ar->a_bytes = 0u;
}

static int skel_arena_bind(skel_arena_t *ar, int32_t w_fd, uint64_t w_bytes, int32_t a_fd, uint64_t a_bytes) {
    skel_arena_unbind(ar);
    void *wv = NULL;
    void *av = NULL;
    if (w_fd >= 0 && w_bytes > 0u) {
        if (HAP_mmap_get(w_fd, &wv, NULL) != 0 || !wv) return HEXREX_ERR_NOMEM;
    }
    if (a_fd >= 0 && a_bytes > 0u) {
        if (HAP_mmap_get(a_fd, &av, NULL) != 0 || !av) {
            if (wv) HAP_mmap_put(w_fd);
            return HEXREX_ERR_NOMEM;
        }
    }
    ar->w_fd = w_fd;
    ar->a_fd = a_fd;
    ar->w_va = (uint8_t *)wv;
    ar->a_va = (uint8_t *)av;
    ar->w_bytes = w_bytes;
    ar->a_bytes = a_bytes;
    return HEXREX_OK;
}

static void skel_cache_clean_range(uint8_t *base, uint64_t arena_bytes, uint64_t off, uint32_t len,
                                   qurt_mem_cache_op_t op) {
    if (!base || arena_bytes == 0u) return;
    if (len > 0u && off < arena_bytes) {
        uint64_t start = off & ~63ull;
        uint64_t end = (off + (uint64_t)len + 63ull) & ~63ull;
        if (end > arena_bytes) end = arena_bytes;
        if (end > start) {
            qurt_mem_cache_clean((qurt_addr_t)(base + start), (qurt_size_t)(end - start), op, QURT_MEM_DCACHE);
            return;
        }
    }
    qurt_mem_cache_clean((qurt_addr_t)base, (qurt_size_t)arena_bytes, op, QURT_MEM_DCACHE);
}

AEEResult hexrex_dsp_run_ring_worker(remote_handle64 h, int32_t shm_fd, uint32_t shm_bytes, int32_t weights_fd,
                                     uint64_t weights_bytes, int32_t acts_fd, uint64_t acts_bytes) {
    hexrex_skel_ctx_t *ctx = (hexrex_skel_ctx_t *)(uintptr_t)h;
    if (!ctx || shm_bytes < sizeof(hexrex_ring_shm_t)) return AEE_EBADPARM;

    void *shm_va = NULL;
    if (HAP_mmap_get(shm_fd, &shm_va, NULL) != 0 || !shm_va) return AEE_ENOMEMORY;

    skel_arena_t arenas[HEXREX_MAX_ARENAS];
    for (uint32_t s = 0u; s < HEXREX_MAX_ARENAS; ++s) {
        memset(&arenas[s], 0, sizeof(arenas[s]));
        arenas[s].w_fd = -1;
        arenas[s].a_fd = -1;
    }
    if ((weights_fd >= 0 && weights_bytes > 0u) || (acts_fd >= 0 && acts_bytes > 0u)) {
        (void)skel_arena_bind(&arenas[0], weights_fd, weights_bytes, acts_fd, acts_bytes);
    }

    skel_coproc_guard_t g;
    int coproc_rc = skel_coproc_acquire(ctx, &g, ctx->hmx_available != 0);
    if (coproc_rc != HEXREX_OK) {
        skel_arena_unbind(&arenas[0]);
        HAP_mmap_put(shm_fd);
        return AEE_ERESOURCENOTFOUND;
    }
    int pool_owned = skel_pool_try_activate(ctx);

    hexrex_ring_shm_t *shm = (hexrex_ring_shm_t *)shm_va;
    shm->dsp_arch = 0x81u;
    shm->vtcm_bytes = ctx->vtcm.size;
    shm->num_hvx = 1u + (pool_owned ? ctx->hvx_pool.active_workers : 0u);
    shm->has_hmx = (uint32_t)g.hmx_mode;
    shm->features =
        g.hmx_mode && ctx->vtcm.size >= VTCM_OFF_STATE ? (HEXREX_FEATURE_FFN_HX4 | HEXREX_FEATURE_FFN_W4A8) : 0u;
    atomic_store_explicit(&shm->dsp_ready, 1u, memory_order_release);
    qurt_mem_cache_clean((qurt_addr_t)shm, sizeof(*shm), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);

    /* Leave short ARM round trips on the low-latency path. During a
     * thermal pause or between messages, drop only our clock vote and
     * poll at 1 ms intervals. No shared memory changes are required. */
    uint64_t idle_start = 0;
    uint32_t polls = 0;
    bool idle = false;
    while (atomic_load_explicit(&shm->shutdown, memory_order_acquire) == 0u) {
        qurt_mem_cache_clean((qurt_addr_t)&shm->sq_tail, HEXREX_CACHELINE, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        uint32_t head = atomic_load_explicit(&shm->sq_head, memory_order_relaxed);
        uint32_t tail = atomic_load_explicit(&shm->sq_tail, memory_order_acquire);
        if (head == tail) {
            qurt_mem_cache_clean((qurt_addr_t)&shm->shutdown, HEXREX_CACHELINE, QURT_MEM_CACHE_INVALIDATE,
                                 QURT_MEM_DCACHE);
            if (idle) {
                (void)qurt_timer_sleep(1000u);
            } else if ((polls++ & 127u) == 0u) {
                uint64_t now = qurt_get_core_pcycles();
                if (polls == 1u) idle_start = now;
                if (now - idle_start >= 24000000u) {
                    HAP_power_request_t reset;
                    HAP_power_set_dcvs_v3_init(&reset);
                    (void)HAP_power_set(ctx->power_ctx, &reset);
                    idle = true;
                }
            }
            continue;
        }
        polls = 0;
        if (idle) {
            (void)skel_vote_active(ctx);
            idle = false;
        }
        /* Invalidate the exact 128B SQ payload slot across non-coherent SMMU before reading! */
        qurt_mem_cache_clean((qurt_addr_t)&shm->sq[head & HEXREX_RING_MASK], sizeof(hexrex_cmd_t),
                             QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        hexrex_cmd_t cmd;
        if (!hexrex_ring_sq_pop(shm, &cmd)) continue;
        /* Publish sq_head immediately (128B) so host can enqueue batches > RING_CAPACITY without stalling */
        qurt_mem_cache_clean((qurt_addr_t)&shm->sq_head, HEXREX_CACHELINE, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
        if (cmd.opcode == HEXREX_OP_SHUTDOWN) break;

        hexrex_cpl_t cpl;
        memset(&cpl, 0, sizeof(cpl));
        cpl.seq = cmd.seq;

        if (cmd.opcode == HEXREX_OP_BIND_ARENA) {
            if (cmd.aux0 < HEXREX_MAX_ARENAS) {
                cpl.status = skel_arena_bind(&arenas[cmd.aux0], (int32_t)cmd.aux1, cmd.b_va, (int32_t)cmd.m, cmd.c_va);
            } else {
                cpl.status = HEXREX_ERR_INVALID;
            }
        } else if (cmd.opcode == HEXREX_OP_UNBIND_ARENA) {
            if (cmd.aux0 < HEXREX_MAX_ARENAS) {
                skel_arena_unbind(&arenas[cmd.aux0]);
                cpl.status = HEXREX_OK;
            } else {
                cpl.status = HEXREX_ERR_INVALID;
            }
        } else {
            const uint32_t a_slot = HEXREX_CMD_ACTS_SLOT(cmd.flags);
            const uint32_t w_slot = HEXREX_CMD_WGT_SLOT(cmd.flags);
            uint8_t *a_va = arenas[a_slot].a_va;
            uint64_t a_bytes = arenas[a_slot].a_bytes;
            uint8_t *w_va = arenas[w_slot].w_va;

            if (a_va && a_bytes > 0u && !(cmd.flags & HEXREX_FLAG_SKIP_CACHE_INVAL)) {
                skel_cache_clean_range(a_va, a_bytes, cmd.a_va, cmd.sync_in_bytes, QURT_MEM_CACHE_INVALIDATE);
            }
            if (cmd.opcode == HEXREX_OP_NOP && w_va && arenas[w_slot].w_bytes > 0u && cmd.aux0 > 0u) {
                skel_cache_clean_range(w_va, arenas[w_slot].w_bytes, cmd.b_va, cmd.aux0, QURT_MEM_CACHE_INVALIDATE);
            }
            skel_hmx_cs_enter(&g);
            dispatch_cmd(ctx, &cmd, w_va, a_va, &cpl);
            skel_hmx_cs_exit(&g);
            if (a_va && a_bytes > 0u && !(cmd.flags & HEXREX_FLAG_SKIP_CACHE_FLUSH)) {
                skel_cache_clean_range(a_va, a_bytes, cmd.c_va, cmd.sync_out_bytes, QURT_MEM_CACHE_FLUSH);
                if (cmd.opcode == HEXREX_OP_LM_HEAD_TOPK_HVX) {
                    if (cmd.flags & HEXREX_FLAG_LM_DUAL_OUT) {
                        uint32_t rsz = (cmd.flags & HEXREX_FLAG_LM_TOPK64) ? (uint32_t)sizeof(hexrex_topk64_row_t)
                                                                           : (uint32_t)sizeof(hexrex_topk_row_t);
                        skel_cache_clean_range(a_va, a_bytes, cmd.d_va, cmd.m * rsz, QURT_MEM_CACHE_FLUSH);
                    } else if (cmd.flags & HEXREX_FLAG_LM_OUT_LSE) {
                        skel_cache_clean_range(a_va, a_bytes, cmd.d_va, cmd.m * (uint32_t)sizeof(float),
                                               QURT_MEM_CACHE_FLUSH);
                    }
                }
            }
        }

        const uint32_t cq_slot = atomic_load_explicit(&shm->cq_tail, memory_order_relaxed) & HEXREX_RING_MASK;
        while (!hexrex_ring_cq_push(shm, &cpl)) {
            qurt_mem_cache_clean((qurt_addr_t)&shm->cq_head, HEXREX_CACHELINE, QURT_MEM_CACHE_INVALIDATE,
                                 QURT_MEM_DCACHE);
            qurt_mem_cache_clean((qurt_addr_t)&shm->shutdown, HEXREX_CACHELINE, QURT_MEM_CACHE_INVALIDATE,
                                 QURT_MEM_DCACHE);
            if (atomic_load_explicit(&shm->shutdown, memory_order_acquire) != 0u) break;
        }
        /* Surgical 192B flush: exact CQ slot (64B) + cq_tail cacheline (128B) instead of entire 13 KiB shm! */
        qurt_mem_cache_clean((qurt_addr_t)&shm->cq[cq_slot], sizeof(hexrex_cpl_t), QURT_MEM_CACHE_FLUSH,
                             QURT_MEM_DCACHE);
        qurt_mem_cache_clean((qurt_addr_t)&shm->cq_tail, HEXREX_CACHELINE, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    }

    if (idle) (void)skel_vote_active(ctx);
    skel_pool_deactivate(ctx, pool_owned);
    skel_coproc_release(ctx, &g);
    for (uint32_t s = 0u; s < HEXREX_MAX_ARENAS; ++s) {
        skel_arena_unbind(&arenas[s]);
    }
    HAP_mmap_put(shm_fd);
    return AEE_SUCCESS;
}

AEEResult hexrex_dsp_exec_batch(remote_handle64 h, const uint8_t *cmd_bytes, int cmd_bytesLen, int32_t weights_fd,
                                int32_t acts_fd, uint8_t *cpl_bytes, int cpl_bytesLen) {
    hexrex_skel_ctx_t *ctx = (hexrex_skel_ctx_t *)(uintptr_t)h;
    if (!ctx || !cmd_bytes || !cpl_bytes || cmd_bytesLen < (int)sizeof(hexrex_cmd_t) ||
        cpl_bytesLen < (int)sizeof(hexrex_cpl_t)) {
        return AEE_EBADPARM;
    }
    const uint32_t n_cmds = (uint32_t)cmd_bytesLen / (uint32_t)sizeof(hexrex_cmd_t);
    if ((uint64_t)n_cmds * (uint64_t)sizeof(hexrex_cpl_t) > (uint64_t)cpl_bytesLen) {
        return AEE_EBADPARM;
    }

    void *w_va = NULL, *a_va = NULL;
    if (weights_fd >= 0) (void)HAP_mmap_get(weights_fd, &w_va, NULL);
    if (acts_fd >= 0) (void)HAP_mmap_get(acts_fd, &a_va, NULL);

    skel_coproc_guard_t g;
    if (skel_coproc_acquire(ctx, &g, ctx->hmx_available != 0) != HEXREX_OK) {
        if (a_va) HAP_mmap_put(acts_fd);
        if (w_va) HAP_mmap_put(weights_fd);
        return AEE_ERESOURCENOTFOUND;
    }
    int pool_owned = skel_pool_try_activate(ctx);

    const hexrex_cmd_t *cmds = (const hexrex_cmd_t *)cmd_bytes;
    hexrex_cpl_t *cpls = (hexrex_cpl_t *)cpl_bytes;

    skel_hmx_cs_enter(&g);
    for (uint32_t i = 0; i < n_cmds; ++i) {
        dispatch_cmd(ctx, &cmds[i], (uint8_t *)w_va, (uint8_t *)a_va, &cpls[i]);
    }
    skel_hmx_cs_exit(&g);
    skel_pool_deactivate(ctx, pool_owned);
    skel_coproc_release(ctx, &g);
    if (a_va) HAP_mmap_put(acts_fd);
    if (w_va) HAP_mmap_put(weights_fd);
    return AEE_SUCCESS;
}
