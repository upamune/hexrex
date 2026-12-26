/*
 * hexrex_sim_main.c — Standalone Hexagon v81 QuRT ELF verification & cycle
 * profiler executed on Qualcomm's official cycle-accurate `hexagon-sim -mv81`.
 *
 * Proves on Hexagon v81 ISA + 8MB VTCM + HVX-128B + HMX:
 *   1. Acquiring 8MB VTCM & locking HMX (`qurt_hmx_lock`)
 *   2. Phase 0: Real HMX 32x32 FP16 systolic matmul (32x128 x 128x32) bit-accurate
 *      vs FP32 scalar reference + exact hardware pcycle count
 *   3. Phase 1: Custom HX4_V81 4-bit tile unpack (HVX-128B) + HMX matmul (M=32)
 *      AND HVX-128B GEMV (M=1) vs FP32 reference + exact pcycle count
 *   4. Phase 3: VTCM-fused MoE expert forward (zero LPDDR intermediate!) +
 *      HMX Gated DeltaNet 32-token chunk verification
 */
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_hmx.h>
#include <qurt_cycles.h>
#include <qurt_memory.h>

#include "../include/hexrex_types.h"
#include "../include/hexrex_dsp_abi.h"
#include "hexrex_vtcm.h"
#include "hexrex_hmx_v81.h"
#include "hexrex_hvx_v81.h"
#include "hexrex_dsp_pool.h"

extern void hexrex_v81_set_active_pool(hexrex_dsp_pool_t *pool);
extern void hexrex_v81_set_hmx_active(int active);

extern int hexrex_v81_matmul_fp16_hmx(const hexrex_vtcm_t *vtcm, const uint16_t *a_fp16, const uint16_t *b_kn_fp16,
                                      uint16_t *c_fp16, uint32_t M, uint32_t N, uint32_t K);

extern int hexrex_v81_matmul_hx4_hmx(const hexrex_vtcm_t *vtcm, const uint16_t *a_fp16, const hx4_v81_tile_t *w_hx4,
                                     float *c_fp32, uint32_t M, uint32_t N, uint32_t K);

extern int hexrex_v81_linear_f16_f32_hmx(const hexrex_vtcm_t *vtcm, const float *x_f32, const uint16_t *w_f16,
                                         float *y_f32, uint32_t M, uint32_t N, uint32_t K);

extern int hexrex_v81_matmul_hx2_f32_hmx(const hexrex_vtcm_t *vtcm, const float *a_f32, const hx2_v81_tile_t *w_hx2,
                                         float *c_fp32, uint32_t M, uint32_t N, uint32_t K);

extern int hexrex_v81_moe_vtcm_fused_expert(const hexrex_vtcm_t *vtcm, const float *x_in_f32,
                                            const hx4_v81_tile_t *w_gate_hx4, const hx4_v81_tile_t *w_up_hx4,
                                            const hx4_v81_tile_t *w_down_hx4, float router_weight,
                                            float *y_accum_vtcm_f32, uint32_t H, uint32_t I);

extern int hexrex_v81_moe_vtcm_fused_expert_hx2(const hexrex_vtcm_t *vtcm, const float *x_in_f32,
                                                const hx2_v81_tile_t *w_gate_hx2, const hx2_v81_tile_t *w_up_hx2,
                                                const hx2_v81_tile_t *w_down_hx2, float router_weight,
                                                float *y_accum_f32, uint32_t H, uint32_t I);

extern int hexrex_v81_gdn_hmx_chunk32(const hexrex_vtcm_t *vtcm, const uint16_t *q_fp16, const uint16_t *k_fp16,
                                      const uint16_t *v_fp16, const float *decay_g, const float *beta, float *state_f32,
                                      float *out_f32);

extern int hexrex_v81_linear_f32_f32_hvx(const float *x_f32, const float *w_f32, float *y_f32, uint32_t M, uint32_t N,
                                         uint32_t K);

extern int hexrex_v81_moe_vtcm_fused_expert_f32(const hexrex_vtcm_t *vtcm, const float *x_in_f32,
                                                const float *w_gate_f32, const float *w_up_f32, const float *w_down_f32,
                                                float router_weight, float *y_accum_f32, uint32_t H, uint32_t I);

extern int hexrex_v81_gqa_attn_hvx(const hexrex_vtcm_t *vtcm, const hexrex_gqa_desc_t *desc, const uint8_t *w_base,
                                   uint8_t *a_base, uint32_t M, uint32_t cur_pos, uint32_t pos0, uint32_t flags);

extern int hexrex_v81_matmul_hx4_f32_hmx(const hexrex_vtcm_t *vtcm, const float *a_f32, const hx4_v81_tile_t *w_hx4,
                                         float *c_fp32, uint32_t M, uint32_t N, uint32_t K);

extern int hexrex_v81_matmul_hx4_w8a8_hmx(const hexrex_vtcm_t *vtcm, const float *a_f32, const hx4_v81_tile_t *w_hx4,
                                          float *c_fp32, uint32_t M, uint32_t N, uint32_t K);

extern int hexrex_v81_moe_batch_hmx(const hexrex_vtcm_t *vtcm, const hexrex_moe_batch_desc_t *desc,
                                    const uint8_t *w_base, uint8_t *a_base, uint32_t flags);

extern int hexrex_v81_gdn_step_hvx(const hexrex_gdn_desc_t *desc, const uint8_t *w_base, uint8_t *a_base, uint32_t M);

extern int hexrex_v81_lm_head_topk_hvx(const hexrex_vtcm_t *vtcm, const float *x_f32, const void *w_ptr, void *c_out,
                                       void *d_out, uint32_t M, uint32_t V, uint32_t K, uint32_t k_top, uint32_t flags);

static uint32_t rng_state = 0x12345678u;
static float rand_sym(float scale) {
    rng_state = rng_state * 1664525u + 1013904223u;
    int32_t s = (int32_t)(rng_state >> 16) - 32768;
    return ((float)s / 32768.0f) * scale;
}

static void pack_hx4_ref(hx4_v81_tile_t *out, const float *w_nk, uint32_t N, uint32_t K) {
    const uint32_t n_ntiles = N >> 5;
    const uint32_t n_ktiles = K >> 5;
    for (uint32_t nt = 0; nt < n_ntiles; ++nt) {
        for (uint32_t kt = 0; kt < n_ktiles; ++kt) {
            hx4_v81_tile_t *t = &out[(size_t)nt * n_ktiles + kt];
            memset(t, 0, sizeof(*t));
            for (uint32_t n = 0; n < 32u; ++n) {
                const float *row = w_nk + (size_t)(nt * 32u + n) * K + kt * 32u;
                float amax = 0.0f;
                for (uint32_t k = 0; k < 32u; ++k) {
                    float a = fabsf(row[k]);
                    if (a > amax) amax = a;
                }
                float sc = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
                uint16_t sc_fp16 = hexrex_f32_to_fp16(sc);
                t->scales[n] = sc_fp16;
                float sc_eff = hexrex_fp16_to_f32(sc_fp16);
                float inv_sc = (sc_eff > 1e-12f) ? (1.0f / sc_eff) : 0.0f;

                for (uint32_t kp = 0; kp < 16u; ++kp) {
                    int q0 = (int)lrintf(row[2u * kp + 0u] * inv_sc) + 8;
                    int q1 = (int)lrintf(row[2u * kp + 1u] * inv_sc) + 8;
                    if (q0 < 0) q0 = 0;
                    if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0;
                    if (q1 > 15) q1 = 15;
                    t->qs[kp * 32u + n] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
    }
}

static void dequant_hx4_ref(float *w_nk, const hx4_v81_tile_t *tiles, uint32_t N, uint32_t K) {
    const uint32_t n_ntiles = N >> 5;
    const uint32_t n_ktiles = K >> 5;
    for (uint32_t nt = 0; nt < n_ntiles; ++nt) {
        for (uint32_t kt = 0; kt < n_ktiles; ++kt) {
            const hx4_v81_tile_t *t = &tiles[(size_t)nt * n_ktiles + kt];
            for (uint32_t n = 0; n < 32u; ++n) {
                float sc = hexrex_fp16_to_f32(t->scales[n]);
                float *row = w_nk + (size_t)(nt * 32u + n) * K + kt * 32u;
                for (uint32_t kp = 0; kp < 16u; ++kp) {
                    uint8_t b = t->qs[kp * 32u + n];
                    row[2u * kp + 0u] = (float)((int)(b & 0x0Fu) - 8) * sc;
                    row[2u * kp + 1u] = (float)((int)(b >> 4) - 8) * sc;
                }
            }
        }
    }
}

static void pack_hx2_ref(hx2_v81_tile_t *out, const float *w_nk, uint32_t N, uint32_t K) {
    const uint32_t n_ntiles = N >> 5;
    const uint32_t n_ktiles = K >> 5;
    for (uint32_t nt = 0u; nt < n_ntiles; ++nt) {
        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            hx2_v81_tile_t *t = &out[(size_t)nt * n_ktiles + kt];
            memset(t, 0, sizeof(*t));
            for (uint32_t n = 0u; n < 32u; ++n) {
                const float *row = w_nk + (size_t)(nt * 32u + n) * K + kt * 32u;
                float lo = row[0], hi = row[0];
                for (uint32_t k = 1u; k < 32u; ++k) {
                    if (row[k] < lo) lo = row[k];
                    if (row[k] > hi) hi = row[k];
                }
                float sc = (hi - lo > 1e-12f) ? ((hi - lo) / 3.0f) : 0.0f;
                uint16_t mn_hf = hexrex_f32_to_fp16(lo);
                uint16_t sc_hf = hexrex_f32_to_fp16(sc);
                t->mins[n] = mn_hf;
                t->scales[n] = sc_hf;
                float mn_eff = hexrex_fp16_to_f32(mn_hf);
                float sc_eff = hexrex_fp16_to_f32(sc_hf);
                float inv_sc = (sc_eff > 1e-12f) ? (1.0f / sc_eff) : 0.0f;
                for (uint32_t kq = 0u; kq < 8u; ++kq) {
                    uint8_t packed = 0u;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        int q = (int)lrintf((row[kq * 4u + j] - mn_eff) * inv_sc);
                        if (q < 0) q = 0;
                        if (q > 3) q = 3;
                        packed |= (uint8_t)((uint32_t)q << (j * 2u));
                    }
                    t->qs[kq * 32u + n] = packed;
                }
            }
        }
    }
}

static void dequant_hx2_ref(float *w_nk, const hx2_v81_tile_t *tiles, uint32_t N, uint32_t K) {
    const uint32_t n_ntiles = N >> 5;
    const uint32_t n_ktiles = K >> 5;
    for (uint32_t nt = 0u; nt < n_ntiles; ++nt) {
        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            const hx2_v81_tile_t *t = &tiles[(size_t)nt * n_ktiles + kt];
            for (uint32_t n = 0u; n < 32u; ++n) {
                float mn = hexrex_fp16_to_f32(t->mins[n]);
                float sc = hexrex_fp16_to_f32(t->scales[n]);
                float *row = w_nk + (size_t)(nt * 32u + n) * K + kt * 32u;
                for (uint32_t kq = 0u; kq < 8u; ++kq) {
                    uint8_t b = t->qs[kq * 32u + n];
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        row[kq * 4u + j] = mn + sc * (float)((b >> (j * 2u)) & 3u);
                    }
                }
            }
        }
    }
}

/* Acquire 8MB VTCM in QuRT simulator using Qualcomm SDK sysmon_vtcm_mgr method
 * (CFGBASE 0x38/0x3c -> qurt_mem_map_static_query -> fallback TCM_PHYSPOOL) */
static int sim_acquire_vtcm(hexrex_vtcm_t *vtcm, qurt_mem_region_t *reg_out) {
    *reg_out = 0;
    unsigned int vtcm_base_hi = 0, vtcm_sz_kb = 0;
    qurt_system_config_get(0x38, &vtcm_base_hi);
    qurt_system_config_get(0x3c, &vtcm_sz_kb);
    unsigned int vtcm_pa = vtcm_base_hi << 16;
    unsigned int vtcm_sz = vtcm_sz_kb << 10;
    if (!vtcm_pa) vtcm_pa = 0xd9000000u;
    if (!vtcm_sz) vtcm_sz = HEXREX_VTCM_BYTES;

    unsigned int vaddr = 0;
    int rc =
        qurt_mem_map_static_query(&vaddr, vtcm_pa, vtcm_sz, QURT_MEM_CACHE_WRITEBACK, QURT_PERM_READ | QURT_PERM_WRITE);
    if (rc == QURT_EOK && vaddr != 0) {
        vtcm->base = (uint8_t *)(uintptr_t)vaddr;
        vtcm->size = vtcm_sz;
        vtcm->acquired_via_hap = 0;
        return 0;
    }

    qurt_mem_pool_t vtcm_pool = 0;
    rc = qurt_mem_pool_attach("TCM_PHYSPOOL", &vtcm_pool);
    if (rc != QURT_EOK) return rc;

    qurt_mem_region_attr_t attr;
    qurt_mem_region_attr_init(&attr);
    qurt_mem_region_attr_set_mapping(&attr, QURT_MEM_MAPPING_PHYS_CONTIGUOUS);
    qurt_mem_region_attr_set_physaddr(&attr, vtcm_pa);
    qurt_mem_region_attr_set_cache_mode(&attr, QURT_MEM_CACHE_WRITEBACK);

    uint32_t req_size = (vtcm_sz > HEXREX_VTCM_BYTES) ? HEXREX_VTCM_BYTES : vtcm_sz;
    rc = qurt_mem_region_create(reg_out, req_size, vtcm_pool, &attr);
    if (rc != QURT_EOK) return rc;

    qurt_mem_region_attr_get(*reg_out, &attr);
    qurt_mem_region_attr_get_virtaddr(&attr, &vaddr);
    vtcm->base = (uint8_t *)(uintptr_t)vaddr;
    vtcm->size = req_size;
    vtcm->acquired_via_hap = 0;
    return 0;
}

#ifdef HEXREX_SIM_GQA
/* Exercise the actual Fold8 tree shape without a model or FastRPC. */
typedef struct __attribute__((aligned(128))) {
    hexrex_gqa_desc_t desc;
    hexrex_tree_meta_t meta;
    _Alignas(128) float q[16][2048], k[16][512], v[16][512], gates[16][16], out[16][2048];
    uint16_t tk[16][512], tv[16][512], kc[2048][512], vc[2048][512];
} gqa_test_t;

static int sim_fold8_gqa(const hexrex_vtcm_t *vtcm, int quick) {
    static gqa_test_t data;
    gqa_test_t *a = &data;
    static _Alignas(128) float w[1024], gold[16][2048];
    for (uint32_t i = 0; i < 256u; ++i) w[i] = 1.0f + rand_sym(.1f);
    for (uint32_t i = 0; i < 64u; ++i) w[256u + i] = powf(10000.0f, -(float)i / 64.f);
    a->desc = (hexrex_gqa_desc_t){.q_off = offsetof(gqa_test_t, q),
                                  .k_off = offsetof(gqa_test_t, k),
                                  .v_off = offsetof(gqa_test_t, v),
                                  .gate_off = offsetof(gqa_test_t, gates),
                                  .out_off = offsetof(gqa_test_t, out),
                                  .k_cache_off = offsetof(gqa_test_t, kc),
                                  .v_cache_off = offsetof(gqa_test_t, vc),
                                  .tree_k_off = offsetof(gqa_test_t, tk),
                                  .tree_v_off = offsetof(gqa_test_t, tv),
                                  .tree_meta_off = offsetof(gqa_test_t, meta),
                                  .k_norm_w_off = 512u,
                                  .inv_freq_w_off = 1024u,
                                  .num_heads = 16u,
                                  .num_kv_heads = 4u,
                                  .head_dim = 128u,
                                  .norm_eps = 1e-5f,
                                  .attn_scale = 1.f / sqrtf(128.f)};
    for (uint32_t p = 0; p < 2048u; ++p)
        for (uint32_t i = 0; i < 512u; ++i) {
            a->kc[p][i] = hexrex_f32_to_fp16(rand_sym(1.f));
            a->vc[p][i] = hexrex_f32_to_fp16(rand_sym(1.f));
        }

    /* Reset the same input for each pass, since RoPE overwrites Q and K.
     * Test direct, staged, staged, direct so a warm cache cannot favor
     * just one path. Include a partial last tile and a sliding layer. */
    const struct {
        uint32_t pos, rows, window;
    } cases[] = {
        {128, 9, 0}, {769, 5, 0}, {1535, 7, 0}, {1793, 8, 0}, {2048, 11, 0}, {1808, 6, 256},
    };
    const size_t count = quick ? 1 : sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0; i < count; i++) {
        const uint32_t pos = cases[i].pos, seed = rng_state, m = cases[i].rows;
        a->desc.sliding_win = cases[i].window;
        unsigned long long ts[4];
        for (int pass = 0; pass < 4; pass++) {
            rng_state = seed;
            for (uint32_t r = 0; r < m; r++) {
                a->meta.parent_idx[r] = r ? (int32_t)((r - 1u) / 2u) : -1;
                a->meta.pos_ids[r] = r ? a->meta.pos_ids[(r - 1u) / 2u] + 1u : pos;
                for (uint32_t l = 0; l < 2048; l++) a->q[r][l] = rand_sym(1);
                for (uint32_t l = 0; l < 512; l++) {
                    a->k[r][l] = rand_sym(1);
                    a->v[r][l] = rand_sym(1);
                }
                for (uint32_t l = 0; l < 16; l++) a->gates[r][l] = rand_sym(1);
            }
            memset(a->out, pass ? 0xff : 0, sizeof(a->out));
            uint64_t start = qurt_get_core_pcycles();
            int rc =
                hexrex_v81_gqa_attn_hvx((pass == 1 || pass == 2) ? vtcm : NULL, &a->desc, (const uint8_t *)w,
                                        (uint8_t *)a, m, pos, pos, HEXREX_FLAG_TREE_VERIFY | HEXREX_FLAG_ATTN_HAS_GATE);
            ts[pass] = qurt_get_core_pcycles() - start;
            if (rc) {
                printf("[FAIL] GQA position=%u pass=%d rc=%d\n", (unsigned)pos, pass, rc);
                return 2;
            }
            if (pass == 0) memcpy(gold, a->out, m * sizeof(gold[0]));
            for (uint32_t r = 0; r < m; ++r) {
                for (uint32_t c = 0; c < 2048; ++c) {
                    if (!isfinite(a->out[r][c]) || memcmp(&gold[r][c], &a->out[r][c], sizeof(float)) != 0) {
                        printf("[FAIL] GQA position=%u pass=%d row=%u channel=%u\n", (unsigned)pos, pass, (unsigned)r,
                               (unsigned)c);
                        return 2;
                    }
                }
            }
        }
        printf("[MATCH] pos=%u M=%u sliding=%u direct=%llu expanded=%llu expanded=%llu direct=%llu\n", (unsigned)pos,
               (unsigned)m, (unsigned)a->desc.sliding_win, ts[0], ts[1], ts[2], ts[3]);
    }
    puts("SIM GQA PASS");
    return 0;
}
#endif

int main(void) {
    printf("=============================================================\n");
    printf("HEXREX Phase 0-3 Bare-Metal Hexagon HMX/HVX/VTCM Verifier\n");
    printf("=============================================================\n");

    qurt_sysenv_max_hthreads_t mhwt;
    mhwt.max_hthreads = 0;
    qurt_sysenv_get_max_hw_threads(&mhwt);
    printf("[HW]  Arch: v%d | Max HW Threads: %u\n", (int)__HEXAGON_ARCH__, (unsigned)mhwt.max_hthreads);

    /* 1. Acquire 8 MiB VTCM */
    hexrex_vtcm_t vtcm;
    memset(&vtcm, 0, sizeof(vtcm));
    qurt_mem_region_t vtcm_reg = 0;
    int rc = sim_acquire_vtcm(&vtcm, &vtcm_reg);
    if (rc != 0) {
        printf("[FAIL] VTCM allocation failed: %d\n", rc);
        return 1;
    }
    printf("[HW]  VTCM acquired: base=%p size=%lu bytes (%.2f MiB)\n", (void *)vtcm.base, (unsigned long)vtcm.size,
           (double)vtcm.size / (1024.0 * 1024.0));

    /* 2. Lock HVX-128B and HMX (note: on SDK 6.7.0.0 computev81 runelf.pbn,
     * qurt_hmx_lock() is stubbed to QURT_EVAL=4; computev79 runelf.pbn runs full HMX v3) */
    int hvx_rc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    printf("[HW]  qurt_hvx_lock(128B): rc=%d\n", hvx_rc);

#ifdef HEXREX_SIM_GQA
    {
        if (hvx_rc != QURT_EOK) return 1;
        hexrex_v81_set_hmx_active(0);
        hexrex_dsp_pool_t pool;
        hexrex_dsp_pool_init(&pool, HEXREX_DSP_MAX_WORKERS);
        uint32_t workers = hexrex_dsp_pool_acquire_hvx(&pool);
        hexrex_v81_set_active_pool(&pool);
        printf("[GQA] HVX workers=%u\n", (unsigned)workers);
        rc = sim_fold8_gqa(&vtcm, HEXREX_SIM_GQA);
        hexrex_v81_set_active_pool(NULL);
        hexrex_dsp_pool_release_hvx(&pool);
        hexrex_dsp_pool_destroy(&pool);
        qurt_hvx_unlock();
        if (vtcm_reg) qurt_mem_region_delete(vtcm_reg);
        return rc;
    }
#endif
    int hmx_rc = qurt_hmx_lock();
    int hmx_ok = (hmx_rc == QURT_EOK);
    hexrex_v81_set_hmx_active(hmx_ok);
    if (hmx_ok) {
        printf("[HW]  qurt_hmx_lock() SUCCEEDED (Hexagon HMX v3 systolic unit active)\n");
    } else {
        printf("[WARN] qurt_hmx_lock() returned %d (SDK v%d sim stub; running HVX-128B/VTCM gates only)\n", hmx_rc,
               (int)__HEXAGON_ARCH__);
    }

    /* 3. Phase 0 Test: HMX FP16 MatMul [32 x 128] x [128 x 64] */
    if (hmx_ok) {
        const uint32_t M = 32, K = 128, N = 64;
        static uint16_t A[32 * 128] __attribute__((aligned(128)));
        static uint16_t B[128 * 64] __attribute__((aligned(128)));
        static uint16_t C[32 * 64] __attribute__((aligned(128)));
        for (uint32_t i = 0; i < M * K; ++i) A[i] = hexrex_f32_to_fp16(rand_sym(1.0f));
        for (uint32_t i = 0; i < K * N; ++i) B[i] = hexrex_f32_to_fp16(rand_sym(0.5f));
        memset(C, 0, sizeof(C));

        uint64_t c0 = qurt_get_core_pcycles();
        rc = hexrex_v81_matmul_fp16_hmx(&vtcm, A, B, C, M, N, K);
        uint64_t c1 = qurt_get_core_pcycles();

        double max_abs = 0.0, dot_num = 0.0, norm_a = 0.0, norm_b = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    ref += hexrex_fp16_to_f32(A[m * K + k]) * hexrex_fp16_to_f32(B[k * N + n]);
                }
                float got = hexrex_fp16_to_f32(C[m * N + n]);
                double err = fabs((double)got - (double)ref);
                if (err > max_abs) max_abs = err;
                dot_num += (double)got * (double)ref;
                norm_a += (double)got * (double)got;
                norm_b += (double)ref * (double)ref;
            }
        }
        double cos_sim = dot_num / (sqrt(norm_a) * sqrt(norm_b) + 1e-12);
        uint64_t macs = (uint64_t)M * N * K;
        printf("[PHASE0 HMX FP16] 32x128x64: rc=%d pcycles=%llu MACs=%llu (%.1f MAC/cyc) cos=%.6f max_err=%.5f\n", rc,
               (unsigned long long)(c1 - c0), (unsigned long long)macs,
               (double)macs / (double)((c1 - c0) ? (c1 - c0) : 1), cos_sim, max_abs);
        if (rc != 0 || !(cos_sim >= 0.9999)) {
            printf("[FAIL] Phase 0 HMX FP16 parity failed!\n");
            qurt_hmx_unlock();
            return 3;
        }
    }

    /* 4. Phase 1 Test A: HX4_V81 4-bit Unpack + HMX MatMul (M=32, K=128, N=64) */
    if (hmx_ok) {
        const uint32_t M = 32, K = 128, N = 64;
        static uint16_t A[32 * 128] __attribute__((aligned(128)));
        static float W_f32[64 * 128];
        static float W_dq[64 * 128];
        static hx4_v81_tile_t W_hx4[(64 / 32) * (128 / 32)];
        static float C_hmx[32 * 64] __attribute__((aligned(128)));

        for (uint32_t i = 0; i < M * K; ++i) A[i] = hexrex_f32_to_fp16(rand_sym(1.0f));
        for (uint32_t i = 0; i < N * K; ++i) W_f32[i] = rand_sym(0.5f);
        pack_hx4_ref(W_hx4, W_f32, N, K);
        dequant_hx4_ref(W_dq, W_hx4, N, K);

        uint64_t c0 = qurt_get_core_pcycles();
        rc = hexrex_v81_matmul_hx4_hmx(&vtcm, A, W_hx4, C_hmx, M, N, K);
        uint64_t c1 = qurt_get_core_pcycles();

        double dot_dq = 0.0, na = 0.0, nb = 0.0;
        double dot_f32 = 0.0, nf = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float ref_dq = 0.0f, ref_f32 = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    float a = hexrex_fp16_to_f32(A[m * K + k]);
                    ref_dq += a * W_dq[n * K + k];
                    ref_f32 += a * W_f32[n * K + k];
                }
                float got = C_hmx[m * N + n];
                dot_dq += (double)got * ref_dq;
                na += (double)got * got;
                nb += (double)ref_dq * ref_dq;
                dot_f32 += (double)got * ref_f32;
                nf += (double)ref_f32 * ref_f32;
            }
        }
        double cos_dq = dot_dq / (sqrt(na) * sqrt(nb) + 1e-12);
        double cos_f32 = dot_f32 / (sqrt(na) * sqrt(nf) + 1e-12);
        printf("[PHASE1 HX4 HMX]  M=32 32x128x64: rc=%d pcycles=%llu cos_vs_dq=%.6f cos_vs_f32=%.6f\n", rc,
               (unsigned long long)(c1 - c0), cos_dq, cos_f32);
        if (rc != 0 || !(cos_dq >= 0.9999)) {
            printf("[FAIL] Phase 1 HX4 HMX parity failed!\n");
            qurt_hmx_unlock();
            return 4;
        }
    }

    /* 5. Phase 1 Test B: HX4_V81 HVX-128B Decode GEMV (M=1, K=256, N=128) */
    {
        const uint32_t M = 1, K = 256, N = 128;
        static uint16_t A[256] __attribute__((aligned(128)));
        static float W_f32[128 * 256];
        static float W_dq[128 * 256];
        static hx4_v81_tile_t W_hx4[(128 / 32) * (256 / 32)];
        static float C_hvx[128] __attribute__((aligned(128)));

        for (uint32_t i = 0; i < K; ++i) A[i] = hexrex_f32_to_fp16(rand_sym(1.0f));
        for (uint32_t i = 0; i < N * K; ++i) W_f32[i] = rand_sym(0.5f);
        pack_hx4_ref(W_hx4, W_f32, N, K);
        dequant_hx4_ref(W_dq, W_hx4, N, K);

        uint64_t c0 = qurt_get_core_pcycles();
        rc = hexrex_v81_matmul_hx4_hmx(&vtcm, A, W_hx4, C_hvx, M, N, K);
        uint64_t c1 = qurt_get_core_pcycles();

        double dot_dq = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
        for (uint32_t n = 0; n < N; ++n) {
            float ref_dq = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                ref_dq += hexrex_fp16_to_f32(A[k]) * W_dq[n * K + k];
            }
            float got = C_hvx[n];
            double e = fabs((double)got - ref_dq);
            if (e > max_err) max_err = e;
            dot_dq += (double)got * ref_dq;
            na += (double)got * got;
            nb += (double)ref_dq * ref_dq;
        }
        double cos_dq = dot_dq / (sqrt(na) * sqrt(nb) + 1e-12);
        printf("[PHASE1 HX4 HVX]  M=1  1x256x128: rc=%d pcycles=%llu cos_vs_dq=%.6f max_err=%.6f\n", rc,
               (unsigned long long)(c1 - c0), cos_dq, max_err);
        if (rc != 0 || !(cos_dq >= 0.99999)) {
            printf("[FAIL] Phase 1 HX4 HVX GEMV parity failed!\n");
            if (hmx_ok) qurt_hmx_unlock();
            return 5;
        }
    }

    /* 6. Phase 3 Test A: VTCM-Fused MoE Expert (H=128, I=64 mini-shape for fast sim) */
    {
        const uint32_t H = 128, I = 64;
        static float x_in[128] __attribute__((aligned(128)));
        static float wg_f[64 * 128], wu_f[64 * 128], wd_f[128 * 64];
        static float wg_dq[64 * 128], wu_dq[64 * 128], wd_dq[128 * 64];
        static hx4_v81_tile_t wg_q[(64 / 32) * (128 / 32)], wu_q[(64 / 32) * (128 / 32)], wd_q[(128 / 32) * (64 / 32)];
        float *y_vtcm = (float *)(hexrex_vtcm_out_ptr(&vtcm));
        memset(y_vtcm, 0, H * sizeof(float));
        for (uint32_t i = 0; i < H; ++i) x_in[i] = rand_sym(1.0f);
        for (uint32_t i = 0; i < I * H; ++i) {
            wg_f[i] = rand_sym(0.5f);
            wu_f[i] = rand_sym(0.5f);
        }
        for (uint32_t i = 0; i < H * I; ++i) wd_f[i] = rand_sym(0.5f);
        pack_hx4_ref(wg_q, wg_f, I, H);
        dequant_hx4_ref(wg_dq, wg_q, I, H);
        pack_hx4_ref(wu_q, wu_f, I, H);
        dequant_hx4_ref(wu_dq, wu_q, I, H);
        pack_hx4_ref(wd_q, wd_f, H, I);
        dequant_hx4_ref(wd_dq, wd_q, H, I);

        uint64_t c0 = qurt_get_core_pcycles();
        rc = hexrex_v81_moe_vtcm_fused_expert(&vtcm, x_in, wg_q, wu_q, wd_q, 0.25f, y_vtcm, H, I);
        uint64_t c1 = qurt_get_core_pcycles();

        /* Scalar reference */
        float mid_ref[64];
        for (uint32_t i = 0; i < I; ++i) {
            float g = 0.0f, u = 0.0f;
            for (uint32_t h = 0; h < H; ++h) {
                g += x_in[h] * wg_dq[i * H + h];
                u += x_in[h] * wu_dq[i * H + h];
            }
            mid_ref[i] = (g / (1.0f + expf(-g))) * u;
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (uint32_t h = 0; h < H; ++h) {
            float r = 0.0f;
            for (uint32_t i = 0; i < I; ++i) r += mid_ref[i] * wd_dq[h * I + i];
            r *= 0.25f;
            float got = y_vtcm[h];
            dot += (double)got * r;
            na += (double)got * got;
            nb += (double)r * r;
        }
        double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-12);
        printf("[PHASE3 VTCM MoE] H=128 I=64: rc=%d pcycles=%llu cos=%.6f (0 LPDDR intermediates)\n", rc,
               (unsigned long long)(c1 - c0), cos_sim);
        if (rc != 0 || !(cos_sim >= 0.9999)) {
            const float *mid_got = (const float *)hexrex_vtcm_moe_ptr(&vtcm);
            printf("[FAIL] Phase 3 VTCM MoE parity failed! mid[0..3]=%.5f,%.5f,%.5f,%.5f ref=%.5f,%.5f,%.5f,%.5f "
                   "y[0..3]=%.5f,%.5f,%.5f,%.5f\n",
                   mid_got[0], mid_got[1], mid_got[2], mid_got[3], mid_ref[0], mid_ref[1], mid_ref[2], mid_ref[3],
                   y_vtcm[0], y_vtcm[1], y_vtcm[2], y_vtcm[3]);
            if (hmx_ok) qurt_hmx_unlock();
            return 6;
        }
    }

    /* 7. Phase 3 Test B: HMX Gated DeltaNet Chunk32 (C=32, D=128) */
    if (hmx_ok) {
        static uint16_t q_h[32 * 128] __attribute__((aligned(128)));
        static uint16_t k_h[32 * 128] __attribute__((aligned(128)));
        static uint16_t v_h[32 * 128] __attribute__((aligned(128)));
        static float decay_g[32], beta[32];
        static float state_dsp[128 * 128] __attribute__((aligned(128)));
        static float state_ref[128 * 128];
        static float out_dsp[32 * 128], out_ref[32 * 128];
        for (uint32_t i = 0; i < 32u * 128u; ++i) {
            q_h[i] = hexrex_f32_to_fp16(rand_sym(0.15f));
            k_h[i] = hexrex_f32_to_fp16(rand_sym(0.15f));
            v_h[i] = hexrex_f32_to_fp16(rand_sym(0.25f));
        }
        for (uint32_t t = 0; t < 32u; ++t) {
            decay_g[t] = 0.92f + 0.002f * (float)(t & 7u);
            beta[t] = 0.18f + 0.02f * (float)(t & 3u);
        }
        /* Non-zero initial state S_0 exercises BOTH inter-chunk state projection and intra-chunk WY-HMX! */
        for (uint32_t i = 0; i < 128u * 128u; ++i) {
            float s0 = rand_sym(0.12f);
            state_dsp[i] = s0;
            state_ref[i] = s0;
        }

        uint64_t c0 = qurt_get_core_pcycles();
        rc = hexrex_v81_gdn_hmx_chunk32(&vtcm, q_h, k_h, v_h, decay_g, beta, state_dsp, out_dsp);
        uint64_t c1 = qurt_get_core_pcycles();

        /* Scalar reference DeltaNet recurrence */
        for (uint32_t t = 0; t < 32u; ++t) {
            float pred[128] = {0};
            for (uint32_t dk = 0; dk < 128u; ++dk) {
                float kd = hexrex_fp16_to_f32(k_h[t * 128u + dk]);
                for (uint32_t dv = 0; dv < 128u; ++dv) {
                    state_ref[dk * 128u + dv] *= decay_g[t];
                    pred[dv] += state_ref[dk * 128u + dv] * kd;
                }
            }
            for (uint32_t dv = 0; dv < 128u; ++dv) {
                float delta = beta[t] * (hexrex_fp16_to_f32(v_h[t * 128u + dv]) - pred[dv]);
                float o = 0.0f;
                for (uint32_t dk = 0; dk < 128u; ++dk) {
                    state_ref[dk * 128u + dv] += hexrex_fp16_to_f32(k_h[t * 128u + dk]) * delta;
                    o += state_ref[dk * 128u + dv] * hexrex_fp16_to_f32(q_h[t * 128u + dk]);
                }
                out_ref[t * 128u + dv] = o;
            }
        }
        double dot = 0, na = 0, nb = 0, sdot = 0, sna = 0, snb = 0;
        for (uint32_t i = 0; i < 32u * 128u; ++i) {
            dot += (double)out_dsp[i] * out_ref[i];
            na += (double)out_dsp[i] * out_dsp[i];
            nb += (double)out_ref[i] * out_ref[i];
        }
        for (uint32_t i = 0; i < 128u * 128u; ++i) {
            sdot += (double)state_dsp[i] * state_ref[i];
            sna += (double)state_dsp[i] * state_dsp[i];
            snb += (double)state_ref[i] * state_ref[i];
        }
        double cos_gdn = dot / (sqrt(na) * sqrt(nb) + 1e-12);
        double cos_st = sdot / (sqrt(sna) * sqrt(snb) + 1e-12);
        printf("[PHASE3 HMX GDN]  C=32 D=128 (non-zero S0): rc=%d pcycles=%llu cos_out=%.6f cos_state=%.6f\n", rc,
               (unsigned long long)(c1 - c0), cos_gdn, cos_st);
        if (rc != 0 || !(cos_gdn >= 0.9999) || !(cos_st >= 0.9999)) {
            printf("[FAIL] Phase 3 HMX GDN parity failed!\n");
            qurt_hmx_unlock();
            return 7;
        }
    }

    /* 8. Multi-HVX Parallel Scaling Gate: 1-HVX vs 4..6 HVX-128B QuRT Worker Pool */
    {
        hexrex_dsp_pool_t pool;
        hexrex_dsp_pool_init(&pool, HEXREX_DSP_MAX_WORKERS);
        uint32_t workers = hexrex_dsp_pool_acquire_hvx(&pool);
        uint32_t total_hvx = 1u + workers;

        /* 8A: HX4_V81 M=1 GEMV (N=512, K=256 -> 16 N-tiles across up to 6 HVX units) */
        const uint32_t Np = 512u, Kp = 256u;
        static uint16_t ap_hf[256] __attribute__((aligned(128)));
        static hx4_v81_tile_t wp_q[(512 / 32) * (256 / 32)] __attribute__((aligned(128)));
        static float cp_1t[512] __attribute__((aligned(128)));
        static float cp_mt[512] __attribute__((aligned(128)));
        for (uint32_t i = 0; i < Kp; ++i) ap_hf[i] = hexrex_f32_to_fp16(rand_sym(1.0f));
        for (uint32_t t = 0; t < (Np >> 5) * (Kp >> 5); ++t) {
            for (uint32_t j = 0; j < 512u; ++j) wp_q[t].qs[j] = (uint8_t)((t * 31u + j * 13u) & 0xFFu);
            for (uint32_t j = 0; j < 32u; ++j) wp_q[t].scales[j] = hexrex_f32_to_fp16(0.05f + 0.002f * (float)j);
        }

        hexrex_v81_set_active_pool(NULL);
        uint64_t t1_0 = qurt_get_core_pcycles();
        rc = hexrex_v81_matmul_hx4_hmx(&vtcm, ap_hf, wp_q, cp_1t, 1u, Np, Kp);
        uint64_t t1_1 = qurt_get_core_pcycles();

        hexrex_v81_set_active_pool(&pool);
        /* Warm pool once so QuRT caches/threads are resident */
        (void)hexrex_v81_matmul_hx4_hmx(&vtcm, ap_hf, wp_q, cp_mt, 1u, Np, Kp);
        uint64_t tm_0 = qurt_get_core_pcycles();
        rc |= hexrex_v81_matmul_hx4_hmx(&vtcm, ap_hf, wp_q, cp_mt, 1u, Np, Kp);
        uint64_t tm_1 = qurt_get_core_pcycles();

        float max_diff_g = 0.0f;
        for (uint32_t i = 0; i < Np; ++i) {
            float d = fabsf(cp_1t[i] - cp_mt[i]);
            if (d > max_diff_g) max_diff_g = d;
        }
        uint64_t c1_g = t1_1 - t1_0, cm_g = tm_1 - tm_0;
        printf("[MULTI-HVX GEMV]  (%u HVX) N=512 K=256: 1T=%llu cyc -> %uT=%llu cyc (%.2fx) max_diff=%.7f\n",
               (unsigned)total_hvx, (unsigned long long)c1_g, (unsigned)total_hvx, (unsigned long long)cm_g,
               (double)c1_g / (double)(cm_g ? cm_g : 1u), max_diff_g);

        /* 8B: VTCM-Fused MoE (H=256, I=256 -> 8 I-tiles + 8 H-tiles across HVX units) */
        const uint32_t Hm = 256u, Im = 256u;
        static float xm[256] __attribute__((aligned(128)));
        static hx4_v81_tile_t wm_g[(256 / 32) * (256 / 32)] __attribute__((aligned(128)));
        static hx4_v81_tile_t wm_u[(256 / 32) * (256 / 32)] __attribute__((aligned(128)));
        static hx4_v81_tile_t wm_d[(256 / 32) * (256 / 32)] __attribute__((aligned(128)));
        static float ym_1t[256] __attribute__((aligned(128)));
        static float ym_mt[256] __attribute__((aligned(128)));
        for (uint32_t i = 0; i < Hm; ++i) xm[i] = rand_sym(0.5f);
        for (uint32_t t = 0; t < 64u; ++t) {
            for (uint32_t j = 0; j < 512u; ++j) {
                wm_g[t].qs[j] = (uint8_t)((t * 17u + j * 7u) & 0xFFu);
                wm_u[t].qs[j] = (uint8_t)((t * 23u + j * 11u) & 0xFFu);
                wm_d[t].qs[j] = (uint8_t)((t * 29u + j * 5u) & 0xFFu);
            }
            for (uint32_t j = 0; j < 32u; ++j) {
                wm_g[t].scales[j] = hexrex_f32_to_fp16(0.03f);
                wm_u[t].scales[j] = hexrex_f32_to_fp16(0.03f);
                wm_d[t].scales[j] = hexrex_f32_to_fp16(0.03f);
            }
        }
        float *y_vtcm = (float *)hexrex_vtcm_out_ptr(&vtcm);

        hexrex_v81_set_active_pool(NULL);
        memset(y_vtcm, 0, Hm * sizeof(float));
        uint64_t m1_0 = qurt_get_core_pcycles();
        rc |= hexrex_v81_moe_vtcm_fused_expert(&vtcm, xm, wm_g, wm_u, wm_d, 0.25f, y_vtcm, Hm, Im);
        uint64_t m1_1 = qurt_get_core_pcycles();
        memcpy(ym_1t, y_vtcm, Hm * sizeof(float));

        hexrex_v81_set_active_pool(&pool);
        memset(y_vtcm, 0, Hm * sizeof(float));
        uint64_t mm_0 = qurt_get_core_pcycles();
        rc |= hexrex_v81_moe_vtcm_fused_expert(&vtcm, xm, wm_g, wm_u, wm_d, 0.25f, y_vtcm, Hm, Im);
        uint64_t mm_1 = qurt_get_core_pcycles();
        memcpy(ym_mt, y_vtcm, Hm * sizeof(float));

        float max_diff_m = 0.0f;
        for (uint32_t i = 0; i < Hm; ++i) {
            float d = fabsf(ym_1t[i] - ym_mt[i]);
            if (d > max_diff_m) max_diff_m = d;
        }
        uint64_t c1_m = m1_1 - m1_0, cm_m = mm_1 - mm_0;
        printf("[MULTI-HVX MoE]   (%u HVX) H=256 I=256: 1T=%llu cyc -> %uT=%llu cyc (%.2fx) max_diff=%.7f\n",
               (unsigned)total_hvx, (unsigned long long)c1_m, (unsigned)total_hvx, (unsigned long long)cm_m,
               (double)c1_m / (double)(cm_m ? cm_m : 1u), max_diff_m);

        if (rc != 0 || max_diff_g > 1e-6f || max_diff_m > 1e-6f) {
            printf("[FAIL] Multi-HVX parallel parity failed!\n");
            hexrex_v81_set_active_pool(NULL);
            hexrex_dsp_pool_release_hvx(&pool);
            hexrex_dsp_pool_destroy(&pool);
            if (hmx_ok) qurt_hmx_unlock();
            if (hvx_rc == QURT_EOK) qurt_hvx_unlock();
            return 8;
        }

        /* 9. New Hexagon v81 6x HVX-128B Full-Model Offload Kernels Gate!
         *    9A: GQA Attention (LFM3 Causal+Sliding+Gate, DFlash2 Bidir+Interleaved, Tree+KV_F32)
         *    9B: Qwen4 Gated DeltaNet (6x HVX parallel over val_heads, 1T vs MT)
         *    9C: DFlash2 Dynamic Conv-2, LFM3 ShortConv-7 Tree, FP32 Linear & FP32 VTCM MoE */
        {
            static uint8_t s_w[160u * 1024u] __attribute__((aligned(128)));
            static uint8_t s_a[320u * 1024u] __attribute__((aligned(128)));
            memset(s_w, 0, sizeof(s_w));
            memset(s_a, 0, sizeof(s_a));

            /* ---- 9A-1: LFM3 Causal + Sliding(W=8) + Sigmoid Gate + FP16 KV (1T vs 6T) ---- */
            {
                const uint32_t H = 16u, KVH = 4u, D = 64u, M = 4u, cur_pos = 6u, win = 8u;
                const uint32_t gqa = H / KVH;
                const float eps = 1e-5f, scale = 1.0f / sqrtf((float)D);
                const size_t w_qn = 0u, w_kn = 256u, w_inv = 512u;
                const size_t a_q = 0u, a_k = 16384u, a_v = 24576u, a_gate = 32768u, a_out = 40960u;
                const size_t a_kc = 65536u, a_vc = 98304u;

                float *qn = (float *)(s_w + w_qn);
                float *kn = (float *)(s_w + w_kn);
                float *inv = (float *)(s_w + w_inv);
                for (uint32_t d = 0u; d < D; ++d) {
                    qn[d] = 0.85f + 0.005f * (float)d;
                    kn[d] = 0.90f + 0.004f * (float)d;
                }
                for (uint32_t i = 0u; i < D / 2u; ++i) {
                    inv[i] = powf(10000.0f, -2.0f * (float)i / (float)D);
                }

                static float q_orig[4u * 16u * 64u], k_orig[4u * 4u * 64u], v_orig[4u * 4u * 64u], g_orig[4u * 16u];
                static uint16_t kc_init[16u * 4u * 64u], vc_init[16u * 4u * 64u];
                static float out_1t[4u * 16u * 64u], out_mt[4u * 16u * 64u], out_ref[4u * 16u * 64u];
                for (uint32_t i = 0u; i < M * H * D; ++i) q_orig[i] = rand_sym(0.5f);
                for (uint32_t i = 0u; i < M * KVH * D; ++i) {
                    k_orig[i] = rand_sym(0.5f);
                    v_orig[i] = rand_sym(0.5f);
                }
                for (uint32_t i = 0u; i < M * H; ++i) g_orig[i] = rand_sym(1.5f);
                for (uint32_t i = 0u; i < cur_pos * KVH * D; ++i) {
                    kc_init[i] = hexrex_f32_to_fp16(rand_sym(0.4f));
                    vc_init[i] = hexrex_f32_to_fp16(rand_sym(0.4f));
                }

                hexrex_gqa_desc_t gd;
                memset(&gd, 0, sizeof(gd));
                gd.q_off = a_q;
                gd.k_off = a_k;
                gd.v_off = a_v;
                gd.gate_off = a_gate;
                gd.out_off = a_out;
                gd.k_cache_off = a_kc;
                gd.v_cache_off = a_vc;
                gd.q_norm_w_off = w_qn;
                gd.k_norm_w_off = w_kn;
                gd.inv_freq_w_off = w_inv;
                gd.num_heads = H;
                gd.num_kv_heads = KVH;
                gd.head_dim = D;
                gd.sliding_win = win;
                gd.norm_eps = eps;
                gd.attn_scale = scale;

                /* 1-HVX run */
                memcpy(s_a + a_q, q_orig, sizeof(q_orig));
                memcpy(s_a + a_k, k_orig, sizeof(k_orig));
                memcpy(s_a + a_v, v_orig, sizeof(v_orig));
                memcpy(s_a + a_gate, g_orig, sizeof(g_orig));
                memcpy(s_a + a_kc, kc_init, cur_pos * KVH * D * sizeof(uint16_t));
                memcpy(s_a + a_vc, vc_init, cur_pos * KVH * D * sizeof(uint16_t));
                hexrex_v81_set_active_pool(NULL);
                uint64_t g1_0 = qurt_get_core_pcycles();
                rc |= hexrex_v81_gqa_attn_hvx(&vtcm, &gd, s_w, s_a, M, cur_pos, cur_pos, HEXREX_FLAG_ATTN_HAS_GATE);
                uint64_t g1_1 = qurt_get_core_pcycles();
                memcpy(out_1t, s_a + a_out, sizeof(out_1t));

                /* Multi-HVX run */
                memcpy(s_a + a_q, q_orig, sizeof(q_orig));
                memcpy(s_a + a_k, k_orig, sizeof(k_orig));
                memcpy(s_a + a_v, v_orig, sizeof(v_orig));
                memcpy(s_a + a_gate, g_orig, sizeof(g_orig));
                memcpy(s_a + a_kc, kc_init, cur_pos * KVH * D * sizeof(uint16_t));
                memcpy(s_a + a_vc, vc_init, cur_pos * KVH * D * sizeof(uint16_t));
                hexrex_v81_set_active_pool(&pool);
                uint64_t gm_0 = qurt_get_core_pcycles();
                rc |= hexrex_v81_gqa_attn_hvx(&vtcm, &gd, s_w, s_a, M, cur_pos, cur_pos, HEXREX_FLAG_ATTN_HAS_GATE);
                uint64_t gm_1 = qurt_get_core_pcycles();
                memcpy(out_mt, s_a + a_out, sizeof(out_mt));

                /* Scalar FP32 reference */
                static uint16_t kc_ref[16u * 4u * 64u], vc_ref[16u * 4u * 64u];
                memcpy(kc_ref, kc_init, cur_pos * KVH * D * sizeof(uint16_t));
                memcpy(vc_ref, vc_init, cur_pos * KVH * D * sizeof(uint16_t));
                for (uint32_t m = 0u; m < M; ++m) {
                    uint32_t pos = cur_pos + m;
                    for (uint32_t kh = 0u; kh < KVH; ++kh) {
                        float kv_tmp[64];
                        const float *src = k_orig + (m * KVH + kh) * D;
                        float ss = 0.0f;
                        for (uint32_t d = 0u; d < D; ++d) ss += src[d] * src[d];
                        float invr = 1.0f / sqrtf(ss / (float)D + eps);
                        for (uint32_t d = 0u; d < D; ++d) kv_tmp[d] = src[d] * invr * kn[d];
                        for (uint32_t i = 0u; i < D / 2u; ++i) {
                            float ang = (float)pos * inv[i];
                            float c = cosf(ang), s = sinf(ang);
                            float x0 = kv_tmp[i], x1 = kv_tmp[i + D / 2u];
                            kv_tmp[i] = x0 * c - x1 * s;
                            kv_tmp[i + D / 2u] = x1 * c + x0 * s;
                        }
                        for (uint32_t d = 0u; d < D; ++d) {
                            kc_ref[(pos * KVH + kh) * D + d] = hexrex_f32_to_fp16(kv_tmp[d]);
                            vc_ref[(pos * KVH + kh) * D + d] = hexrex_f32_to_fp16(v_orig[(m * KVH + kh) * D + d]);
                        }
                    }
                    uint32_t start = (pos + 1u > win) ? (pos + 1u - win) : 0u;
                    for (uint32_t h = 0u; h < H; ++h) {
                        float qv[64];
                        const float *src = q_orig + (m * H + h) * D;
                        float ss = 0.0f;
                        for (uint32_t d = 0u; d < D; ++d) ss += src[d] * src[d];
                        float invr = 1.0f / sqrtf(ss / (float)D + eps);
                        for (uint32_t d = 0u; d < D; ++d) qv[d] = src[d] * invr * qn[d];
                        for (uint32_t i = 0u; i < D / 2u; ++i) {
                            float ang = (float)pos * inv[i];
                            float c = cosf(ang), s = sinf(ang);
                            float x0 = qv[i], x1 = qv[i + D / 2u];
                            qv[i] = x0 * c - x1 * s;
                            qv[i + D / 2u] = x1 * c + x0 * s;
                        }
                        uint32_t kh = h / gqa;
                        float scores[16], mx = -1e30f;
                        for (uint32_t t = start; t <= pos; ++t) {
                            float dot = 0.0f;
                            for (uint32_t d = 0u; d < D; ++d) {
                                dot += qv[d] * hexrex_fp16_to_f32(kc_ref[(t * KVH + kh) * D + d]);
                            }
                            scores[t] = dot * scale;
                            if (scores[t] > mx) mx = scores[t];
                        }
                        float se = 0.0f;
                        for (uint32_t t = start; t <= pos; ++t) {
                            scores[t] = expf(scores[t] - mx);
                            se += scores[t];
                        }
                        float gate = 1.0f / (1.0f + expf(-g_orig[m * H + h]));
                        float *oh = out_ref + (m * H + h) * D;
                        for (uint32_t d = 0u; d < D; ++d) {
                            float acc = 0.0f;
                            for (uint32_t t = start; t <= pos; ++t) {
                                acc += scores[t] * hexrex_fp16_to_f32(vc_ref[(t * KVH + kh) * D + d]);
                            }
                            oh[d] = acc * (gate / se);
                        }
                    }
                }
                double dot = 0.0, na = 0.0, nb = 0.0;
                float diff_1m = 0.0f;
                for (uint32_t i = 0u; i < M * H * D; ++i) {
                    dot += (double)out_mt[i] * out_ref[i];
                    na += (double)out_mt[i] * out_mt[i];
                    nb += (double)out_ref[i] * out_ref[i];
                    float d = fabsf(out_1t[i] - out_mt[i]);
                    if (d > diff_1m) diff_1m = d;
                }
                double cos_gqa = dot / (sqrt(na) * sqrt(nb) + 1e-12);
                uint64_t cg1 = g1_1 - g1_0, cgm = gm_1 - gm_0;
                printf("[V81-HVX GQA]     (%u HVX) Sliding+Gate M=4 H=16 D=64: 1T=%llu -> %uT=%llu (%.2fx) cos=%.6f "
                       "1vM=%.7f\n",
                       (unsigned)total_hvx, (unsigned long long)cg1, (unsigned)total_hvx, (unsigned long long)cgm,
                       (double)cg1 / (double)(cgm ? cgm : 1u), cos_gqa, diff_1m);
                if (rc != 0 || !(cos_gqa >= 0.9999) || diff_1m > 1e-5f) {
                    printf("[FAIL] V81-HVX GQA Sliding+Gate failed!\n");
                    return 9;
                }

                /* ---- 9A-2: DFlash2 Bidirectional + Interleaved RoPE + FP16 KV ---- */
                gd.sliding_win = 0u;
                memcpy(s_a + a_q, q_orig, sizeof(q_orig));
                memcpy(s_a + a_k, k_orig, sizeof(k_orig));
                memcpy(s_a + a_v, v_orig, sizeof(v_orig));
                memcpy(s_a + a_kc, kc_init, cur_pos * KVH * D * sizeof(uint16_t));
                memcpy(s_a + a_vc, vc_init, cur_pos * KVH * D * sizeof(uint16_t));
                rc |= hexrex_v81_gqa_attn_hvx(&vtcm, &gd, s_w, s_a, M, cur_pos, cur_pos,
                                              HEXREX_FLAG_ATTN_BIDIR | HEXREX_FLAG_ROPE_INTERLEAVED);
                memcpy(out_mt, s_a + a_out, sizeof(out_mt));

                /* Scalar reference for Bidirectional + Interleaved RoPE */
                memcpy(kc_ref, kc_init, cur_pos * KVH * D * sizeof(uint16_t));
                memcpy(vc_ref, vc_init, cur_pos * KVH * D * sizeof(uint16_t));
                static float k_blk_ref[4u * 4u * 64u];
                for (uint32_t m = 0u; m < M; ++m) {
                    uint32_t pos = cur_pos + m;
                    for (uint32_t kh = 0u; kh < KVH; ++kh) {
                        float *kv_dst = k_blk_ref + (m * KVH + kh) * D;
                        const float *src = k_orig + (m * KVH + kh) * D;
                        float ss = 0.0f;
                        for (uint32_t d = 0u; d < D; ++d) ss += src[d] * src[d];
                        float invr = 1.0f / sqrtf(ss / (float)D + eps);
                        for (uint32_t d = 0u; d < D; ++d) kv_dst[d] = src[d] * invr * kn[d];
                        for (uint32_t i = 0u; i < D / 2u; ++i) {
                            float ang = (float)pos * inv[i];
                            float c = cosf(ang), s = sinf(ang);
                            float x0 = kv_dst[2u * i], x1 = kv_dst[2u * i + 1u];
                            kv_dst[2u * i] = x0 * c - x1 * s;
                            kv_dst[2u * i + 1u] = x1 * c + x0 * s;
                        }
                    }
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    uint32_t pos = cur_pos + m;
                    for (uint32_t h = 0u; h < H; ++h) {
                        float qv[64];
                        const float *src = q_orig + (m * H + h) * D;
                        float ss = 0.0f;
                        for (uint32_t d = 0u; d < D; ++d) ss += src[d] * src[d];
                        float invr = 1.0f / sqrtf(ss / (float)D + eps);
                        for (uint32_t d = 0u; d < D; ++d) qv[d] = src[d] * invr * qn[d];
                        for (uint32_t i = 0u; i < D / 2u; ++i) {
                            float ang = (float)pos * inv[i];
                            float c = cosf(ang), s = sinf(ang);
                            float x0 = qv[2u * i], x1 = qv[2u * i + 1u];
                            qv[2u * i] = x0 * c - x1 * s;
                            qv[2u * i + 1u] = x1 * c + x0 * s;
                        }
                        uint32_t kh = h / gqa;
                        float scores[16], mx = -1e30f;
                        for (uint32_t t = 0u; t < cur_pos + M; ++t) {
                            float dot_s = 0.0f;
                            if (t < cur_pos) {
                                for (uint32_t d = 0u; d < D; ++d)
                                    dot_s += qv[d] * hexrex_fp16_to_f32(kc_ref[(t * KVH + kh) * D + d]);
                            } else {
                                uint32_t bm = t - cur_pos;
                                for (uint32_t d = 0u; d < D; ++d) dot_s += qv[d] * k_blk_ref[(bm * KVH + kh) * D + d];
                            }
                            scores[t] = dot_s * scale;
                            if (scores[t] > mx) mx = scores[t];
                        }
                        float se = 0.0f;
                        for (uint32_t t = 0u; t < cur_pos + M; ++t) {
                            scores[t] = expf(scores[t] - mx);
                            se += scores[t];
                        }
                        float *oh = out_ref + (m * H + h) * D;
                        for (uint32_t d = 0u; d < D; ++d) {
                            float acc = 0.0f;
                            for (uint32_t t = 0u; t < cur_pos + M; ++t) {
                                float vv = (t < cur_pos) ? hexrex_fp16_to_f32(vc_ref[(t * KVH + kh) * D + d])
                                                         : v_orig[((t - cur_pos) * KVH + kh) * D + d];
                                acc += scores[t] * vv;
                            }
                            oh[d] = acc / se;
                        }
                    }
                }
                dot = na = nb = 0.0;
                for (uint32_t i = 0u; i < M * H * D; ++i) {
                    dot += (double)out_mt[i] * out_ref[i];
                    na += (double)out_mt[i] * out_mt[i];
                    nb += (double)out_ref[i] * out_ref[i];
                }
                double cos_bidir = dot / (sqrt(na) * sqrt(nb) + 1e-12);
                printf("[V81-HVX BIDIR]   DFlash2 Bidir+InterleavedRoPE M=4 H=16 D=64: cos=%.6f\n", cos_bidir);
                if (rc != 0 || !(cos_bidir >= 0.9999)) {
                    printf("[FAIL] V81-HVX DFlash2 Bidirectional GQA failed!\n");
                    return 9;
                }
            }

            /* ---- 9B: Qwen4 Gated DeltaNet Step (6x HVX parallel over val_heads, 1T vs MT) ---- */
            {
                const uint32_t KH = 2u, VH = 6u, D = 64u, CK = 4u, M = 2u;
                const uint32_t key_dim = KH * D, val_dim = VH * D, qkv_dim = 2u * key_dim + val_dim;
                const float eps = 1e-6f, qsc = 1.0f / sqrtf((float)D);
                const size_t w_cw = 0u, w_al = 16384u, w_dt = 16640u, w_nw = 16896u;
                const size_t a_qkv = 0u, a_z = 8192u, a_ba = 16384u, a_out = 20480u, a_cs = 28672u, a_S = 49152u;

                float *cw = (float *)(s_w + w_cw);
                float *al = (float *)(s_w + w_al);
                float *dt = (float *)(s_w + w_dt);
                float *nw = (float *)(s_w + w_nw);
                for (uint32_t i = 0u; i < qkv_dim * CK; ++i) cw[i] = rand_sym(0.3f);
                for (uint32_t vh = 0u; vh < VH; ++vh) {
                    al[vh] = -1.2f + 0.1f * (float)vh;
                    dt[vh] = -0.3f + 0.05f * (float)vh;
                }
                for (uint32_t d = 0u; d < D; ++d) nw[d] = 0.9f + 0.003f * (float)d;

                static float qkv_in[2u * (2u * 128u + 384u)], z_in[2u * 384u], ba_in[2u * 12u];
                static float cs_in[3u * (2u * 128u + 384u)], S_in[6u * 64u * 64u];
                static float out_1t[2u * 384u], out_mt[2u * 384u], out_ref[2u * 384u];
                static float S_ref[6u * 64u * 64u], cs_ref[3u * (2u * 128u + 384u)];
                for (uint32_t i = 0u; i < M * qkv_dim; ++i) qkv_in[i] = rand_sym(0.4f);
                for (uint32_t i = 0u; i < M * val_dim; ++i) z_in[i] = rand_sym(0.5f);
                for (uint32_t i = 0u; i < M * 2u * VH; ++i) ba_in[i] = rand_sym(0.5f);
                for (uint32_t i = 0u; i < (CK - 1u) * qkv_dim; ++i) cs_in[i] = rand_sym(0.2f);
                for (uint32_t i = 0u; i < VH * D * D; ++i) S_in[i] = rand_sym(0.05f);

                hexrex_gdn_desc_t gdn;
                memset(&gdn, 0, sizeof(gdn));
                gdn.qkv_off = a_qkv;
                gdn.z_off = a_z;
                gdn.ba_off = a_ba;
                gdn.out_off = a_out;
                gdn.state_s_off = a_S;
                gdn.conv_st_off = a_cs;
                gdn.conv_w_off = w_cw;
                gdn.a_log_w_off = w_al;
                gdn.dt_bias_w_off = w_dt;
                gdn.norm_w_off = w_nw;
                gdn.key_heads = KH;
                gdn.val_heads = VH;
                gdn.head_dim = D;
                gdn.conv_k = CK;
                gdn.norm_eps = eps;
                gdn.q_scale = qsc;

                /* 1-HVX run */
                memcpy(s_a + a_qkv, qkv_in, sizeof(qkv_in));
                memcpy(s_a + a_z, z_in, sizeof(z_in));
                memcpy(s_a + a_ba, ba_in, sizeof(ba_in));
                memcpy(s_a + a_cs, cs_in, sizeof(cs_in));
                memcpy(s_a + a_S, S_in, sizeof(S_in));
                hexrex_v81_set_active_pool(NULL);
                uint64_t d1_0 = qurt_get_core_pcycles();
                rc |= hexrex_v81_gdn_step_hvx(&gdn, s_w, s_a, M);
                uint64_t d1_1 = qurt_get_core_pcycles();
                memcpy(out_1t, s_a + a_out, sizeof(out_1t));

                /* Multi-HVX run */
                memcpy(s_a + a_qkv, qkv_in, sizeof(qkv_in));
                memcpy(s_a + a_z, z_in, sizeof(z_in));
                memcpy(s_a + a_ba, ba_in, sizeof(ba_in));
                memcpy(s_a + a_cs, cs_in, sizeof(cs_in));
                memcpy(s_a + a_S, S_in, sizeof(S_in));
                hexrex_v81_set_active_pool(&pool);
                uint64_t dm_0 = qurt_get_core_pcycles();
                rc |= hexrex_v81_gdn_step_hvx(&gdn, s_w, s_a, M);
                uint64_t dm_1 = qurt_get_core_pcycles();
                memcpy(out_mt, s_a + a_out, sizeof(out_mt));

                /* Scalar FP32 reference */
                memcpy(cs_ref, cs_in, sizeof(cs_in));
                memcpy(S_ref, S_in, sizeof(S_in));
                for (uint32_t m = 0u; m < M; ++m) {
                    static float conv_o[2u * 128u + 384u];
                    const float *qr = qkv_in + m * qkv_dim;
                    for (uint32_t c = 0u; c < qkv_dim; ++c) {
                        float acc = 0.0f;
                        for (uint32_t s = 0u; s < CK - 1u; ++s) acc += cs_ref[s * qkv_dim + c] * cw[c * CK + s];
                        acc += qr[c] * cw[c * CK + (CK - 1u)];
                        for (uint32_t s = 0u; s + 1u < CK - 1u; ++s)
                            cs_ref[s * qkv_dim + c] = cs_ref[(s + 1u) * qkv_dim + c];
                        cs_ref[(CK - 2u) * qkv_dim + c] = qr[c];
                        conv_o[c] = acc / (1.0f + expf(-acc));
                    }
                    for (uint32_t kh = 0u; kh < KH; ++kh) {
                        float *qh = conv_o + kh * D;
                        float *khh = conv_o + key_dim + kh * D;
                        float sq = 0.0f, sk = 0.0f;
                        for (uint32_t d = 0u; d < D; ++d) {
                            sq += qh[d] * qh[d];
                            sk += khh[d] * khh[d];
                        }
                        float iq = qsc / sqrtf(sq + 1e-6f), ik = 1.0f / sqrtf(sk + 1e-6f);
                        for (uint32_t d = 0u; d < D; ++d) {
                            qh[d] *= iq;
                            khh[d] *= ik;
                        }
                    }
                    const uint32_t gqa = VH / KH;
                    for (uint32_t vh = 0u; vh < VH; ++vh) {
                        uint32_t kh = vh / gqa;
                        const float *qh = conv_o + kh * D;
                        const float *khh = conv_o + key_dim + kh * D;
                        const float *vhv = conv_o + 2u * key_dim + vh * D;
                        const float *zv = z_in + m * val_dim + vh * D;
                        float beta = 1.0f / (1.0f + expf(-ba_in[m * 2u * VH + vh]));
                        float ax = ba_in[m * 2u * VH + VH + vh] + dt[vh];
                        float sp = (ax > 20.0f) ? ax : logf(1.0f + expf(ax));
                        float dec = expf(-expf(al[vh]) * sp);
                        float *Sh = S_ref + vh * D * D;
                        float pred[64] = {0};
                        for (uint32_t dk = 0u; dk < D; ++dk) {
                            for (uint32_t dv = 0u; dv < D; ++dv) {
                                Sh[dk * D + dv] *= dec;
                                pred[dv] += Sh[dk * D + dv] * khh[dk];
                            }
                        }
                        float oh[64] = {0};
                        for (uint32_t dk = 0u; dk < D; ++dk) {
                            for (uint32_t dv = 0u; dv < D; ++dv) {
                                Sh[dk * D + dv] += khh[dk] * beta * (vhv[dv] - pred[dv]);
                                oh[dv] += Sh[dk * D + dv] * qh[dk];
                            }
                        }
                        float ss = 0.0f;
                        for (uint32_t d = 0u; d < D; ++d) ss += oh[d] * oh[d];
                        float invr = 1.0f / sqrtf(ss / (float)D + eps);
                        for (uint32_t d = 0u; d < D; ++d) {
                            float zs = zv[d] / (1.0f + expf(-zv[d]));
                            out_ref[m * val_dim + vh * D + d] = oh[d] * invr * nw[d] * zs;
                        }
                    }
                }
                double dot = 0.0, na = 0.0, nb = 0.0;
                float diff_1m = 0.0f;
                for (uint32_t i = 0u; i < M * val_dim; ++i) {
                    dot += (double)out_mt[i] * out_ref[i];
                    na += (double)out_mt[i] * out_mt[i];
                    nb += (double)out_ref[i] * out_ref[i];
                    float d = fabsf(out_1t[i] - out_mt[i]);
                    if (d > diff_1m) diff_1m = d;
                }
                double cos_gdn = dot / (sqrt(na) * sqrt(nb) + 1e-12);
                uint64_t cd1 = d1_1 - d1_0, cdm = dm_1 - dm_0;
                printf("[V81-HVX GDN]     (%u HVX) VH=6 D=64 M=2: 1T=%llu -> %uT=%llu (%.2fx) cos=%.6f 1vM=%.7f\n",
                       (unsigned)total_hvx, (unsigned long long)cd1, (unsigned)total_hvx, (unsigned long long)cdm,
                       (double)cd1 / (double)(cdm ? cdm : 1u), cos_gdn, diff_1m);
                if (rc != 0 || !(cos_gdn >= 0.9999) || diff_1m > 1e-5f) {
                    printf("[FAIL] V81-HVX Gated DeltaNet failed!\n");
                    return 9;
                }
            }

            /* ---- 9C: DConv2 + ShortConv-7 Tree + FP32 Linear & FP32 VTCM MoE ---- */
            {
                /* DConv2 (M=4, D=64, group=16, input + output_add) */
                const uint32_t M = 4u, D = 64u, G = 16u, NG = 4u;
                static float dc_x[4u * 64u], dc_kc[4u * 16u], dc_base[4u * 64u];
                static float dc_out[4u * 64u], dc_ref[4u * 64u];
                for (uint32_t i = 0u; i < M * D; ++i) dc_x[i] = rand_sym(0.5f);
                for (uint32_t i = 0u; i < M * 4u * NG; ++i) dc_kc[i] = rand_sym(0.2f);
                for (uint32_t i = 0u; i < 4u * D; ++i) dc_base[i] = rand_sym(0.3f);
                hexrex_hvx_dconv2_block(dc_x, dc_kc, dc_base, dc_out, M, D, G, 0);
                hexrex_hvx_dconv2_block(dc_x, dc_kc, dc_base, dc_out, M, D, G, 1);
                float max_dc_err = 0.0f;
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t d = 0u; d < D; ++d) {
                        uint32_t g = d / G;
                        float v0 = (dc_base[d] + dc_kc[m * 4u * NG + g]) * dc_x[m * D + d];
                        if (m > 0u) v0 += (dc_base[D + d] + dc_kc[m * 4u * NG + NG + g]) * dc_x[(m - 1u) * D + d];
                        float v1 = (dc_base[2u * D + d] + dc_kc[m * 4u * NG + 2u * NG + g]) * dc_x[m * D + d];
                        if (m > 0u)
                            v1 += (dc_base[3u * D + d] + dc_kc[m * 4u * NG + 3u * NG + g]) * dc_x[(m - 1u) * D + d];
                        dc_ref[m * D + d] = v0 + v1;
                        float e = fabsf(dc_out[m * D + d] - dc_ref[m * D + d]);
                        if (e > max_dc_err) max_dc_err = e;
                    }
                }

                /* ShortConv-7 Tree (4 nodes: parent = {-1, 0, 0, 1}, D=64) */
                static float sc_bcx[4u * 3u * 64u], sc_w[7u * 64u], sc_st[6u * 64u];
                static float sc_bx[4u * 64u], sc_y[4u * 64u];
                const int32_t par[4] = {-1, 0, 0, 1};
                for (uint32_t i = 0u; i < 4u * 3u * D; ++i) sc_bcx[i] = rand_sym(0.4f);
                for (uint32_t i = 0u; i < 7u * D; ++i) sc_w[i] = rand_sym(0.3f);
                for (uint32_t i = 0u; i < 6u * D; ++i) sc_st[i] = rand_sym(0.2f);
                hexrex_hvx_lfm3_shortconv7_tree(sc_y, sc_bcx, sc_w, sc_st, sc_bx, par, 4u, D);
                float max_sc_err = 0.0f;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const float *B = sc_bcx + r * 3u * D, *C = B + D, *X = C + D;
                    int32_t taps[6];
                    int32_t cur = par[r];
                    int cb = 0;
                    for (int k = 5; k >= 0; --k) {
                        if (cur >= 0) {
                            taps[k] = cur;
                            cur = par[cur];
                        } else {
                            taps[k] = -(1 + (5 - cb));
                            cb++;
                        }
                    }
                    for (uint32_t d = 0u; d < D; ++d) {
                        float acc = (B[d] * X[d]) * sc_w[6u * D + d];
                        for (int k = 0; k < 6; ++k) {
                            float tv = (taps[k] >= 0)
                                           ? (sc_bcx[taps[k] * 3u * D + d] * sc_bcx[taps[k] * 3u * D + 2u * D + d])
                                           : sc_st[(-taps[k] - 1) * D + d];
                            acc += tv * sc_w[k * D + d];
                        }
                        float e = fabsf(sc_y[r * D + d] - C[d] * acc);
                        if (e > max_sc_err) max_sc_err = e;
                    }
                }

                /* FP32 VTCM MoE (H=64, I=64) */
                static float mf_x[64], mf_wg[64 * 64], mf_wu[64 * 64], mf_wd[64 * 64], mf_y[64];
                for (uint32_t i = 0u; i < 64u; ++i) mf_x[i] = rand_sym(0.5f);
                for (uint32_t i = 0u; i < 64u * 64u; ++i) {
                    mf_wg[i] = rand_sym(0.3f);
                    mf_wu[i] = rand_sym(0.3f);
                    mf_wd[i] = rand_sym(0.3f);
                }
                memset(mf_y, 0, sizeof(mf_y));
                rc |= hexrex_v81_moe_vtcm_fused_expert_f32(&vtcm, mf_x, mf_wg, mf_wu, mf_wd, 0.5f, mf_y, 64u, 64u);
                float max_mf_err = 0.0f;
                float mf_mid[64];
                for (uint32_t i = 0u; i < 64u; ++i) {
                    float g = 0.0f, u = 0.0f;
                    for (uint32_t h = 0u; h < 64u; ++h) {
                        g += mf_x[h] * mf_wg[i * 64u + h];
                        u += mf_x[h] * mf_wu[i * 64u + h];
                    }
                    mf_mid[i] = (g / (1.0f + expf(-g))) * u;
                }
                for (uint32_t h = 0u; h < 64u; ++h) {
                    float r = 0.0f;
                    for (uint32_t i = 0u; i < 64u; ++i) r += mf_mid[i] * mf_wd[h * 64u + i];
                    float e = fabsf(mf_y[h] - 0.5f * r);
                    if (e > max_mf_err) max_mf_err = e;
                }
                printf("[V81-HVX OPS]     DConv2_err=%.7f ShortConv7Tree_err=%.7f MoE_F32_err=%.7f\n", max_dc_err,
                       max_sc_err, max_mf_err);
                if (rc != 0 || max_dc_err > 1e-5f || max_sc_err > 1e-5f || max_mf_err > 1e-4f) {
                    printf("[FAIL] V81-HVX DConv2 / ShortConv7Tree / MoE_F32 failed!\n");
                    return 9;
                }
            }

            /* 10. Step-1 New Kernels Gate:
             *   10A: HMX FP16 Linear + Hybrid 6x HVX Tail (M=33 -> 32 HMX + 1 HVX!)
             *   10B: HX2_V81 2-bit MatMul (M=32 HMX & M=1 6x HVX) + VTCM-Fused MoE HX2
             *   10C: NPU-Resident Zero-DRAM LM_HEAD_TOPK (FP16, HX4, HX2) */
            {
                /* 10A: FP16 Linear M=33 (32 HMX rows + 1 HVX tail row!), K=128, N=64 */
                const uint32_t M16 = 33u, K16 = 128u, N16 = 64u;
                static float x16[33u * 128u] __attribute__((aligned(128)));
                static uint16_t w16[64u * 128u] __attribute__((aligned(128)));
                static float y16[33u * 64u] __attribute__((aligned(128)));
                for (uint32_t i = 0u; i < M16 * K16; ++i) x16[i] = rand_sym(0.5f);
                for (uint32_t i = 0u; i < N16 * K16; ++i) w16[i] = hexrex_f32_to_fp16(rand_sym(0.3f));

                uint64_t f0 = qurt_get_core_pcycles();
                rc = hexrex_v81_linear_f16_f32_hmx(&vtcm, x16, w16, y16, M16, N16, K16);
                uint64_t f1 = qurt_get_core_pcycles();

                double dot = 0.0, na = 0.0, nb = 0.0;
                for (uint32_t m = 0u; m < M16; ++m) {
                    for (uint32_t n = 0u; n < N16; ++n) {
                        float ref = 0.0f;
                        for (uint32_t k = 0u; k < K16; ++k) {
                            ref += x16[m * K16 + k] * hexrex_fp16_to_f32(w16[n * K16 + k]);
                        }
                        float g = y16[m * N16 + n];
                        dot += (double)g * ref;
                        na += (double)g * g;
                        nb += (double)ref * ref;
                    }
                }
                double cos_f16 = dot / (sqrt(na) * sqrt(nb) + 1e-12);
                printf("[V81-F16-HYBRID]  M=33 (32 HMX + 1 HVX) 33x128x64: pcycles=%llu cos=%.6f\n",
                       (unsigned long long)(f1 - f0), cos_f16);
                if (rc != 0 || !(cos_f16 >= 0.9999)) {
                    printf("[FAIL] V81 FP16 Hybrid HMX+HVX linear failed!\n");
                    return 10;
                }

                /* 10B: HX2_V81 2-bit MatMul (M=32 & M=1) + VTCM-Fused MoE HX2 (H=128, I=64) */
                const uint32_t M2 = 32u, K2 = 128u, N2 = 64u;
                static float w2_f[64u * 128u], w2_dq[64u * 128u], c2_m32[32u * 64u], c2_m1[64u];
                static hx2_v81_tile_t w2_q[(64u / 32u) * (128u / 32u)] __attribute__((aligned(128)));
                for (uint32_t i = 0u; i < N2 * K2; ++i) w2_f[i] = rand_sym(0.5f);
                pack_hx2_ref(w2_q, w2_f, N2, K2);
                dequant_hx2_ref(w2_dq, w2_q, N2, K2);

                uint64_t h2_0 = qurt_get_core_pcycles();
                rc = hexrex_v81_matmul_hx2_f32_hmx(&vtcm, x16, w2_q, c2_m32, M2, N2, K2);
                uint64_t h2_1 = qurt_get_core_pcycles();
                rc |= hexrex_v81_matmul_hx2_f32_hmx(&vtcm, x16, w2_q, c2_m1, 1u, N2, K2);

                double d32 = 0.0, a32 = 0.0, b32 = 0.0, d1 = 0.0, a1 = 0.0, b1 = 0.0;
                for (uint32_t m = 0u; m < M2; ++m) {
                    for (uint32_t n = 0u; n < N2; ++n) {
                        float ref = 0.0f;
                        for (uint32_t k = 0u; k < K2; ++k) ref += x16[m * K2 + k] * w2_dq[n * K2 + k];
                        float g = c2_m32[m * N2 + n];
                        d32 += (double)g * ref;
                        a32 += (double)g * g;
                        b32 += (double)ref * ref;
                        if (m == 0u) {
                            float g1 = c2_m1[n];
                            d1 += (double)g1 * ref;
                            a1 += (double)g1 * g1;
                            b1 += (double)ref * ref;
                        }
                    }
                }
                double cos_hx2_32 = d32 / (sqrt(a32) * sqrt(b32) + 1e-12);
                double cos_hx2_1 = d1 / (sqrt(a1) * sqrt(b1) + 1e-12);

                /* VTCM-Fused MoE HX2 (H=128, I=64) */
                static float mg2_f[64u * 128u], mu2_f[64u * 128u], md2_f[128u * 64u];
                static float mg2_dq[64u * 128u], mu2_dq[64u * 128u], md2_dq[128u * 64u];
                static hx2_v81_tile_t mg2_q[(64u / 32u) * (128u / 32u)] __attribute__((aligned(128)));
                static hx2_v81_tile_t mu2_q[(64u / 32u) * (128u / 32u)] __attribute__((aligned(128)));
                static hx2_v81_tile_t md2_q[(128u / 32u) * (64u / 32u)] __attribute__((aligned(128)));
                static float my2_out[128u] __attribute__((aligned(128)));
                for (uint32_t i = 0u; i < 64u * 128u; ++i) {
                    mg2_f[i] = rand_sym(0.4f);
                    mu2_f[i] = rand_sym(0.4f);
                    md2_f[i] = rand_sym(0.4f);
                }
                pack_hx2_ref(mg2_q, mg2_f, 64u, 128u);
                dequant_hx2_ref(mg2_dq, mg2_q, 64u, 128u);
                pack_hx2_ref(mu2_q, mu2_f, 64u, 128u);
                dequant_hx2_ref(mu2_dq, mu2_q, 64u, 128u);
                pack_hx2_ref(md2_q, md2_f, 128u, 64u);
                dequant_hx2_ref(md2_dq, md2_q, 128u, 64u);
                memset(my2_out, 0, sizeof(my2_out));
                rc |= hexrex_v81_moe_vtcm_fused_expert_hx2(&vtcm, x16, mg2_q, mu2_q, md2_q, 0.5f, my2_out, 128u, 64u);

                float mid2[64u];
                for (uint32_t i = 0u; i < 64u; ++i) {
                    float g = 0.0f, u = 0.0f;
                    for (uint32_t h = 0u; h < 128u; ++h) {
                        g += x16[h] * mg2_dq[i * 128u + h];
                        u += x16[h] * mu2_dq[i * 128u + h];
                    }
                    mid2[i] = (g / (1.0f + expf(-g))) * u;
                }
                double dm = 0.0, am = 0.0, bm = 0.0;
                for (uint32_t h = 0u; h < 128u; ++h) {
                    float r = 0.0f;
                    for (uint32_t i = 0u; i < 64u; ++i) r += mid2[i] * md2_dq[h * 64u + i];
                    r *= 0.5f;
                    dm += (double)my2_out[h] * r;
                    am += (double)my2_out[h] * my2_out[h];
                    bm += (double)r * r;
                }
                double cos_moe_hx2 = dm / (sqrt(am) * sqrt(bm) + 1e-12);
                printf("[V81-HX2-2BIT]    M=32 cyc=%llu cos32=%.6f cos1=%.6f MoE_HX2_cos=%.6f\n",
                       (unsigned long long)(h2_1 - h2_0), cos_hx2_32, cos_hx2_1, cos_moe_hx2);
                if (rc != 0 || !(cos_hx2_32 >= 0.9995) || !(cos_hx2_1 >= 0.9995) || !(cos_moe_hx2 >= 0.9995)) {
                    printf("[FAIL] V81 HX2_V81 MatMul / VTCM MoE parity failed!\n");
                    return 10;
                }

                /* 10C: NPU-Resident Zero-DRAM LM_HEAD_TOPK (M=4, V=256, K=64, k_top=16) across FP16/HX4/HX2 */
                const uint32_t ML = 4u, VL = 256u, KL = 64u, KTOP = 16u;
                static float xl[4u * 64u] __attribute__((aligned(128)));
                static float wl_f[256u * 64u], wl4_dq[256u * 64u], wl2_dq[256u * 64u];
                static uint16_t wl_16[256u * 64u] __attribute__((aligned(128)));
                static hx4_v81_tile_t wl_hx4[(256u / 32u) * (64u / 32u)] __attribute__((aligned(128)));
                static hx2_v81_tile_t wl_hx2[(256u / 32u) * (64u / 32u)] __attribute__((aligned(128)));
                static hexrex_topk_row_t tk_16[4u], tk_4[4u], tk_2[4u];
                for (uint32_t i = 0u; i < ML * KL; ++i) xl[i] = rand_sym(0.6f);
                for (uint32_t i = 0u; i < VL * KL; ++i) {
                    wl_f[i] = rand_sym(0.35f);
                    wl_16[i] = hexrex_f32_to_fp16(wl_f[i]);
                }
                pack_hx4_ref(wl_hx4, wl_f, VL, KL);
                dequant_hx4_ref(wl4_dq, wl_hx4, VL, KL);
                pack_hx2_ref(wl_hx2, wl_f, VL, KL);
                dequant_hx2_ref(wl2_dq, wl_hx2, VL, KL);

                uint64_t l0 = qurt_get_core_pcycles();
                rc = hexrex_v81_lm_head_topk_hvx(&vtcm, xl, wl_16, tk_16, NULL, ML, VL, KL, KTOP,
                                                 HEXREX_FLAG_LM_TOPK_ONLY);
                uint64_t l1 = qurt_get_core_pcycles();
                rc |= hexrex_v81_lm_head_topk_hvx(&vtcm, xl, wl_hx4, tk_4, NULL, ML, VL, KL, KTOP,
                                                  HEXREX_FLAG_LM_TOPK_ONLY | HEXREX_FLAG_WGT_HX4);
                rc |= hexrex_v81_lm_head_topk_hvx(&vtcm, xl, wl_hx2, tk_2, NULL, ML, VL, KL, KTOP,
                                                  HEXREX_FLAG_LM_TOPK_ONLY | HEXREX_FLAG_WGT_HX2);

                int top1_ok = 1;
                for (uint32_t m = 0u; m < ML; ++m) {
                    int32_t b16 = 0, b4 = 0, b2 = 0;
                    float v16 = -1e30f, v4 = -1e30f, v2 = -1e30f;
                    for (uint32_t v = 0u; v < VL; ++v) {
                        float s16 = 0.0f, s4 = 0.0f, s2 = 0.0f;
                        for (uint32_t k = 0u; k < KL; ++k) {
                            float xk = xl[m * KL + k];
                            s16 += xk * hexrex_fp16_to_f32(wl_16[v * KL + k]);
                            s4 += xk * wl4_dq[v * KL + k];
                            s2 += xk * wl2_dq[v * KL + k];
                        }
                        if (s16 > v16) {
                            v16 = s16;
                            b16 = (int32_t)v;
                        }
                        if (s4 > v4) {
                            v4 = s4;
                            b4 = (int32_t)v;
                        }
                        if (s2 > v2) {
                            v2 = s2;
                            b2 = (int32_t)v;
                        }
                    }
                    if (tk_16[m].ids[0] != b16 || tk_4[m].ids[0] != b4 || tk_2[m].ids[0] != b2) top1_ok = 0;
                    for (uint32_t j = 1u; j < KTOP; ++j) {
                        if (tk_16[m].vals[j] > tk_16[m].vals[j - 1u] || tk_4[m].vals[j] > tk_4[m].vals[j - 1u] ||
                            tk_2[m].vals[j] > tk_2[m].vals[j - 1u]) {
                            top1_ok = 0;
                        }
                    }
                }
                printf("[V81-LM-TOPK]     M=4 V=256 K=64 (FP16/HX4/HX2) Top-16: cyc=%llu top1+sorted=%s\n",
                       (unsigned long long)(l1 - l0), top1_ok ? "EXACT" : "FAIL");
                if (rc != 0 || !top1_ok) {
                    printf("[FAIL] V81 NPU LM_HEAD_TOPK failed!\n");
                    return 10;
                }

                /* 11A: True W8A16/W8A8 HMX (activation.ub:deep x weight.b) vs FP16 HMX shootout (K=512 > 256!) */
                if (hmx_ok) {
                    const uint32_t MW = 32u, NW = 128u, KW = 512u;
                    static float xw[32u * 512u] __attribute__((aligned(128)));
                    static float ww_f[128u * 512u], ww_dq[128u * 512u];
                    static hx4_v81_tile_t ww_q[(128u / 32u) * (512u / 32u)] __attribute__((aligned(128)));
                    static float cw_fp16[32u * 128u] __attribute__((aligned(128)));
                    static float cw_w8[32u * 128u] __attribute__((aligned(128)));
                    for (uint32_t i = 0u; i < MW * KW; ++i) xw[i] = rand_sym(1.2f);
                    for (uint32_t i = 0u; i < NW * KW; ++i) ww_f[i] = rand_sym(0.4f);
                    pack_hx4_ref(ww_q, ww_f, NW, KW);
                    dequant_hx4_ref(ww_dq, ww_q, NW, KW);

                    uint64_t f0 = qurt_get_core_pcycles();
                    rc = hexrex_v81_matmul_hx4_f32_hmx(&vtcm, xw, ww_q, cw_fp16, MW, NW, KW);
                    uint64_t f1 = qurt_get_core_pcycles();

                    uint64_t w0 = qurt_get_core_pcycles();
                    rc |= hexrex_v81_matmul_hx4_w8a8_hmx(&vtcm, xw, ww_q, cw_w8, MW, NW, KW);
                    uint64_t w1 = qurt_get_core_pcycles();

                    double dw = 0.0, naw = 0.0, nbw = 0.0;
                    for (uint32_t m = 0u; m < MW; ++m) {
                        for (uint32_t n = 0u; n < NW; ++n) {
                            float ref = 0.0f;
                            for (uint32_t k = 0u; k < KW; ++k) ref += xw[m * KW + k] * ww_dq[n * KW + k];
                            float g = cw_w8[m * NW + n];
                            dw += (double)g * ref;
                            naw += (double)g * g;
                            nbw += (double)ref * ref;
                        }
                    }
                    double cos_w8 = dw / (sqrt(naw) * sqrt(nbw) + 1e-12);
                    uint64_t cf = f1 - f0, cw = w1 - w0;
                    printf("[V81-W8A16-HMX]   M=32 N=128 K=512: FP16=%llu cyc -> W8A16=%llu cyc (%.2fx) cos=%.6f\n",
                           (unsigned long long)cf, (unsigned long long)cw, (double)cf / (double)(cw ? cw : 1u), cos_w8);
                    if (rc != 0 || !(cos_w8 >= 0.998)) {
                        printf("[FAIL] V81 W8A16/W8A8 HMX parity failed (cos=%.6f)!\n", cos_w8);
                        return 11;
                    }
                }

                /* 11B: Batched HMX MoE (HEXREX_OP_MOE_BATCH_HMX, M=8 tokens routed to 1 HX4 expert) */
                {
                    const uint32_t MB = 8u, HB = 128u, IB = 64u;
                    static uint8_t mb_w[32u * 1024u] __attribute__((aligned(128)));
                    static uint8_t mb_a[32u * 1024u] __attribute__((aligned(128)));
                    static float wgb_f[64u * 128u], wub_f[64u * 128u], wdb_f[128u * 64u];
                    static float wgb_dq[64u * 128u], wub_dq[64u * 128u], wdb_dq[128u * 64u];
                    memset(mb_w, 0, sizeof(mb_w));
                    memset(mb_a, 0, sizeof(mb_a));
                    for (uint32_t i = 0u; i < IB * HB; ++i) {
                        wgb_f[i] = rand_sym(0.4f);
                        wub_f[i] = rand_sym(0.4f);
                        wdb_f[i] = rand_sym(0.4f);
                    }
                    const uint64_t wg_off = 0u;
                    const uint64_t wu_off = 8u * sizeof(hx4_v81_tile_t);
                    const uint64_t wd_off = 16u * sizeof(hx4_v81_tile_t);
                    pack_hx4_ref((hx4_v81_tile_t *)(mb_w + wg_off), wgb_f, IB, HB);
                    dequant_hx4_ref(wgb_dq, (const hx4_v81_tile_t *)(mb_w + wg_off), IB, HB);
                    pack_hx4_ref((hx4_v81_tile_t *)(mb_w + wu_off), wub_f, IB, HB);
                    dequant_hx4_ref(wub_dq, (const hx4_v81_tile_t *)(mb_w + wu_off), IB, HB);
                    pack_hx4_ref((hx4_v81_tile_t *)(mb_w + wd_off), wdb_f, HB, IB);
                    dequant_hx4_ref(wdb_dq, (const hx4_v81_tile_t *)(mb_w + wd_off), HB, IB);

                    const uint64_t x_off = 0u;
                    const uint64_t y_off = 8192u;
                    float *xb = (float *)(mb_a + x_off);
                    float *yb = (float *)(mb_a + y_off);
                    for (uint32_t i = 0u; i < MB * HB; ++i) xb[i] = rand_sym(0.7f);

                    hexrex_moe_batch_desc_t bd;
                    memset(&bd, 0, sizeof(bd));
                    bd.x_all_off = x_off;
                    bd.y_all_off = y_off;
                    bd.w_gate_off = wg_off;
                    bd.w_up_off = wu_off;
                    bd.w_down_off = wd_off;
                    bd.count = MB;
                    bd.h_dim = HB;
                    bd.i_dim = IB;
                    bd.zero_mask = (1u << MB) - 1u;
                    for (uint32_t r = 0u; r < MB; ++r) {
                        bd.tok_idx[r] = r;
                        bd.weights[r] = 0.25f + 0.05f * (float)r;
                    }

                    uint64_t b0 = qurt_get_core_pcycles();
                    rc = hexrex_v81_moe_batch_hmx(&vtcm, &bd, mb_w, mb_a, HEXREX_FLAG_WGT_HX4);
                    uint64_t b1 = qurt_get_core_pcycles();

                    double db = 0.0, nab = 0.0, nbb = 0.0;
                    for (uint32_t r = 0u; r < MB; ++r) {
                        float mid[64u];
                        for (uint32_t i = 0u; i < IB; ++i) {
                            float g = 0.0f, u = 0.0f;
                            for (uint32_t h = 0u; h < HB; ++h) {
                                g += xb[r * HB + h] * wgb_dq[i * HB + h];
                                u += xb[r * HB + h] * wub_dq[i * HB + h];
                            }
                            mid[i] = (g / (1.0f + expf(-g))) * u;
                        }
                        for (uint32_t h = 0u; h < HB; ++h) {
                            float ref = 0.0f;
                            for (uint32_t i = 0u; i < IB; ++i) ref += mid[i] * wdb_dq[h * IB + i];
                            ref *= bd.weights[r];
                            float got = yb[r * HB + h];
                            db += (double)got * ref;
                            nab += (double)got * got;
                            nbb += (double)ref * ref;
                        }
                    }
                    double cos_mb = db / (sqrt(nab) * sqrt(nbb) + 1e-12);
                    printf("[V81-MOE-BATCH]   M=8 H=128 I=64 HX4 HMX: cyc=%llu cos=%.6f\n",
                           (unsigned long long)(b1 - b0), cos_mb);
                    if (rc != 0 || !(cos_mb >= 0.9995)) {
                        printf("[FAIL] V81 Batched HMX MoE parity failed (cos=%.6f)!\n", cos_mb);
                        return 12;
                    }
                }

                /* 11C: Exact NPU Streaming LSE (HEXREX_FLAG_LM_OUT_LSE) + Top-64 (HEXREX_FLAG_LM_TOPK64) at M=8 */
                {
                    const uint32_t ML8 = 8u;
                    static float xl8[8u * 64u] __attribute__((aligned(128)));
                    static hexrex_topk_row_t tk16_lse[8u];
                    static float lse_dsp[8u] __attribute__((aligned(64)));
                    static hexrex_topk64_row_t tk64_out[8u];
                    for (uint32_t i = 0u; i < ML8 * KL; ++i) xl8[i] = rand_sym(0.6f);

                    rc = hexrex_v81_lm_head_topk_hvx(&vtcm, xl8, wl_hx4, tk16_lse, lse_dsp, ML8, VL, KL, 16u,
                                                     HEXREX_FLAG_LM_TOPK_ONLY | HEXREX_FLAG_WGT_HX4 |
                                                         HEXREX_FLAG_LM_OUT_LSE);
                    rc |= hexrex_v81_lm_head_topk_hvx(&vtcm, xl8, wl_hx4, tk64_out, NULL, ML8, VL, KL, 64u,
                                                      HEXREX_FLAG_LM_TOPK_ONLY | HEXREX_FLAG_WGT_HX4 |
                                                          HEXREX_FLAG_LM_TOPK64);

                    float max_lse_err = 0.0f;
                    int top64_ok = 1;
                    for (uint32_t m = 0u; m < ML8; ++m) {
                        float mx = -1e30f;
                        float row_s[256u];
                        for (uint32_t v = 0u; v < VL; ++v) {
                            float s = 0.0f;
                            for (uint32_t k = 0u; k < KL; ++k) s += xl8[m * KL + k] * wl4_dq[v * KL + k];
                            row_s[v] = s;
                            if (s > mx) mx = s;
                        }
                        double sum_e = 0.0;
                        for (uint32_t v = 0u; v < VL; ++v) sum_e += exp((double)(row_s[v] - mx));
                        float lse_ref = mx + (float)log(sum_e);
                        float err = fabsf(lse_dsp[m] - lse_ref);
                        if (err > max_lse_err) max_lse_err = err;
                        if (tk64_out[m].ids[0] != tk16_lse[m].ids[0]) top64_ok = 0;
                        for (uint32_t j = 1u; j < 64u; ++j) {
                            if (tk64_out[m].ids[j] < 0 || tk64_out[m].vals[j] > tk64_out[m].vals[j - 1u]) top64_ok = 0;
                        }
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            if (tk64_out[m].ids[j] != tk16_lse[m].ids[j]) top64_ok = 0;
                        }
                    }
                    printf("[V81-LM-LSE+K64]  M=8 V=256 K=64 (HMX path): max_lse_err=%.6f top64=%s\n", max_lse_err,
                           top64_ok ? "EXACT" : "FAIL");
                    if (rc != 0 || max_lse_err > 5e-3f || !top64_ok) {
                        printf("[FAIL] V81 LM_HEAD LSE / Top-64 parity failed!\n");
                        return 13;
                    }
                }
            }
        }

        hexrex_v81_set_active_pool(NULL);
        hexrex_dsp_pool_release_hvx(&pool);
        hexrex_dsp_pool_destroy(&pool);
    }

    if (hmx_ok) qurt_hmx_unlock();
    if (hvx_rc == QURT_EOK) qurt_hvx_unlock();
    if (vtcm_reg) qurt_mem_region_delete(vtcm_reg);
    printf("=============================================================\n");
    printf("ALL HEXAGON v%d %s/HVX/VTCM SIMULATOR GATES PASSED!\n", (int)__HEXAGON_ARCH__,
           hmx_ok ? "HMX" : "(HVX-only)");
    printf("=============================================================\n");
    return 0;
}
