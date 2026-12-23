/*
 * hexrex_skel_sim_harness.c — Full End-to-End FastRPC Skeleton (`dsp/hexrex_skel.c`)
 * & Real LFM3-1.7B Full Layer-0 Conv+SwiGLU Verifier on Qualcomm `hexagon-sim` (QuRT)!
 *
 * Executes the EXACT production `dsp/hexrex_skel.c` + `dsp/hexrex_hmx_kernels.c`
 * + `dsp/hexrex_dsp_pool.h` (6x HVX-128B worker pool + HMX + 8 MiB VTCM) on `hexagon-sim`:
 *   1. Real QuRT-backed HAP compute-resource manager (8 MiB VTCM @ 0xD9000000 + HMX lock)
 *   2. `hexrex_dsp_open` / `hexrex_dsp_query_hw` / `hexrex_dsp_close`
 *   3. Cross-thread FastRPC verification (`pthread_create`): per-thread HVX+HMX lock/unlock
 *   4. `hexrex_dsp_exec_batch` bounds-overflow rejection (`AEE_EBADPARM`)
 *   5. Real LFM3-1.7B Layer-0 `exec_batch` regression (`ffn_norm`, `w1` M=32 HMX, `w1` M=1 6xHVX)
 *   6. ENTIRE REAL LFM3-1.7B Layer-0 11-Op Fused Conv+SwiGLU Block executed live over the
 *      2-thread C11 SPSC Ring (`hexrex_dsp_run_ring_worker`) with 6x HVX pool + HMX +
 *      `HEXREX_FLAG_ACT_F32` + `HEXREX_OP_LINEAR_F16_HVX` + `SKIP_CACHE_INVAL/FLUSH` for BOTH:
 *        - M=1  Decode (pure 6x HVX + ShortConv-7 + SwiGLU + fused Sandwich RMSNorm+Residual)
 *        - M=32 Prefill (HMX 32x32 + 1-insn FP32->crouton + 6x HVX F16 + multi-row ShortConv-7)
 *      Verified against Host AVX-512 reference on BOTH `h_out` and updated `conv_state`!
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>

#include "AEEStdErr.h"
#include "HAP_power.h"
#include "HAP_compute_res.h"
#include "HAP_vtcm_mgr.h"
#include "HAP_mem.h"
#include "qurt.h"
#include "qurt_hvx.h"
#include "qurt_hmx.h"
#include "qurt_cycles.h"
#include "qurt_memory.h"

#include "hexrex_dsp.h"
#include "../include/hexrex_types.h"
#include "../include/hexrex_dsp_abi.h"
#include "../include/hexrex_ring.h"

/* ============================================================================
 * Real QuRT-Backed HAP Runtime Shim for `hexagon-sim` (maps HAP -> QuRT VTCM/HMX/FD)
 * ============================================================================ */
static uint8_t *g_vtcm_ptr = NULL;
static uint32_t g_vtcm_sz = 0u;
static qurt_mem_region_t g_vtcm_reg = 0;

static void *g_fd_table[16] = {0};

static int sim_map_vtcm_once(void) {
    if (g_vtcm_ptr) return 0;
    unsigned int vtcm_base_hi = 0, vtcm_sz_kb = 0;
    qurt_system_config_get(0x38, &vtcm_base_hi);
    qurt_system_config_get(0x3c, &vtcm_sz_kb);
    unsigned int vtcm_pa = vtcm_base_hi ? (vtcm_base_hi << 16) : 0xd9000000u;
    unsigned int vtcm_sz = vtcm_sz_kb ? (vtcm_sz_kb << 10) : HEXREX_VTCM_BYTES;
    if (vtcm_sz > HEXREX_VTCM_BYTES) vtcm_sz = HEXREX_VTCM_BYTES;

    unsigned int vaddr = 0;
    if (qurt_mem_map_static_query(&vaddr, vtcm_pa, vtcm_sz, QURT_MEM_CACHE_WRITEBACK,
                                  QURT_PERM_READ | QURT_PERM_WRITE) == QURT_EOK &&
        vaddr != 0) {
        g_vtcm_ptr = (uint8_t *)(uintptr_t)vaddr;
        g_vtcm_sz = vtcm_sz;
        return 0;
    }

    qurt_mem_pool_t pool = 0;
    if (qurt_mem_pool_attach("TCM_PHYSPOOL", &pool) != QURT_EOK) return -1;
    qurt_mem_region_attr_t attr;
    qurt_mem_region_attr_init(&attr);
    qurt_mem_region_attr_set_mapping(&attr, QURT_MEM_MAPPING_PHYS_CONTIGUOUS);
    qurt_mem_region_attr_set_physaddr(&attr, vtcm_pa);
    qurt_mem_region_attr_set_cache_mode(&attr, QURT_MEM_CACHE_WRITEBACK);
    if (qurt_mem_region_create(&g_vtcm_reg, vtcm_sz, pool, &attr) != QURT_EOK) return -1;
    qurt_mem_region_attr_get(g_vtcm_reg, &attr);
    qurt_mem_region_attr_get_virtaddr(&attr, &vaddr);
    g_vtcm_ptr = (uint8_t *)(uintptr_t)vaddr;
    g_vtcm_sz = vtcm_sz;
    return 0;
}

int HAP_power_set(void *ctx, HAP_power_request_t *req) {
    (void)ctx;
    (void)req;
    return 0;
}
int HAP_query_total_VTCM(unsigned int *page_size, unsigned int *page_count) {
    if (sim_map_vtcm_once() != 0) return -1;
    if (page_size) *page_size = g_vtcm_sz;
    if (page_count) *page_count = 1u;
    return 0;
}
int HAP_query_avail_VTCM(unsigned int *avail_block_size, unsigned int *max_page_size, unsigned int *num_pages) {
    if (sim_map_vtcm_once() != 0) return -1;
    if (avail_block_size) *avail_block_size = g_vtcm_sz;
    if (max_page_size) *max_page_size = g_vtcm_sz;
    if (num_pages) *num_pages = 1u;
    return 0;
}
int compute_resource_attr_init(compute_res_attr_t *attr) {
    if (!attr) return -1;
    memset(attr, 0, sizeof(*attr));
    return 0;
}
int compute_resource_attr_init_v2(compute_res_attr_t *attr, unsigned int size, unsigned int version) {
    (void)version;
    if (!attr) return -1;
    memset(attr, 0, size);
    return 0;
}
int compute_resource_attr_set_serialize(compute_res_attr_t *attr, unsigned char b) {
    (void)attr;
    (void)b;
    return 0;
}
int compute_resource_attr_set_vtcm_param(compute_res_attr_t *attr, unsigned int sz, unsigned char single) {
    (void)attr;
    (void)sz;
    (void)single;
    return 0;
}
int compute_resource_attr_set_hmx_param(compute_res_attr_t *attr, unsigned char hmx) {
    (void)attr;
    (void)hmx;
    return 0;
}
unsigned int compute_resource_acquire(compute_res_attr_t *attr, unsigned int timeout_us) {
    (void)attr;
    (void)timeout_us;
    if (sim_map_vtcm_once() != 0) return 0u;
    return 0x12340001u;
}
void *compute_resource_attr_get_vtcm_ptr(compute_res_attr_t *attr) {
    (void)attr;
    return g_vtcm_ptr;
}
int compute_resource_release(unsigned int cid) {
    (void)cid;
    return 0;
}
int compute_resource_hmx_lock(unsigned int cid) {
    (void)cid;
    return (qurt_hmx_lock() == QURT_EOK) ? 0 : -1;
}
int compute_resource_hmx_unlock(unsigned int cid) {
    (void)cid;
    return (qurt_hmx_unlock() == QURT_EOK) ? 0 : -1;
}
int HAP_mmap_get(int fd, void **vaddr, uint64_t *paddr) {
    if (fd < 0 || fd >= 16 || !g_fd_table[fd]) return -1;
    if (vaddr) *vaddr = g_fd_table[fd];
    if (paddr) *paddr = (uint64_t)(uintptr_t)g_fd_table[fd];
    return 0;
}
int HAP_mmap_put(int fd) {
    (void)fd;
    return 0;
}

/* ============================================================================
 * Vector Format & Math Helpers
 * ============================================================================ */
#define VEC_MAGIC 0x4C464D34u
#define VEC_M     32u
#define VEC_N     128u
#define VEC_K     256u

#define L0_M      32u
#define L0_H      128u
#define L0_I      256u
#define L0_CONV_W 7u
#define L0_CONV_S 6u

typedef struct {
    uint32_t magic;
    uint32_t M, N, K;
    uint32_t n_tiles;
    uint32_t l0_m, l0_h, l0_i;
    float norm_eps;
} vec_hdr_t;

static inline size_t align128(size_t v) {
    return (v + 127u) & ~(size_t)127u;
}

static double cosine_sim(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return dot / (sqrt(na) * sqrt(nb) + 1e-12);
}

typedef struct {
    remote_handle64 h;
    int rc;
    uint64_t pcycles;
} rpc_thread_arg_t;

static void *cross_thread_probe_fn(void *p) {
    rpc_thread_arg_t *arg = (rpc_thread_arg_t *)p;
    static uint16_t a[32 * 64] __attribute__((aligned(128)));
    static uint16_t b[64 * 32] __attribute__((aligned(128)));
    static uint16_t c[32 * 32] __attribute__((aligned(128)));
    for (int i = 0; i < 32 * 64; ++i) a[i] = hexrex_f32_to_fp16(((i % 13) - 6) * 0.1f);
    for (int i = 0; i < 64 * 32; ++i) b[i] = hexrex_f32_to_fp16(((i % 11) - 5) * 0.1f);
    arg->rc =
        hexrex_dsp_probe_hmx_matmul_fp16(arg->h, a, 32 * 64, b, 64 * 32, 32u, 32u, 64u, c, 32 * 32, &arg->pcycles);
    return NULL;
}

typedef struct {
    remote_handle64 h;
    int32_t shm_fd;
    uint32_t shm_bytes;
    int32_t w_fd;
    uint64_t w_bytes;
    int32_t a_fd;
    uint64_t a_bytes;
    AEEResult rc;
} ring_worker_arg_t;

static void *ring_worker_thread_fn(void *p) {
    ring_worker_arg_t *a = (ring_worker_arg_t *)p;
    a->rc = hexrex_dsp_run_ring_worker(a->h, a->shm_fd, a->shm_bytes, a->w_fd, a->w_bytes, a->a_fd, a->a_bytes);
    return NULL;
}

static int run_ring_layer0_11op(hexrex_ring_shm_t *shm, uint32_t M, float eps, uint32_t *seq_io, size_t w_op_norm_off,
                                size_t w_conv_in_off, size_t w_conv_tap_off, size_t w_conv_out_off,
                                size_t w_post_op_off, size_t w_ffn_norm_off, size_t w_w1_off, size_t w_w3_off,
                                size_t w_w2_off, size_t w_post_ffn_off, size_t a_h_off, size_t a_norm_off,
                                size_t a_op_off, size_t a_bcx_off, size_t a_ffn1_off, size_t a_ffn3_off,
                                size_t a_cs_off, uint64_t *total_pcycles) {
    const uint32_t mm_op = (M <= 2u) ? HEXREX_OP_GEMV_HX4_HVX : HEXREX_OP_MATMUL_HX4_HMX;
    const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;
    hexrex_cmd_t cmds[11];
    memset(cmds, 0, sizeof(cmds));

    /* Op 0: operator_norm */
    cmds[0].opcode = HEXREX_OP_RMSNORM_HVX;
    cmds[0].flags = HEXREX_FLAG_SKIP_CACHE_FLUSH;
    cmds[0].m = M;
    cmds[0].n = L0_H;
    cmds[0].k = L0_H;
    cmds[0].a_va = a_h_off;
    cmds[0].b_va = w_op_norm_off;
    cmds[0].c_va = a_norm_off;
    cmds[0].fparam0 = eps;

    /* Op 1: conv_in_proj (HX4 + ACT_F32) */
    cmds[1].opcode = mm_op;
    cmds[1].flags = HEXREX_FLAG_ACT_F32 | mid;
    cmds[1].m = M;
    cmds[1].n = 3u * L0_H;
    cmds[1].k = L0_H;
    cmds[1].a_va = a_norm_off;
    cmds[1].b_va = w_conv_in_off;
    cmds[1].c_va = a_bcx_off;

    /* Op 2: ShortConv-7 */
    cmds[2].opcode = HEXREX_OP_SHORTCONV7_HVX;
    cmds[2].flags = mid;
    cmds[2].m = M;
    cmds[2].n = L0_H;
    cmds[2].k = L0_H;
    cmds[2].a_va = a_bcx_off;
    cmds[2].b_va = w_conv_tap_off;
    cmds[2].c_va = a_norm_off;
    cmds[2].d_va = a_cs_off;

    /* Op 3: conv_out_proj (F16 6x HVX) */
    cmds[3].opcode = HEXREX_OP_LINEAR_F16_HVX;
    cmds[3].flags = HEXREX_FLAG_ACT_F32 | mid;
    cmds[3].m = M;
    cmds[3].n = L0_H;
    cmds[3].k = L0_H;
    cmds[3].a_va = a_norm_off;
    cmds[3].b_va = w_conv_out_off;
    cmds[3].c_va = a_op_off;

    /* Op 4: post_operator_norm + residual */
    cmds[4].opcode = HEXREX_OP_RMSNORM_HVX;
    cmds[4].flags = HEXREX_FLAG_FUSE_RESIDUAL | mid;
    cmds[4].m = M;
    cmds[4].n = L0_H;
    cmds[4].k = L0_H;
    cmds[4].a_va = a_op_off;
    cmds[4].b_va = w_post_op_off;
    cmds[4].c_va = a_h_off;
    cmds[4].fparam0 = eps;

    /* Op 5: ffn_norm */
    cmds[5].opcode = HEXREX_OP_RMSNORM_HVX;
    cmds[5].flags = mid;
    cmds[5].m = M;
    cmds[5].n = L0_H;
    cmds[5].k = L0_H;
    cmds[5].a_va = a_h_off;
    cmds[5].b_va = w_ffn_norm_off;
    cmds[5].c_va = a_norm_off;
    cmds[5].fparam0 = eps;

    /* Op 6: w1 (HX4 + ACT_F32) */
    cmds[6].opcode = mm_op;
    cmds[6].flags = HEXREX_FLAG_ACT_F32 | mid;
    cmds[6].m = M;
    cmds[6].n = L0_I;
    cmds[6].k = L0_H;
    cmds[6].a_va = a_norm_off;
    cmds[6].b_va = w_w1_off;
    cmds[6].c_va = a_ffn1_off;

    /* Op 7: w3 (HX4 + ACT_F32) */
    cmds[7].opcode = mm_op;
    cmds[7].flags = HEXREX_FLAG_ACT_F32 | mid;
    cmds[7].m = M;
    cmds[7].n = L0_I;
    cmds[7].k = L0_H;
    cmds[7].a_va = a_norm_off;
    cmds[7].b_va = w_w3_off;
    cmds[7].c_va = a_ffn3_off;

    /* Op 8: SwiGLU HVX */
    cmds[8].opcode = HEXREX_OP_SWIGLU_HVX;
    cmds[8].flags = mid;
    cmds[8].m = M;
    cmds[8].n = L0_I;
    cmds[8].k = L0_I;
    cmds[8].a_va = a_ffn1_off;
    cmds[8].b_va = a_ffn3_off;
    cmds[8].c_va = a_ffn1_off;

    /* Op 9: w2 (HX4 + ACT_F32) */
    cmds[9].opcode = mm_op;
    cmds[9].flags = HEXREX_FLAG_ACT_F32 | mid;
    cmds[9].m = M;
    cmds[9].n = L0_H;
    cmds[9].k = L0_I;
    cmds[9].a_va = a_ffn1_off;
    cmds[9].b_va = w_w2_off;
    cmds[9].c_va = a_op_off;

    /* Op 10: post_ffn_norm + residual (flushes acts_arena back to host!) */
    cmds[10].opcode = HEXREX_OP_RMSNORM_HVX;
    cmds[10].flags = HEXREX_FLAG_FUSE_RESIDUAL | HEXREX_FLAG_SKIP_CACHE_INVAL;
    cmds[10].m = M;
    cmds[10].n = L0_H;
    cmds[10].k = L0_H;
    cmds[10].a_va = a_op_off;
    cmds[10].b_va = w_post_ffn_off;
    cmds[10].c_va = a_h_off;
    cmds[10].fparam0 = eps;

    /* Pipeline all 11 commands straight into the lock-free C11 SPSC ring! */
    for (int i = 0; i < 11; ++i) {
        cmds[i].seq = ++(*seq_io);
        while (!hexrex_ring_sq_push(shm, &cmds[i])) sched_yield();
    }
    uint64_t pcyc = 0u;
    for (int i = 0; i < 11; ++i) {
        hexrex_cpl_t cpl;
        while (!hexrex_ring_cq_pop(shm, &cpl)) sched_yield();
        if (cpl.seq != cmds[i].seq || cpl.status != HEXREX_OK) {
            printf("[FAIL] Layer-0 ring op %d failed: seq=%u status=%d\n", i, (unsigned)cpl.seq, (int)cpl.status);
            return -1;
        }
        pcyc += cpl.pcycles;
    }
    if (total_pcycles) *total_pcycles = pcyc;
    return 0;
}

int main(void) {
    printf("==================================================================\n");
    printf("HEXREX Production FastRPC Skel + Real LFM3-1.7B Layer-0 Verifier\n");
    printf("==================================================================\n");

    /* 1. Open production FastRPC skeleton */
    remote_handle64 h = 0;
    if (hexrex_dsp_open("file:///libhexrex_dsp_skel.so?_dom=cdsp", &h) != AEE_SUCCESS || h == 0) {
        printf("[FAIL] hexrex_dsp_open failed!\n");
        return 1;
    }

    uint32_t hw[8] = {0};
    if (hexrex_dsp_query_hw(h, hw, 8) != AEE_SUCCESS) {
        printf("[FAIL] hexrex_dsp_query_hw failed!\n");
        return 2;
    }
    printf("[SKEL-OPEN] arch=0x%x threads=%u hvx=%u vtcm=%u B hmx_avail=%u turbo=%u\n", (unsigned)hw[0],
           (unsigned)hw[1], (unsigned)hw[2], (unsigned)hw[4], (unsigned)hw[5], (unsigned)hw[7]);
    if (hw[0] != 0x81u || hw[4] < HEXREX_VTCM_BYTES || hw[5] == 0u) {
        printf("[FAIL] Unexpected HW query words!\n");
        return 3;
    }

    /* 2. Cross-Thread FastRPC Probe (static 32KB stack -> zero QuRT sbrk heap pressure) */
    static uint8_t g_rpc_stack[32u * 1024u] __attribute__((aligned(128)));
    static uint8_t g_ring_stack[32u * 1024u] __attribute__((aligned(128)));
    pthread_attr_t rpc_attr, ring_attr;
    pthread_attr_init(&rpc_attr);
    pthread_attr_setstack(&rpc_attr, g_rpc_stack, sizeof(g_rpc_stack));
    pthread_attr_init(&ring_attr);
    pthread_attr_setstack(&ring_attr, g_ring_stack, sizeof(g_ring_stack));

    pthread_t th_rpc;
    rpc_thread_arg_t rarg = {h, -1, 0};
    if (pthread_create(&th_rpc, &rpc_attr, cross_thread_probe_fn, &rarg) != 0) {
        printf("[FAIL] pthread_create(th_rpc) failed!\n");
        return 4;
    }
    pthread_join(th_rpc, NULL);
    pthread_attr_destroy(&rpc_attr);
    printf("[SKEL-XTHREAD] probe_hmx_matmul_fp16 on worker pthread: rc=%d pcycles=%llu\n", rarg.rc,
           (unsigned long long)rarg.pcycles);
    if (rarg.rc != AEE_SUCCESS) {
        printf("[FAIL] Cross-thread HMX probe failed!\n");
        return 4;
    }

    /* 3. Bounds-Overflow Security Gate on hexrex_dsp_exec_batch */
    hexrex_cmd_t bad_cmds[4];
    hexrex_cpl_t bad_cpls[1];
    memset(bad_cmds, 0, sizeof(bad_cmds));
    AEEResult brc = hexrex_dsp_exec_batch(h, (const uint8_t *)bad_cmds, (int)sizeof(bad_cmds), -1, -1,
                                          (uint8_t *)bad_cpls, (int)sizeof(bad_cpls));
    printf("[SKEL-BOUNDS] exec_batch overflow rejection (4 cmds into 1 cpl): rc=0x%x (expect AEE_EBADPARM)\n",
           (unsigned)brc);
    if (brc != AEE_EBADPARM) {
        printf("[FAIL] exec_batch failed to reject cpl buffer overflow!\n");
        return 5;
    }

    /* 4. Load REAL LiquidAI/LFM3-1.7B Layer-0 weights + activations via --usefs */
    FILE *fp = fopen("lfm3_dsp_vectors.bin", "rb");
    if (!fp) {
        printf("[FAIL] Could not open lfm3_dsp_vectors.bin from --usefs!\n");
        return 6;
    }
    vec_hdr_t vh;
    if (fread(&vh, sizeof(vh), 1, fp) != 1 || vh.magic != VEC_MAGIC || vh.M != VEC_M || vh.N != VEC_N ||
        vh.K != VEC_K || vh.l0_m != L0_M || vh.l0_h != L0_H || vh.l0_i != L0_I) {
        printf("[FAIL] Invalid lfm3_dsp_vectors.bin header!\n");
        fclose(fp);
        return 7;
    }

    const uint32_t h_tiles = L0_H >> 5;
    const uint32_t i_tiles = L0_I >> 5;
    const size_t n_conv_in_tiles = (size_t)3u * h_tiles * h_tiles;
    const size_t n_w13_tiles = (size_t)i_tiles * h_tiles;
    const size_t n_w2_tiles = (size_t)h_tiles * i_tiles;

    /* Layout contiguous 128B-aligned DMA-BUF mock slabs for weights & activations */
    size_t wc = 0u;
    const size_t w_leg_hx4_off = wc;
    wc = align128(wc + (size_t)vh.n_tiles * sizeof(hx4_v81_tile_t));
    const size_t w_leg_norm_off = wc;
    wc = align128(wc + VEC_K * sizeof(float));
    const size_t w_op_norm_off = wc;
    wc = align128(wc + L0_H * sizeof(float));
    const size_t w_conv_in_off = wc;
    wc = align128(wc + n_conv_in_tiles * sizeof(hx4_v81_tile_t));
    const size_t w_conv_tap_off = wc;
    wc = align128(wc + L0_CONV_W * L0_H * sizeof(float));
    const size_t w_conv_out_off = wc;
    wc = align128(wc + L0_H * L0_H * sizeof(uint16_t));
    const size_t w_post_op_off = wc;
    wc = align128(wc + L0_H * sizeof(float));
    const size_t w_ffn_norm_off = wc;
    wc = align128(wc + L0_H * sizeof(float));
    const size_t w_w1_off = wc;
    wc = align128(wc + n_w13_tiles * sizeof(hx4_v81_tile_t));
    const size_t w_w3_off = wc;
    wc = align128(wc + n_w13_tiles * sizeof(hx4_v81_tile_t));
    const size_t w_w2_off = wc;
    wc = align128(wc + n_w2_tiles * sizeof(hx4_v81_tile_t));
    const size_t w_post_ffn_off = wc;
    wc = align128(wc + L0_H * sizeof(float));
    const size_t w_slab_bytes = wc;

    size_t ac = 0u;
    const size_t a_fp16_off = ac;
    ac = align128(ac + VEC_M * VEC_K * sizeof(uint16_t));
    const size_t a_f32_off = ac;
    ac = align128(ac + VEC_K * sizeof(float));
    const size_t c_norm_off = ac;
    ac = align128(ac + VEC_K * sizeof(float));
    const size_t c_m32_off = ac;
    ac = align128(ac + VEC_M * VEC_N * sizeof(float));
    const size_t c_m1_off = ac;
    ac = align128(ac + VEC_N * sizeof(float));
    const size_t a_h_off = ac;
    ac = align128(ac + L0_M * L0_H * sizeof(float));
    const size_t a_norm_off = ac;
    ac = align128(ac + L0_M * L0_H * sizeof(float));
    const size_t a_op_off = ac;
    ac = align128(ac + L0_M * L0_H * sizeof(float));
    const size_t a_bcx_off = ac;
    ac = align128(ac + L0_M * 3u * L0_H * sizeof(float));
    const size_t a_ffn1_off = ac;
    ac = align128(ac + L0_M * L0_I * sizeof(float));
    const size_t a_ffn3_off = ac;
    ac = align128(ac + L0_M * L0_I * sizeof(float));
    const size_t a_cs_off = ac;
    ac = align128(ac + L0_CONV_S * L0_H * sizeof(float));
    const size_t a_slab_bytes = ac;

    static uint8_t w_slab[512u * 1024u] __attribute__((aligned(128)));
    static uint8_t a_slab[512u * 1024u] __attribute__((aligned(128)));
    static float norm_ref[VEC_K];
    static float m32_ref[VEC_M * VEC_N];
    static float m1_ref[VEC_N];
    static float l0_h_in[L0_M * L0_H];
    static float l0_cs_init[L0_CONV_S * L0_H];
    static float l0_h_m1_ref[L0_H];
    static float l0_cs_m1_ref[L0_CONV_S * L0_H];
    static float l0_h_m32_ref[L0_M * L0_H];
    static float l0_cs_m32_ref[L0_CONV_S * L0_H];
    if (w_slab_bytes > sizeof(w_slab) || a_slab_bytes > sizeof(a_slab)) {
        printf("[FAIL] Slab size overflow (%zu / %zu)!\n", w_slab_bytes, a_slab_bytes);
        fclose(fp);
        return 7;
    }
    memset(w_slab, 0, w_slab_bytes);
    memset(a_slab, 0, a_slab_bytes);

    /* Read Section A */
    fread(w_slab + w_leg_hx4_off, sizeof(hx4_v81_tile_t), vh.n_tiles, fp);
    fread(a_slab + a_fp16_off, sizeof(uint16_t), VEC_M * VEC_K, fp);
    fread(a_slab + a_f32_off, sizeof(float), VEC_K, fp);
    fread(w_slab + w_leg_norm_off, sizeof(float), VEC_K, fp);
    fread(norm_ref, sizeof(float), VEC_K, fp);
    fread(m32_ref, sizeof(float), VEC_M * VEC_N, fp);
    fread(m1_ref, sizeof(float), VEC_N, fp);
    /* Read Section B */
    fread(w_slab + w_op_norm_off, sizeof(float), L0_H, fp);
    fread(w_slab + w_conv_in_off, sizeof(hx4_v81_tile_t), n_conv_in_tiles, fp);
    fread(w_slab + w_conv_tap_off, sizeof(float), L0_CONV_W * L0_H, fp);
    fread(w_slab + w_conv_out_off, sizeof(uint16_t), L0_H * L0_H, fp);
    fread(w_slab + w_post_op_off, sizeof(float), L0_H, fp);
    fread(w_slab + w_ffn_norm_off, sizeof(float), L0_H, fp);
    fread(w_slab + w_w1_off, sizeof(hx4_v81_tile_t), n_w13_tiles, fp);
    fread(w_slab + w_w3_off, sizeof(hx4_v81_tile_t), n_w13_tiles, fp);
    fread(w_slab + w_w2_off, sizeof(hx4_v81_tile_t), n_w2_tiles, fp);
    fread(w_slab + w_post_ffn_off, sizeof(float), L0_H, fp);
    fread(l0_h_in, sizeof(float), L0_M * L0_H, fp);
    fread(l0_cs_init, sizeof(float), L0_CONV_S * L0_H, fp);
    fread(l0_h_m1_ref, sizeof(float), L0_H, fp);
    fread(l0_cs_m1_ref, sizeof(float), L0_CONV_S * L0_H, fp);
    fread(l0_h_m32_ref, sizeof(float), L0_M * L0_H, fp);
    fread(l0_cs_m32_ref, sizeof(float), L0_CONV_S * L0_H, fp);
    fclose(fp);

    g_fd_table[1] = w_slab;
    g_fd_table[2] = a_slab;

    /* 5. Legacy exec_batch regression on real LFM3 weights */
    hexrex_cmd_t batch[3];
    hexrex_cpl_t cpls[3];
    memset(batch, 0, sizeof(batch));
    batch[0].seq = 1u;
    batch[0].opcode = HEXREX_OP_RMSNORM_HVX;
    batch[0].a_va = a_f32_off;
    batch[0].b_va = w_leg_norm_off;
    batch[0].c_va = c_norm_off;
    batch[0].k = VEC_K;
    batch[0].fparam0 = vh.norm_eps;

    batch[1].seq = 2u;
    batch[1].opcode = HEXREX_OP_MATMUL_HX4_HMX;
    batch[1].a_va = a_fp16_off;
    batch[1].b_va = w_leg_hx4_off;
    batch[1].c_va = c_m32_off;
    batch[1].m = VEC_M;
    batch[1].n = VEC_N;
    batch[1].k = VEC_K;

    batch[2].seq = 3u;
    batch[2].opcode = HEXREX_OP_GEMV_HX4_HVX;
    batch[2].a_va = a_fp16_off;
    batch[2].b_va = w_leg_hx4_off;
    batch[2].c_va = c_m1_off;
    batch[2].m = 1u;
    batch[2].n = VEC_N;
    batch[2].k = VEC_K;

    if (hexrex_dsp_exec_batch(h, (const uint8_t *)batch, (int)sizeof(batch), 1, 2, (uint8_t *)cpls,
                              (int)sizeof(cpls)) != AEE_SUCCESS) {
        printf("[FAIL] hexrex_dsp_exec_batch failed!\n");
        return 8;
    }

    double cos_norm = cosine_sim((const float *)(a_slab + c_norm_off), norm_ref, VEC_K);
    double cos_m32 = cosine_sim((const float *)(a_slab + c_m32_off), m32_ref, VEC_M * VEC_N);
    double cos_m1 = cosine_sim((const float *)(a_slab + c_m1_off), m1_ref, VEC_N);
    printf("[LFM3-BATCH] Layer-0 ffn_norm  HVX     : cos=%.6f pcycles=%llu\n", cos_norm,
           (unsigned long long)cpls[0].pcycles);
    printf("[LFM3-BATCH] Layer-0 w1 HX4 M=32 HMX   : cos=%.6f pcycles=%llu\n", cos_m32,
           (unsigned long long)cpls[1].pcycles);
    printf("[LFM3-BATCH] Layer-0 w1 HX4 M=1 6xHVX  : cos=%.6f pcycles=%llu\n", cos_m1,
           (unsigned long long)cpls[2].pcycles);
    if (!(cos_norm >= 0.9999) || !(cos_m32 >= 0.9999) || !(cos_m1 >= 0.9999)) {
        printf("[FAIL] Real LFM3-1.7B batch parity failed!\n");
        return 9;
    }

    /* 6. Live 2-Thread C11 SPSC Ring Worker: ENTIRE REAL LFM3-1.7B Layer-0 11-Op Conv+SwiGLU! */
    static hexrex_ring_shm_t g_shm __attribute__((aligned(128)));
    hexrex_ring_shm_t *shm = &g_shm;
    memset(shm, 0, sizeof(*shm));
    hexrex_ring_init(shm);
    g_fd_table[3] = shm;

    pthread_t th_ring;
    ring_worker_arg_t warg = {h, 3, (uint32_t)sizeof(*shm), 1, w_slab_bytes, 2, a_slab_bytes, -1};
    if (pthread_create(&th_ring, &ring_attr, ring_worker_thread_fn, &warg) != 0) {
        printf("[FAIL] pthread_create(th_ring) failed!\n");
        return 10;
    }
    pthread_attr_destroy(&ring_attr);

    while (atomic_load_explicit(&shm->dsp_ready, memory_order_acquire) == 0u) {
        sched_yield();
    }
    printf("[LFM3-RING]  Persistent Worker READY   : arch=0x%x active_hvx=%u has_hmx=%u vtcm=%u B\n",
           (unsigned)shm->dsp_arch, (unsigned)shm->num_hvx, (unsigned)shm->has_hmx, (unsigned)shm->vtcm_bytes);
    if (shm->num_hvx < 2u) {
        printf("[FAIL] Expected multi-HVX worker pool active (>=2 HVX), got %u\n", (unsigned)shm->num_hvx);
        return 10;
    }

    uint32_t seq = 100u;

    /* 6a. Full 11-op Layer-0 M=1 Decode (6x HVX HX4 + F16 + ShortConv-7 + SwiGLU + Sandwich RMSNorm) */
    memcpy(a_slab + a_h_off, l0_h_in, L0_H * sizeof(float));
    memcpy(a_slab + a_cs_off, l0_cs_init, L0_CONV_S * L0_H * sizeof(float));
    uint64_t cyc_l0_m1 = 0u;
    if (run_ring_layer0_11op(shm, 1u, vh.norm_eps, &seq, w_op_norm_off, w_conv_in_off, w_conv_tap_off, w_conv_out_off,
                             w_post_op_off, w_ffn_norm_off, w_w1_off, w_w3_off, w_w2_off, w_post_ffn_off, a_h_off,
                             a_norm_off, a_op_off, a_bcx_off, a_ffn1_off, a_ffn3_off, a_cs_off, &cyc_l0_m1) != 0) {
        return 11;
    }
    double cos_l0_h_m1 = cosine_sim((const float *)(a_slab + a_h_off), l0_h_m1_ref, L0_H);
    double cos_l0_cs_m1 = cosine_sim((const float *)(a_slab + a_cs_off), l0_cs_m1_ref, L0_CONV_S * L0_H);
    printf("[LFM3-L0-M1] 11-Op Fused Conv+SwiGLU M=1  (6xHVX): h_cos=%.6f state_cos=%.6f pcycles=%llu\n", cos_l0_h_m1,
           cos_l0_cs_m1, (unsigned long long)cyc_l0_m1);

    /* 6b. Full 11-op Layer-0 M=32 Prefill (HMX 32x32 + 1-insn FP32->crouton + 6xHVX F16 + ShortConv-7) */
    memcpy(a_slab + a_h_off, l0_h_in, L0_M * L0_H * sizeof(float));
    memcpy(a_slab + a_cs_off, l0_cs_init, L0_CONV_S * L0_H * sizeof(float));
    uint64_t cyc_l0_m32 = 0u;
    if (run_ring_layer0_11op(shm, L0_M, vh.norm_eps, &seq, w_op_norm_off, w_conv_in_off, w_conv_tap_off, w_conv_out_off,
                             w_post_op_off, w_ffn_norm_off, w_w1_off, w_w3_off, w_w2_off, w_post_ffn_off, a_h_off,
                             a_norm_off, a_op_off, a_bcx_off, a_ffn1_off, a_ffn3_off, a_cs_off, &cyc_l0_m32) != 0) {
        return 12;
    }
    double cos_l0_h_m32 = cosine_sim((const float *)(a_slab + a_h_off), l0_h_m32_ref, L0_M * L0_H);
    double cos_l0_cs_m32 = cosine_sim((const float *)(a_slab + a_cs_off), l0_cs_m32_ref, L0_CONV_S * L0_H);
    printf("[LFM3-L0-32] 11-Op Fused Conv+SwiGLU M=32 (HMX+HVX): h_cos=%.6f state_cos=%.6f pcycles=%llu\n",
           cos_l0_h_m32, cos_l0_cs_m32, (unsigned long long)cyc_l0_m32);

    /* 6c. Multi-Arena Slot 1 (DFlash2-style concurrent arena) + DConv2 + COPY + COMMIT_TREE_HVX! */
    static uint8_t w1_slab[32u * 1024u] __attribute__((aligned(128)));
    static uint8_t a1_slab[64u * 1024u] __attribute__((aligned(128)));
    memset(w1_slab, 0, sizeof(w1_slab));
    memset(a1_slab, 0, sizeof(a1_slab));
    g_fd_table[4] = w1_slab;
    g_fd_table[5] = a1_slab;

    /* Populate Slot 1 DConv2 test data (M=2, D=64, group=16, NG=4) */
    const uint32_t dc_m = 2u, dc_d = 64u, dc_g = 16u, dc_ng = 4u;
    const size_t s1_w_base = 0u, s1_w_hx2 = 4096u;
    const size_t s1_a_x = 0u, s1_a_kc = 2048u, s1_a_out = 4096u, s1_a_copy = 6144u;
    const size_t s1_a_commit = 8192u, s1_a_cstate = 12288u, s1_a_tbx = 16384u;
    const size_t s1_a_kcache = 20480u, s1_a_vcache = 24576u, s1_a_tk = 28672u, s1_a_tv = 32768u;
    const size_t s1_a_topk = 36864u, s1_a_logits = 40960u, s1_a_topk_dual = 45056u, s1_a_hx2_out = 49152u;
    float *s1_base = (float *)(w1_slab + s1_w_base);
    float *s1_x = (float *)(a1_slab + s1_a_x);
    float *s1_kc = (float *)(a1_slab + s1_a_kc);
    for (uint32_t i = 0u; i < 4u * dc_d; ++i) s1_base[i] = 0.25f + 0.001f * (float)i;
    for (uint32_t i = 0u; i < dc_m * dc_d; ++i) s1_x[i] = 0.5f - 0.004f * (float)i;
    for (uint32_t i = 0u; i < dc_m * 4u * dc_ng; ++i) s1_kc[i] = 0.1f * (float)((int)(i % 7u) - 3);

    /* Deterministic HX2_V81 64x64 weight tiles (2x2 tiles = 1536 B) in Slot 1 weights */
    hx2_v81_tile_t *s1_hx2 = (hx2_v81_tile_t *)(w1_slab + s1_w_hx2);
    for (uint32_t ti = 0u; ti < 4u; ++ti) {
        for (uint32_t j = 0u; j < 256u; ++j) s1_hx2[ti].qs[j] = (uint8_t)((ti * 37u + j * 11u) & 0xFFu);
        for (uint32_t n = 0u; n < 32u; ++n) {
            s1_hx2[ti].scales[n] = hexrex_f32_to_fp16(0.08f + 0.002f * (float)n);
            s1_hx2[ti].mins[n] = hexrex_f32_to_fp16(-0.12f - 0.001f * (float)n);
        }
    }

    /* Populate Slot 1 COMMIT_TREE_HVX test data (commit 2 accepted nodes: 0, 2 into cur_pos=1) */
    float *cs1 = (float *)(a1_slab + s1_a_cstate);
    float *tbx1 = (float *)(a1_slab + s1_a_tbx);
    uint16_t *tk1 = (uint16_t *)(a1_slab + s1_a_tk);
    uint16_t *tv1 = (uint16_t *)(a1_slab + s1_a_tv);
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t d = 0u; d < dc_d; ++d) cs1[r * dc_d + d] = (float)(100u + r);
    }
    for (uint32_t n = 0u; n < 4u; ++n) {
        for (uint32_t d = 0u; d < dc_d; ++d) {
            tbx1[n * dc_d + d] = (float)(200u + n);
            tk1[n * dc_d + d] = (uint16_t)(300u + n);
            tv1[n * dc_d + d] = (uint16_t)(400u + n);
        }
    }
    hexrex_commit_tree_desc_t *cdesc = (hexrex_commit_tree_desc_t *)(a1_slab + s1_a_commit);
    memset(cdesc, 0, sizeof(*cdesc));
    cdesc->num_conv_layers = 1u;
    cdesc->num_attn_layers = 1u;
    cdesc->conv_dim = dc_d;
    cdesc->kv_row_bytes = dc_d * (uint32_t)sizeof(uint16_t);
    cdesc->conv_state_off[0] = s1_a_cstate;
    cdesc->tree_bx_off[0] = s1_a_tbx;
    cdesc->k_cache_off[0] = s1_a_kcache;
    cdesc->v_cache_off[0] = s1_a_vcache;
    cdesc->tree_k_off[0] = s1_a_tk;
    cdesc->tree_v_off[0] = s1_a_tv;
    cdesc->accepted_nodes[0] = 0u;
    cdesc->accepted_nodes[1] = 2u;

    const uint32_t slot1_f = HEXREX_FLAG_ARENA_SLOTS(1u, 1u);
    const uint32_t xslot_f = HEXREX_FLAG_ARENA_SLOTS(1u, 0u); /* Slot 1 acts -> Slot 0 weights! */
    hexrex_cmd_t s1_cmds[8];
    memset(s1_cmds, 0, sizeof(s1_cmds));
    /* 0: BIND_ARENA slot 1 */
    s1_cmds[0].opcode = HEXREX_OP_BIND_ARENA;
    s1_cmds[0].aux0 = 1u;
    s1_cmds[0].aux1 = 4u;
    s1_cmds[0].m = 5u;
    s1_cmds[0].b_va = sizeof(w1_slab);
    s1_cmds[0].c_va = sizeof(a1_slab);
    /* 1: DCONV2_HVX on slot 1 (full inval first, skip flush) */
    s1_cmds[1].opcode = HEXREX_OP_DCONV2_HVX;
    s1_cmds[1].flags = slot1_f | HEXREX_FLAG_SKIP_CACHE_FLUSH;
    s1_cmds[1].m = dc_m;
    s1_cmds[1].k = dc_d;
    s1_cmds[1].aux0 = dc_g;
    s1_cmds[1].a_va = s1_a_x;
    s1_cmds[1].d_va = s1_a_kc;
    s1_cmds[1].b_va = s1_w_base;
    s1_cmds[1].c_va = s1_a_out;
    /* 2: COPY_HVX on slot 1 (copy s1_a_out -> s1_a_copy with surgical flush) */
    s1_cmds[2].opcode = HEXREX_OP_COPY_HVX;
    s1_cmds[2].flags = slot1_f | HEXREX_FLAG_SKIP_CACHE_INVAL;
    s1_cmds[2].m = dc_m;
    s1_cmds[2].k = dc_d * (uint32_t)sizeof(float);
    s1_cmds[2].a_va = s1_a_out;
    s1_cmds[2].c_va = s1_a_copy;
    s1_cmds[2].sync_out_bytes = dc_m * dc_d * (uint32_t)sizeof(float);
    /* 3: Cross-Slot LM_HEAD_TOPK_HVX (Slot 1 acts -> Slot 0 real LFM3 FP16 weights, TOPK_ONLY) */
    s1_cmds[3].opcode = HEXREX_OP_LM_HEAD_TOPK_HVX;
    s1_cmds[3].flags = xslot_f | HEXREX_FLAG_LM_TOPK_ONLY | HEXREX_FLAG_SKIP_CACHE_INVAL;
    s1_cmds[3].m = dc_m;
    s1_cmds[3].n = dc_d;
    s1_cmds[3].k = dc_d;
    s1_cmds[3].aux0 = 8u;
    s1_cmds[3].a_va = s1_a_x;
    s1_cmds[3].b_va = w_conv_out_off;
    s1_cmds[3].c_va = s1_a_topk;
    s1_cmds[3].sync_out_bytes = dc_m * (uint32_t)sizeof(hexrex_topk_row_t);
    /* 4: Cross-Slot LM_HEAD_TOPK_HVX (Slot 1 acts -> Slot 0 weights, DUAL_OUT: full logits + Top-K) */
    s1_cmds[4].opcode = HEXREX_OP_LM_HEAD_TOPK_HVX;
    s1_cmds[4].flags = xslot_f | HEXREX_FLAG_LM_DUAL_OUT | HEXREX_FLAG_SKIP_CACHE_INVAL;
    s1_cmds[4].m = dc_m;
    s1_cmds[4].n = dc_d;
    s1_cmds[4].k = dc_d;
    s1_cmds[4].aux0 = 8u;
    s1_cmds[4].a_va = s1_a_x;
    s1_cmds[4].b_va = w_conv_out_off;
    s1_cmds[4].c_va = s1_a_logits;
    s1_cmds[4].d_va = s1_a_topk_dual;
    /* 5: Slot 1 MATMUL_HX2_HMX (2-bit affine 3.00 bpw, M=2, N=64, K=64) */
    s1_cmds[5].opcode = HEXREX_OP_MATMUL_HX2_HMX;
    s1_cmds[5].flags = slot1_f | HEXREX_FLAG_ACT_F32 | HEXREX_FLAG_SKIP_CACHE_INVAL;
    s1_cmds[5].m = dc_m;
    s1_cmds[5].n = dc_d;
    s1_cmds[5].k = dc_d;
    s1_cmds[5].a_va = s1_a_x;
    s1_cmds[5].b_va = s1_w_hx2;
    s1_cmds[5].c_va = s1_a_hx2_out;
    s1_cmds[5].sync_out_bytes = dc_m * dc_d * (uint32_t)sizeof(float);
    /* 6: COMMIT_TREE_HVX on slot 1 (commit 2 accepted nodes at cur_pos=1, full flush to host) */
    s1_cmds[6].opcode = HEXREX_OP_COMMIT_TREE_HVX;
    s1_cmds[6].flags = slot1_f | HEXREX_FLAG_SKIP_CACHE_INVAL;
    s1_cmds[6].m = 2u;
    s1_cmds[6].aux0 = 1u;
    s1_cmds[6].a_va = s1_a_commit;
    /* 7: UNBIND_ARENA slot 1 (leaving slot 0 untouched!) */
    s1_cmds[7].opcode = HEXREX_OP_UNBIND_ARENA;
    s1_cmds[7].aux0 = 1u;

    uint64_t cyc_slot1 = 0u;
    for (int i = 0; i < 8; ++i) {
        s1_cmds[i].seq = ++seq;
        while (!hexrex_ring_sq_push(shm, &s1_cmds[i])) sched_yield();
        hexrex_cpl_t cpl;
        while (!hexrex_ring_cq_pop(shm, &cpl)) sched_yield();
        if (cpl.seq != s1_cmds[i].seq || cpl.status != HEXREX_OK) {
            printf("[FAIL] Slot 1 multi-arena op %d failed: status=%d\n", i, (int)cpl.status);
            return 12;
        }
        cyc_slot1 += cpl.pcycles;
    }

    /* Verify Slot 1 DConv2 + COPY_HVX + Cross-Slot LM_HEAD_TOPK + HX2 + COMMIT_TREE_HVX */
    const float *got_cp = (const float *)(a1_slab + s1_a_copy);
    float s1_dc_err = 0.0f;
    for (uint32_t m = 0u; m < dc_m; ++m) {
        for (uint32_t d = 0u; d < dc_d; ++d) {
            uint32_t g = d / dc_g;
            float ref = (s1_base[d] + s1_kc[m * 4u * dc_ng + g]) * s1_x[m * dc_d + d];
            if (m > 0u) ref += (s1_base[dc_d + d] + s1_kc[m * 4u * dc_ng + dc_ng + g]) * s1_x[(m - 1u) * dc_d + d];
            float e = fabsf(got_cp[m * dc_d + d] - ref);
            if (e > s1_dc_err) s1_dc_err = e;
        }
    }
    const hexrex_topk_row_t *tk_only = (const hexrex_topk_row_t *)(a1_slab + s1_a_topk);
    const hexrex_topk_row_t *tk_dual = (const hexrex_topk_row_t *)(a1_slab + s1_a_topk_dual);
    const float *got_logits = (const float *)(a1_slab + s1_a_logits);
    const uint16_t *w0_f16 = (const uint16_t *)(w_slab + w_conv_out_off);
    bool xslot_topk_ok = true;
    float xslot_logit_err = 0.0f;
    for (uint32_t m = 0u; m < dc_m; ++m) {
        int32_t best_id = 0;
        float best_val = -1e30f;
        for (uint32_t v = 0u; v < dc_d; ++v) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < dc_d; ++k) {
                acc += s1_x[m * dc_d + k] * hexrex_fp16_to_f32(w0_f16[v * dc_d + k]);
            }
            float le = fabsf(got_logits[m * dc_d + v] - acc);
            if (le > xslot_logit_err) xslot_logit_err = le;
            if (acc > best_val) {
                best_val = acc;
                best_id = (int32_t)v;
            }
        }
        if (tk_only[m].ids[0] != best_id || tk_dual[m].ids[0] != best_id ||
            fabsf(tk_only[m].vals[0] - best_val) > 1e-3f) {
            xslot_topk_ok = false;
        }
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (tk_only[m].ids[j] != tk_dual[m].ids[j]) xslot_topk_ok = false;
        }
    }

    const float *got_hx2 = (const float *)(a1_slab + s1_a_hx2_out);
    float s1_hx2_err = 0.0f;
    for (uint32_t m = 0u; m < dc_m; ++m) {
        for (uint32_t n = 0u; n < dc_d; ++n) {
            uint32_t nt = n >> 5, nl = n & 31u;
            float ref = 0.0f;
            for (uint32_t kt = 0u; kt < 2u; ++kt) {
                const hx2_v81_tile_t *t = &s1_hx2[nt * 2u + kt];
                float mn = hexrex_fp16_to_f32(t->mins[nl]);
                float sc = hexrex_fp16_to_f32(t->scales[nl]);
                for (uint32_t kq = 0u; kq < 8u; ++kq) {
                    uint8_t b = t->qs[kq * 32u + nl];
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t k = kt * 32u + kq * 4u + j;
                        float xq = hexrex_fp16_to_f32(hexrex_f32_to_fp16(s1_x[m * dc_d + k]));
                        ref += xq * (mn + sc * (float)((b >> (j * 2u)) & 3u));
                    }
                }
            }
            float e = fabsf(got_hx2[m * dc_d + n] - ref);
            if (e > s1_hx2_err) s1_hx2_err = e;
        }
    }

    const uint16_t *kc1 = (const uint16_t *)(a1_slab + s1_a_kcache);
    const uint16_t *vc1 = (const uint16_t *)(a1_slab + s1_a_vcache);
    bool commit_ok =
        (cs1[0] == 102.0f && cs1[3u * dc_d] == 105.0f && cs1[4u * dc_d] == 200.0f && cs1[5u * dc_d] == 202.0f &&
         kc1[1u * dc_d] == 300u && kc1[2u * dc_d] == 302u && vc1[1u * dc_d] == 400u && vc1[2u * dc_d] == 402u);
    printf("[SKEL-SLOT1] BIND+DConv2+COPY+XSlotLMHead(TopK/Dual)+HX2+COMMIT+UNBIND: dc=%.6f xslot=%s(%.5f) "
           "hx2=%.5f commit=%s cyc=%llu\n",
           s1_dc_err, xslot_topk_ok ? "EXACT" : "FAIL", xslot_logit_err, s1_hx2_err, commit_ok ? "EXACT" : "FAIL",
           (unsigned long long)cyc_slot1);

    /* Shutdown live ring worker cleanly */
    hexrex_cmd_t stop_cmd;
    memset(&stop_cmd, 0, sizeof(stop_cmd));
    stop_cmd.seq = ++seq;
    stop_cmd.opcode = HEXREX_OP_SHUTDOWN;
    while (!hexrex_ring_sq_push(shm, &stop_cmd)) sched_yield();
    pthread_join(th_ring, NULL);

    if (warg.rc != AEE_SUCCESS || !(cos_l0_h_m1 >= 0.9999) || !(cos_l0_cs_m1 >= 0.9999) || !(cos_l0_h_m32 >= 0.9999) ||
        !(cos_l0_cs_m32 >= 0.9999) || s1_dc_err > 1e-5f || !xslot_topk_ok || xslot_logit_err > 1e-3f ||
        s1_hx2_err > 1e-3f || !commit_ok) {
        printf("[FAIL] Real LFM3-1.7B Full Layer-0 / Multi-Arena Slot 1 SPSC ring parity failed!\n");
        return 13;
    }

    /* 7. Clean close */
    if (hexrex_dsp_close(h) != AEE_SUCCESS) {
        printf("[FAIL] hexrex_dsp_close failed!\n");
        return 14;
    }

    printf("==================================================================\n");
    printf("ALL PRODUCTION FASTRPC SKEL + FULL LFM3 LAYER-0 HEXAGON GATES PASS\n");
    printf("==================================================================\n");
    return 0;
}
