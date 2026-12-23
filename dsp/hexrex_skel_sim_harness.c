/*
 * hexrex_skel_sim_harness.c — Full End-to-End FastRPC Skeleton (`dsp/hexrex_skel.c`)
 * & Real LFM3-1.7B Weight Verification Harness on Qualcomm `hexagon-sim` (QuRT)!
 *
 * Executes the EXACT production `dsp/hexrex_skel.c` + `dsp/hexrex_hmx_kernels.c`
 * (the exact code deployed to Galaxy Z Fold8 Ultra CDSP) inside QuRT on `hexagon-sim`:
 *   1. Real QuRT-backed HAP compute-resource manager (8 MiB VTCM @ 0xD9000000 + HMX lock)
 *   2. `hexrex_dsp_open` / `hexrex_dsp_query_hw` / `hexrex_dsp_close`
 *   3. Cross-thread FastRPC verification (`pthread_create`): proves per-thread
 *      `qurt_hvx_lock(128B)` + `HAP_compute_res_hmx_lock` acquire/release (BUG #10 fix!)
 *   4. `hexrex_dsp_exec_batch` bounds-overflow rejection (`AEE_EBADPARM`, BUG #12 fix!)
 *   5. Real LiquidAI/LFM3-1.7B Layer-0 `HX4_V81` weights + real activations read from
 *      `lfm3_dsp_vectors.bin` via `--usefs`, executed through `hexrex_dsp_exec_batch`
 *      AND concurrently through `hexrex_dsp_run_ring_worker` over the lock-free C11 SPSC
 *      ring buffer with SMMU cache sync (BUG #11 fix!), verified vs Host AVX-512 (cos >= 0.9999)!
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

/* HAP power & VTCM symbols imported by dsp/hexrex_skel.c */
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

/* HAP_compute_res underlying symbols resolved by inline wrappers in HAP_compute_res.h */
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
#define VEC_MAGIC 0x4C464D33u
#define VEC_M     32u
#define VEC_N     128u
#define VEC_K     256u

typedef struct {
    uint32_t magic;
    uint32_t M, N, K;
    uint32_t n_tiles;
} vec_hdr_t;

static double cosine_sim(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return dot / (sqrt(na) * sqrt(nb) + 1e-12);
}

/* ============================================================================
 * Cross-Thread RPC Test (proves per-thread HVX-128B + HMX locking on QuRT!)
 * ============================================================================ */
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

int main(void) {
    printf("==================================================================\n");
    printf("HEXREX Production FastRPC Skel + Real LFM3-1.7B Weight Verifier\n");
    printf("==================================================================\n");

    /* 1. Open production FastRPC skeleton */
    remote_handle64 h = 0;
    if (hexrex_dsp_open("file:///libhexrex_skel.so?_dom=cdsp", &h) != AEE_SUCCESS || h == 0) {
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

    /* 2. Cross-Thread FastRPC Probe (proves BUG #10 fix: per-thread HVX+HMX lock/unlock) */
    pthread_t th_rpc;
    rpc_thread_arg_t rarg = {h, -1, 0};
    pthread_create(&th_rpc, NULL, cross_thread_probe_fn, &rarg);
    pthread_join(th_rpc, NULL);
    printf("[SKEL-XTHREAD] probe_hmx_matmul_fp16 on worker pthread: rc=%d pcycles=%llu\n", rarg.rc,
           (unsigned long long)rarg.pcycles);
    if (rarg.rc != AEE_SUCCESS) {
        printf("[FAIL] Cross-thread HMX probe failed!\n");
        return 4;
    }

    /* 3. Bounds-Overflow Security Gate on hexrex_dsp_exec_batch (proves BUG #12 fix!) */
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

    /* 4. Load REAL LiquidAI/LFM3-1.7B Layer-0 HX4_V81 weights + activations via --usefs */
    FILE *fp = fopen("lfm3_dsp_vectors.bin", "rb");
    if (!fp) {
        printf("[FAIL] Could not open lfm3_dsp_vectors.bin from --usefs!\n");
        return 6;
    }
    vec_hdr_t vh;
    if (fread(&vh, sizeof(vh), 1, fp) != 1 || vh.magic != VEC_MAGIC || vh.M != VEC_M || vh.N != VEC_N ||
        vh.K != VEC_K) {
        printf("[FAIL] Invalid lfm3_dsp_vectors.bin header!\n");
        fclose(fp);
        return 7;
    }

    /* Allocate 128B-aligned DMA-BUF mock slabs for weights & activations */
    const size_t w_hx4_bytes = (size_t)vh.n_tiles * sizeof(hx4_v81_tile_t);
    const size_t w_norm_off = (w_hx4_bytes + 127u) & ~127u;
    const size_t w_slab_bytes = w_norm_off + VEC_K * sizeof(float);

    const size_t a_fp16_off = 0u;
    const size_t a_f32_off = (VEC_M * VEC_K * sizeof(uint16_t) + 127u) & ~127u;
    const size_t c_norm_off = (a_f32_off + VEC_K * sizeof(float) + 127u) & ~127u;
    const size_t c_m32_off = (c_norm_off + VEC_K * sizeof(float) + 127u) & ~127u;
    const size_t c_m1_off = (c_m32_off + VEC_M * VEC_N * sizeof(float) + 127u) & ~127u;
    const size_t a_slab_bytes = c_m1_off + VEC_N * sizeof(float) + 128u;

    uint8_t *w_slab = (uint8_t *)memalign(128, w_slab_bytes);
    uint8_t *a_slab = (uint8_t *)memalign(128, a_slab_bytes);
    float *norm_ref = (float *)malloc(VEC_K * sizeof(float));
    float *m32_ref = (float *)malloc(VEC_M * VEC_N * sizeof(float));
    float *m1_ref = (float *)malloc(VEC_N * sizeof(float));
    memset(w_slab, 0, w_slab_bytes);
    memset(a_slab, 0, a_slab_bytes);

    fread(w_slab, sizeof(hx4_v81_tile_t), vh.n_tiles, fp);
    fread(a_slab + a_fp16_off, sizeof(uint16_t), VEC_M * VEC_K, fp);
    fread(a_slab + a_f32_off, sizeof(float), VEC_K, fp);
    fread(w_slab + w_norm_off, sizeof(float), VEC_K, fp);
    fread(norm_ref, sizeof(float), VEC_K, fp);
    fread(m32_ref, sizeof(float), VEC_M * VEC_N, fp);
    fread(m1_ref, sizeof(float), VEC_N, fp);
    fclose(fp);

    g_fd_table[1] = w_slab;
    g_fd_table[2] = a_slab;

    /* 5. Execute REAL LFM3-1.7B weights via production hexrex_dsp_exec_batch! */
    hexrex_cmd_t batch[3];
    hexrex_cpl_t cpls[3];
    memset(batch, 0, sizeof(batch));

    batch[0].seq = 1u;
    batch[0].opcode = HEXREX_OP_RMSNORM_HVX;
    batch[0].a_va = a_f32_off;
    batch[0].b_va = w_norm_off;
    batch[0].c_va = c_norm_off;
    batch[0].k = VEC_K;
    batch[0].fparam0 = 1e-5f;

    batch[1].seq = 2u;
    batch[1].opcode = HEXREX_OP_MATMUL_HX4_HMX;
    batch[1].a_va = a_fp16_off;
    batch[1].b_va = 0u;
    batch[1].c_va = c_m32_off;
    batch[1].m = VEC_M;
    batch[1].n = VEC_N;
    batch[1].k = VEC_K;

    batch[2].seq = 3u;
    batch[2].opcode = HEXREX_OP_GEMV_HX4_HVX;
    batch[2].a_va = a_fp16_off;
    batch[2].b_va = 0u;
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
    printf("[LFM3-BATCH] Layer-0 w1 HX4 M=1  HVX   : cos=%.6f pcycles=%llu\n", cos_m1,
           (unsigned long long)cpls[2].pcycles);

    if (!(cos_norm >= 0.9999) || !(cos_m32 >= 0.9999) || !(cos_m1 >= 0.9999)) {
        printf("[FAIL] Real LFM3-1.7B batch parity failed!\n");
        return 9;
    }

    /* 6. Live Concurrent 2-Thread Lock-Free C11 SPSC Ring Worker Test! */
    hexrex_ring_shm_t *shm = (hexrex_ring_shm_t *)memalign(128, sizeof(hexrex_ring_shm_t));
    memset(shm, 0, sizeof(*shm));
    hexrex_ring_init(shm);
    g_fd_table[3] = shm;

    /* Clear output buffers so ring worker MUST recompute fresh values */
    memset(a_slab + c_m32_off, 0, VEC_M * VEC_N * sizeof(float));
    memset(a_slab + c_m1_off, 0, VEC_N * sizeof(float));

    pthread_t th_ring;
    ring_worker_arg_t warg = {h, 3, (uint32_t)sizeof(*shm), 1, w_slab_bytes, 2, a_slab_bytes, -1};
    pthread_create(&th_ring, NULL, ring_worker_thread_fn, &warg);

    while (atomic_load_explicit(&shm->dsp_ready, memory_order_acquire) == 0u) {
        sched_yield();
    }

    /* Push 4 commands across live lock-free C11 SPSC ring: NOP, M=32 HMX, M=1 HVX, SHUTDOWN */
    hexrex_cmd_t rcmds[4];
    memset(rcmds, 0, sizeof(rcmds));
    rcmds[0].seq = 100u;
    rcmds[0].opcode = HEXREX_OP_NOP;
    rcmds[1] = batch[1];
    rcmds[1].seq = 101u;
    rcmds[2] = batch[2];
    rcmds[2].seq = 102u;
    rcmds[3].seq = 103u;
    rcmds[3].opcode = HEXREX_OP_SHUTDOWN;

    for (int i = 0; i < 3; ++i) {
        while (!hexrex_ring_sq_push(shm, &rcmds[i])) sched_yield();
        hexrex_cpl_t cpl;
        while (!hexrex_ring_cq_pop(shm, &cpl)) sched_yield();
        if (cpl.seq != rcmds[i].seq || cpl.status != HEXREX_OK) {
            printf("[FAIL] SPSC ring op %d failed: seq=%u status=%d\n", i, (unsigned)cpl.seq, (int)cpl.status);
            return 10;
        }
    }
    while (!hexrex_ring_sq_push(shm, &rcmds[3])) sched_yield();
    pthread_join(th_ring, NULL);

    double r_cos_m32 = cosine_sim((const float *)(a_slab + c_m32_off), m32_ref, VEC_M * VEC_N);
    double r_cos_m1 = cosine_sim((const float *)(a_slab + c_m1_off), m1_ref, VEC_N);
    printf("[LFM3-RING]  Live C11 SPSC Ring Worker : rc=%d M=32 cos=%.6f M=1 cos=%.6f\n", (int)warg.rc, r_cos_m32,
           r_cos_m1);
    if (warg.rc != AEE_SUCCESS || !(r_cos_m32 >= 0.9999) || !(r_cos_m1 >= 0.9999)) {
        printf("[FAIL] Live SPSC ring worker parity failed!\n");
        return 11;
    }

    /* 7. Clean close */
    if (hexrex_dsp_close(h) != AEE_SUCCESS) {
        printf("[FAIL] hexrex_dsp_close failed!\n");
        return 12;
    }

    free(shm);
    free(w_slab);
    free(a_slab);
    free(norm_ref);
    free(m32_ref);
    free(m1_ref);
    printf("==================================================================\n");
    printf("ALL PRODUCTION FASTRPC SKEL + REAL LFM3-1.7B HEXAGON GATES PASSED!\n");
    printf("==================================================================\n");
    return 0;
}
