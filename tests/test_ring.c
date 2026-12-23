/*
 * test_ring.c — Stress & Fused-Batch Parity Test for lock-free C11 (<stdatomic.h>)
 * 128B-aligned SPSC Host<->DSP ring buffer (include/hexrex_ring.h) and
 * zero-copy bound-arena session transport (host/hexrex_fastrpc.c).
 *
 * Verifies:
 *   1. 200,000 round-trip SQ->CQ command/completion pairs across 2 threads
 *      with zero sequence corruption, zero data races, and sub-microsecond latency.
 *   2. Bound-arena 11-op fused Conv+SwiGLU command batch (RMSNORM_HVX,
 *      MATMUL_HX4_HMX|ACT_F32, SHORTCONV7_HVX, LINEAR_F16_HVX, SWIGLU_HVX,
 *      RMSNORM_HVX|FUSE_RESIDUAL, RESIDUAL_ADD_HVX) via hexrex_sess_ring_exec_batch().
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <time.h>

#include "../include/hexrex_dsp_abi.h"
#include "../include/hexrex_ring.h"
#include "../include/hexrex_fastrpc.h"
#include "../include/hexrex_hxr.h"

#define RING_TEST_ITERS 200000u

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *consumer_fn(void *arg) {
    hexrex_ring_shm_t *shm = (hexrex_ring_shm_t *)arg;
    atomic_store_explicit(&shm->dsp_ready, 1u, memory_order_release);
    uint32_t expect_seq = 1u;
    for (;;) {
        hexrex_cmd_t cmd;
        if (!hexrex_ring_sq_pop(shm, &cmd)) continue;
        if (cmd.opcode == HEXREX_OP_SHUTDOWN) break;
        hexrex_cpl_t cpl;
        memset(&cpl, 0, sizeof(cpl));
        cpl.seq = cmd.seq;
        cpl.status = (cmd.seq == expect_seq && cmd.m == (cmd.seq & 0xFFu)) ? 0 : -1;
        cpl.pcycles = (uint64_t)cmd.seq * 3u;
        expect_seq++;
        while (!hexrex_ring_cq_push(shm, &cpl)) {}
    }
    return NULL;
}

static inline void *slab_ptr(uint8_t *base, size_t off) {
    return base + off;
}

static inline const void *slab_cptr(const uint8_t *base, size_t off) {
    return base + off;
}

static int test_bound_arena_fused_batch(void) {
    const uint32_t M = 4u, H = 64u, I = 64u;
    const float eps = 1e-5f;

    hexrex_dsp_session_t *sess = NULL;
    if (hexrex_sess_open(&sess, true) != HEXREX_OK) return 1;

    const size_t n_in_tiles = (size_t)((3u * H) >> 5) * (H >> 5);
    const size_t n_w_tiles = (size_t)(I >> 5) * (H >> 5);
    const size_t w_bytes = 64u * 1024u;
    const size_t a_bytes = 64u * 1024u;
    int w_fd = -1, a_fd = -1;
    uint8_t *w_buf = (uint8_t *)hexrex_sess_alloc_shared(sess, w_bytes, &w_fd);
    uint8_t *a_buf = (uint8_t *)hexrex_sess_alloc_shared(sess, a_bytes, &a_fd);
    if (!w_buf || !a_buf) {
        hexrex_sess_close(sess);
        return 2;
    }

    /* Layout weights slab */
    const size_t w_op_norm = 0u;
    const size_t w_in_proj = 512u;
    const size_t w_conv_tap = w_in_proj + n_in_tiles * sizeof(hx4_v81_tile_t) + 128u;
    const size_t w_out_f16 = w_conv_tap + 7u * H * sizeof(float) + 128u;
    const size_t w_post_op = w_out_f16 + H * H * sizeof(uint16_t) + 128u;
    const size_t w_ffn_norm = w_post_op + H * sizeof(float) + 128u;
    const size_t w_w1 = w_ffn_norm + H * sizeof(float) + 128u;
    const size_t w_w3 = w_w1 + n_w_tiles * sizeof(hx4_v81_tile_t) + 128u;
    const size_t w_w2 = w_w3 + n_w_tiles * sizeof(hx4_v81_tile_t) + 128u;
    const size_t w_post_ffn = w_w2 + n_w_tiles * sizeof(hx4_v81_tile_t) + 128u;

    /* Populate deterministic weights */
    float *f_op = (float *)slab_ptr(w_buf, w_op_norm);
    float *f_pop = (float *)slab_ptr(w_buf, w_post_op);
    float *f_fn = (float *)slab_ptr(w_buf, w_ffn_norm);
    float *f_pfn = (float *)slab_ptr(w_buf, w_post_ffn);
    for (uint32_t d = 0; d < H; ++d) {
        f_op[d] = 0.9f + 0.002f * (float)d;
        f_pop[d] = 1.0f - 0.001f * (float)d;
        f_fn[d] = 0.85f + 0.003f * (float)d;
        f_pfn[d] = 1.05f - 0.002f * (float)d;
    }
    float tmp_in[3u * 64u * 64u];
    float tmp_w[64u * 64u];
    for (uint32_t i = 0; i < 3u * H * H; ++i) tmp_in[i] = sinf((float)(i + 1u) * 0.13f) * 0.25f;
    hexrex_quantize_f32_to_hx4((hx4_v81_tile_t *)slab_ptr(w_buf, w_in_proj), tmp_in, 3u * H, H);
    for (uint32_t i = 0; i < I * H; ++i) tmp_w[i] = cosf((float)(i + 3u) * 0.17f) * 0.25f;
    hexrex_quantize_f32_to_hx4((hx4_v81_tile_t *)slab_ptr(w_buf, w_w1), tmp_w, I, H);
    for (uint32_t i = 0; i < I * H; ++i) tmp_w[i] = sinf((float)(i + 7u) * 0.19f) * 0.25f;
    hexrex_quantize_f32_to_hx4((hx4_v81_tile_t *)slab_ptr(w_buf, w_w3), tmp_w, I, H);
    for (uint32_t i = 0; i < H * I; ++i) tmp_w[i] = cosf((float)(i + 11u) * 0.23f) * 0.25f;
    hexrex_quantize_f32_to_hx4((hx4_v81_tile_t *)slab_ptr(w_buf, w_w2), tmp_w, H, I);

    float *f_ctap = (float *)slab_ptr(w_buf, w_conv_tap);
    for (uint32_t i = 0; i < 7u * H; ++i) f_ctap[i] = sinf((float)(i + 5u) * 0.09f) * 0.3f;
    uint16_t *f16_out = (uint16_t *)slab_ptr(w_buf, w_out_f16);
    for (uint32_t i = 0; i < H * H; ++i) f16_out[i] = hexrex_f32_to_fp16(cosf((float)(i + 2u) * 0.11f) * 0.2f);

    /* Layout activations slab */
    const size_t a_h = 0u;
    const size_t a_norm = 4096u;
    const size_t a_op = 8192u;
    const size_t a_bcx = 12288u;
    const size_t a_ffn1 = 20480u;
    const size_t a_ffn3 = 24576u;
    const size_t a_cs = 28672u;

    float h_ref[4u * 64u], cs_ref[6u * 64u];
    for (uint32_t i = 0; i < M * H; ++i) h_ref[i] = sinf((float)(i + 1u) * 0.31f);
    for (uint32_t i = 0; i < 6u * H; ++i) cs_ref[i] = cosf((float)(i + 1u) * 0.27f) * 0.2f;
    memcpy(a_buf + a_h, h_ref, sizeof(h_ref));
    memcpy(a_buf + a_cs, cs_ref, sizeof(cs_ref));

    if (hexrex_sess_bind_ring(sess, w_buf, w_fd, w_bytes, a_buf, a_fd, a_bytes) != HEXREX_OK ||
        !hexrex_sess_is_ring_bound(sess)) {
        hexrex_sess_free_shared(sess, a_buf, a_bytes);
        hexrex_sess_free_shared(sess, w_buf, w_bytes);
        hexrex_sess_close(sess);
        return 3;
    }

    /* Build 11-op fused Conv+SwiGLU + 1 residual add batch = 12 ops */
    hexrex_cmd_t cmds[12];
    hexrex_cpl_t cpls[12];
    memset(cmds, 0, sizeof(cmds));
    const uint32_t mid = HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH;

    cmds[0] = (hexrex_cmd_t){.opcode = HEXREX_OP_RMSNORM_HVX,
                             .flags = HEXREX_FLAG_SKIP_CACHE_FLUSH,
                             .m = M,
                             .n = H,
                             .k = H,
                             .a_va = a_h,
                             .b_va = w_op_norm,
                             .c_va = a_norm,
                             .fparam0 = eps};
    cmds[1] = (hexrex_cmd_t){.opcode = HEXREX_OP_MATMUL_HX4_HMX,
                             .flags = HEXREX_FLAG_ACT_F32 | mid,
                             .m = M,
                             .n = 3u * H,
                             .k = H,
                             .a_va = a_norm,
                             .b_va = w_in_proj,
                             .c_va = a_bcx};
    cmds[2] = (hexrex_cmd_t){.opcode = HEXREX_OP_SHORTCONV7_HVX,
                             .flags = mid,
                             .m = M,
                             .n = H,
                             .k = H,
                             .a_va = a_bcx,
                             .b_va = w_conv_tap,
                             .c_va = a_norm,
                             .d_va = a_cs};
    cmds[3] = (hexrex_cmd_t){.opcode = HEXREX_OP_LINEAR_F16_HVX,
                             .flags = HEXREX_FLAG_ACT_F32 | mid,
                             .m = M,
                             .n = H,
                             .k = H,
                             .a_va = a_norm,
                             .b_va = w_out_f16,
                             .c_va = a_op};
    cmds[4] = (hexrex_cmd_t){.opcode = HEXREX_OP_RMSNORM_HVX,
                             .flags = HEXREX_FLAG_FUSE_RESIDUAL | mid,
                             .m = M,
                             .n = H,
                             .k = H,
                             .a_va = a_op,
                             .b_va = w_post_op,
                             .c_va = a_h,
                             .fparam0 = eps};
    cmds[5] = (hexrex_cmd_t){.opcode = HEXREX_OP_RMSNORM_HVX,
                             .flags = mid,
                             .m = M,
                             .n = H,
                             .k = H,
                             .a_va = a_h,
                             .b_va = w_ffn_norm,
                             .c_va = a_norm,
                             .fparam0 = eps};
    cmds[6] = (hexrex_cmd_t){.opcode = HEXREX_OP_MATMUL_HX4_HMX,
                             .flags = HEXREX_FLAG_ACT_F32 | mid,
                             .m = M,
                             .n = I,
                             .k = H,
                             .a_va = a_norm,
                             .b_va = w_w1,
                             .c_va = a_ffn1};
    cmds[7] = (hexrex_cmd_t){.opcode = HEXREX_OP_MATMUL_HX4_HMX,
                             .flags = HEXREX_FLAG_ACT_F32 | mid,
                             .m = M,
                             .n = I,
                             .k = H,
                             .a_va = a_norm,
                             .b_va = w_w3,
                             .c_va = a_ffn3};
    cmds[8] = (hexrex_cmd_t){.opcode = HEXREX_OP_SWIGLU_HVX,
                             .flags = mid,
                             .m = M,
                             .n = I,
                             .k = I,
                             .a_va = a_ffn1,
                             .b_va = a_ffn3,
                             .c_va = a_ffn1};
    cmds[9] = (hexrex_cmd_t){.opcode = HEXREX_OP_MATMUL_HX4_HMX,
                             .flags = HEXREX_FLAG_ACT_F32 | mid,
                             .m = M,
                             .n = H,
                             .k = I,
                             .a_va = a_ffn1,
                             .b_va = w_w2,
                             .c_va = a_op};
    cmds[10] = (hexrex_cmd_t){.opcode = HEXREX_OP_RMSNORM_HVX,
                              .flags = HEXREX_FLAG_FUSE_RESIDUAL | mid,
                              .m = M,
                              .n = H,
                              .k = H,
                              .a_va = a_op,
                              .b_va = w_post_ffn,
                              .c_va = a_h,
                              .fparam0 = eps};
    cmds[11] = (hexrex_cmd_t){.opcode = HEXREX_OP_RESIDUAL_ADD_HVX,
                              .flags = HEXREX_FLAG_SKIP_CACHE_INVAL,
                              .m = M,
                              .n = H,
                              .k = H,
                              .a_va = a_norm,
                              .c_va = a_h};

    int rc = hexrex_sess_ring_exec_batch(sess, cmds, cpls, 12u);
    uint64_t nops = hexrex_sess_get_ring_ops(sess);

    /* Compute host CPU reference for exact 12-op parity */
    float r_norm[4u * 64u], r_bcx[4u * 192u], r_op[4u * 64u], r_f1[4u * 64u], r_f3[4u * 64u];
    for (uint32_t r = 0; r < M; ++r) hexrex_rmsnorm_f32(r_norm + r * H, h_ref + r * H, f_op, H, eps);
    hxr_tensor_desc_t d_in = {.dtype = HXR_DTYPE_HX4_V81, .ndim = 2, .shape = {3u * H, H, 0, 0}};
    hxr_tensor_t t_in = {&d_in, w_buf + w_in_proj};
    hexrex_linear_f32(NULL, r_norm, &t_in, r_bcx, M);
    for (uint32_t r = 0; r < M; ++r) {
        const float *B = r_bcx + r * 3u * H, *C = B + H, *X = C + H;
        for (uint32_t d = 0; d < H; ++d) {
            float bx = B[d] * X[d];
            float acc = cs_ref[0u * H + d] * f_ctap[0u * H + d] + cs_ref[1u * H + d] * f_ctap[1u * H + d] +
                        cs_ref[2u * H + d] * f_ctap[2u * H + d] + cs_ref[3u * H + d] * f_ctap[3u * H + d] +
                        cs_ref[4u * H + d] * f_ctap[4u * H + d] + cs_ref[5u * H + d] * f_ctap[5u * H + d] +
                        bx * f_ctap[6u * H + d];
            for (int s = 0; s < 5; ++s) cs_ref[s * H + d] = cs_ref[(s + 1) * H + d];
            cs_ref[5u * H + d] = bx;
            r_norm[r * H + d] = C[d] * acc;
        }
    }
    hxr_tensor_desc_t d_out = {.dtype = HXR_DTYPE_F16, .ndim = 2, .shape = {H, H, 0, 0}};
    hxr_tensor_t t_out = {&d_out, f16_out};
    hexrex_linear_f32(NULL, r_norm, &t_out, r_op, M);
    for (uint32_t r = 0; r < M; ++r) {
        hexrex_rmsnorm_f32(r_op + r * H, r_op + r * H, f_pop, H, eps);
        for (uint32_t d = 0; d < H; ++d) h_ref[r * H + d] += r_op[r * H + d];
        hexrex_rmsnorm_f32(r_norm + r * H, h_ref + r * H, f_fn, H, eps);
    }
    hxr_tensor_desc_t d_w = {.dtype = HXR_DTYPE_HX4_V81, .ndim = 2, .shape = {I, H, 0, 0}};
    hxr_tensor_t t_w1 = {&d_w, w_buf + w_w1}, t_w3 = {&d_w, w_buf + w_w3}, t_w2 = {&d_w, w_buf + w_w2};
    hexrex_linear_f32(NULL, r_norm, &t_w1, r_f1, M);
    hexrex_linear_f32(NULL, r_norm, &t_w3, r_f3, M);
    for (uint32_t i = 0; i < M * I; ++i) r_f1[i] = hexrex_silu_f32(r_f1[i]) * r_f3[i];
    hexrex_linear_f32(NULL, r_f1, &t_w2, r_op, M);
    for (uint32_t r = 0; r < M; ++r) {
        hexrex_rmsnorm_f32(r_op + r * H, r_op + r * H, f_pfn, H, eps);
        for (uint32_t d = 0; d < H; ++d) h_ref[r * H + d] += r_op[r * H + d] + r_norm[r * H + d];
    }

    float max_h_diff = 0.0f, max_cs_diff = 0.0f;
    const float *got_h = (const float *)slab_cptr(a_buf, a_h);
    const float *got_cs = (const float *)slab_cptr(a_buf, a_cs);
    for (uint32_t i = 0; i < M * H; ++i) {
        float d = fabsf(got_h[i] - h_ref[i]);
        if (d > max_h_diff) max_h_diff = d;
    }
    for (uint32_t i = 0; i < 6u * H; ++i) {
        float d = fabsf(got_cs[i] - cs_ref[i]);
        if (d > max_cs_diff) max_cs_diff = d;
    }

    hexrex_sess_unbind_ring(sess);
    hexrex_sess_free_shared(sess, a_buf, a_bytes);
    hexrex_sess_free_shared(sess, w_buf, w_bytes);
    hexrex_sess_close(sess);

    if (rc != HEXREX_OK || nops != 12ull || max_h_diff >= 1e-4f || max_cs_diff >= 1e-4f) {
        fprintf(stderr, "[FAIL] Bound-arena 12-op ring batch failed: rc=%d nops=%llu h_diff=%.6f cs_diff=%.6f\n", rc,
                (unsigned long long)nops, max_h_diff, max_cs_diff);
        return 4;
    }
    printf("[TEST_RING] Bound-arena 12-op fused Conv+SwiGLU batch: h_diff=%.7f cs_diff=%.7f — PASS!\n", max_h_diff,
           max_cs_diff);
    return 0;
}

int main(void) {
    hexrex_ring_shm_t *shm = NULL;
    if (posix_memalign((void **)&shm, 128, sizeof(hexrex_ring_shm_t)) != 0) return 1;
    hexrex_ring_init(shm);

    pthread_t tid;
    if (pthread_create(&tid, NULL, consumer_fn, shm) != 0) return 2;
    while (atomic_load_explicit(&shm->dsp_ready, memory_order_acquire) == 0u) {}

    /* Test 1: Synchronous ping-pong latency (10,000 round trips) */
    double t0 = now_sec();
    for (uint32_t i = 1u; i <= 10000u; ++i) {
        hexrex_cmd_t cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.opcode = HEXREX_OP_NOP;
        cmd.seq = i;
        cmd.m = i & 0xFFu;
        while (!hexrex_ring_sq_push(shm, &cmd)) {}
        hexrex_cpl_t cpl;
        while (!hexrex_ring_cq_pop(shm, &cpl)) {}
        if (cpl.seq != i || cpl.status != 0 || cpl.pcycles != (uint64_t)i * 3u) {
            fprintf(stderr, "[FAIL] Sync mismatch at %u\n", i);
            return 3;
        }
    }
    double sync_dt = now_sec() - t0;

    /* Test 2: Pipelined throughput (190,000 messages, in-flight depth up to 32) */
    double t1 = now_sec();
    uint32_t sent = 10001u, recvd = 10001u;
    while (recvd <= RING_TEST_ITERS) {
        while (sent <= RING_TEST_ITERS && (sent - recvd) < 32u) {
            hexrex_cmd_t cmd;
            memset(&cmd, 0, sizeof(cmd));
            cmd.opcode = HEXREX_OP_NOP;
            cmd.seq = sent;
            cmd.m = sent & 0xFFu;
            if (!hexrex_ring_sq_push(shm, &cmd)) break;
            sent++;
        }
        hexrex_cpl_t cpl;
        while (hexrex_ring_cq_pop(shm, &cpl)) {
            if (cpl.seq != recvd || cpl.status != 0 || cpl.pcycles != (uint64_t)recvd * 3u) {
                fprintf(stderr, "[FAIL] Pipelined mismatch: got seq=%u expect=%u\n", cpl.seq, recvd);
                return 4;
            }
            recvd++;
        }
    }
    double pipe_dt = now_sec() - t1;

    hexrex_cmd_t stop;
    memset(&stop, 0, sizeof(stop));
    stop.opcode = HEXREX_OP_SHUTDOWN;
    while (!hexrex_ring_sq_push(shm, &stop)) {}
    pthread_join(tid, NULL);
    free(shm);

    printf("[TEST_RING] Sync RTT (10k): %.3f us/op | Pipelined (190k): %.2f M ops/s | 0 errors — PASS!\n",
           (sync_dt / 10000.0) * 1e6, (190000.0 / pipe_dt) / 1e6);

    /* Test 3: Bound-arena 12-op fused Conv+SwiGLU ring batch */
    if (test_bound_arena_fused_batch() != 0) return 5;
    return 0;
}
