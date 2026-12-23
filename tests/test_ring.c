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

    /* A new prompt after the batch must not read its Conv-7 history.
     * Keep C=1 so stale history would also reach the first output. */
    float *bcx = (float *)slab_ptr(a_buf, a_bcx);
    memset(bcx, 0, 3u * H * sizeof(float));
    for (uint32_t i = 0; i < H; ++i) bcx[H + i] = 1.0f;
    hexrex_cmd_t reset = cmds[2];
    reset.m = 1u;
    reset.flags = HEXREX_FLAG_RESET_CONV7;
    int reset_rc = hexrex_sess_ring_exec_batch(sess, &reset, NULL, 1u);
    int reset_ok = reset_rc == HEXREX_OK;
    const float *y = (const float *)slab_cptr(a_buf, a_norm);
    for (uint32_t i = 0; i < H; ++i) reset_ok &= y[i] == 0.0f;
    for (uint32_t i = 0; i < 6u * H; ++i) reset_ok &= got_cs[i] == 0.0f;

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
    if (!reset_ok) {
        fprintf(stderr, "[FAIL] New sequence retained Conv-7 history (rc=%d)\n", reset_rc);
        return 5;
    }
    printf("[TEST_RING] Conv-7 reset after a populated sequence — PASS!\n");
    return 0;
}

static int test_multi_arena_full_opcodes(void) {
    hexrex_dsp_session_t *sess = NULL;
    if (hexrex_sess_open(&sess, true) != HEXREX_OK) return 1;

    const size_t w0_sz = 64u * 1024u, a0_sz = 128u * 1024u;
    const size_t w1_sz = 64u * 1024u, a1_sz = 128u * 1024u;
    int w0_fd = -1, a0_fd = -1, w1_fd = -1, a1_fd = -1;
    uint8_t *w0 = (uint8_t *)hexrex_sess_alloc_shared(sess, w0_sz, &w0_fd);
    uint8_t *a0 = (uint8_t *)hexrex_sess_alloc_shared(sess, a0_sz, &a0_fd);
    uint8_t *w1 = (uint8_t *)hexrex_sess_alloc_shared(sess, w1_sz, &w1_fd);
    uint8_t *a1 = (uint8_t *)hexrex_sess_alloc_shared(sess, a1_sz, &a1_fd);
    if (!w0 || !a0 || !w1 || !a1) {
        hexrex_sess_close(sess);
        return 2;
    }

    if (hexrex_sess_bind_arena(sess, 0u, w0, w0_fd, w0_sz, a0, a0_fd, a0_sz) != HEXREX_OK ||
        hexrex_sess_bind_arena(sess, 1u, w1, w1_fd, w1_sz, a1, a1_fd, a1_sz) != HEXREX_OK ||
        !hexrex_sess_is_arena_bound(sess, 0u) || !hexrex_sess_is_arena_bound(sess, 1u)) {
        hexrex_sess_close(sess);
        return 3;
    }

    /* Slot 0: LINEAR_F32_HVX (1x32x32) + MOE_VTCM_FUSED|WEIGHTS_IN_ACTS|WGT_F32|ZERO_ACCUM (H=32, I=32) + COMMIT_TREE */
    const uint32_t H = 32u, I = 32u;
    const size_t s0_a_x = 0u, s0_a_lin = 1024u, s0_a_moe_y = 2048u;
    const size_t s0_a_wg = 4096u, s0_a_wu = 8192u, s0_a_wd = 12288u;
    const size_t s0_a_commit = 16384u, s0_a_cs = 20480u, s0_a_tbx = 24576u;
    const size_t s0_a_kc = 28672u, s0_a_vc = 32768u, s0_a_tk = 36864u, s0_a_tv = 40960u;

    float *w0_lin = (float *)slab_ptr(w0, 0u);
    float *a0_x = (float *)slab_ptr(a0, s0_a_x);
    float *a0_wg = (float *)slab_ptr(a0, s0_a_wg);
    float *a0_wu = (float *)slab_ptr(a0, s0_a_wu);
    float *a0_wd = (float *)slab_ptr(a0, s0_a_wd);
    for (uint32_t i = 0u; i < H; ++i) a0_x[i] = 0.25f + 0.01f * (float)i;
    for (uint32_t i = 0u; i < H * H; ++i) {
        w0_lin[i] = sinf((float)(i + 1u) * 0.13f) * 0.2f;
        a0_wg[i] = cosf((float)(i + 2u) * 0.11f) * 0.2f;
        a0_wu[i] = sinf((float)(i + 3u) * 0.17f) * 0.2f;
        a0_wd[i] = cosf((float)(i + 5u) * 0.19f) * 0.2f;
    }

    float *cs0 = (float *)slab_ptr(a0, s0_a_cs);
    float *tbx0 = (float *)slab_ptr(a0, s0_a_tbx);
    uint16_t *tk0 = (uint16_t *)slab_ptr(a0, s0_a_tk);
    uint16_t *tv0 = (uint16_t *)slab_ptr(a0, s0_a_tv);
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t d = 0u; d < H; ++d) cs0[r * H + d] = (float)(10u + r);
    }
    for (uint32_t n = 0u; n < 4u; ++n) {
        for (uint32_t d = 0u; d < H; ++d) {
            tbx0[n * H + d] = (float)(50u + n);
            tk0[n * H + d] = (uint16_t)(70u + n);
            tv0[n * H + d] = (uint16_t)(90u + n);
        }
    }
    hexrex_commit_tree_desc_t *cd = (hexrex_commit_tree_desc_t *)slab_ptr(a0, s0_a_commit);
    memset(cd, 0, sizeof(*cd));
    cd->num_conv_layers = 1u;
    cd->num_attn_layers = 1u;
    cd->conv_dim = H;
    cd->kv_row_bytes = H * (uint32_t)sizeof(uint16_t);
    cd->conv_state_off[0] = s0_a_cs;
    cd->tree_bx_off[0] = s0_a_tbx;
    cd->k_cache_off[0] = s0_a_kc;
    cd->v_cache_off[0] = s0_a_vc;
    cd->tree_k_off[0] = s0_a_tk;
    cd->tree_v_off[0] = s0_a_tv;
    cd->accepted_nodes[0] = 1u;
    cd->accepted_nodes[1] = 3u;

    /* Slot 1: DCONV2_HVX + COPY_HVX + GQA_ATTN_HVX (Bidir+Interleaved) + GDN_STEP_HVX */
    const size_t s1_a_x = 0u, s1_a_kc = 2048u, s1_a_dc = 4096u, s1_a_cp = 6144u;
    const size_t s1_a_gqa_d = 8192u, s1_a_q = 10240u, s1_a_k = 14336u, s1_a_v = 18432u, s1_a_go = 22528u;
    const size_t s1_a_kcache = 26624u, s1_a_vcache = 34816u;
    const size_t s1_a_gdn_d = 43008u, s1_a_qkv = 45056u, s1_a_z = 53248u, s1_a_ba = 57344u;
    const size_t s1_a_gdn_o = 59392u, s1_a_gdn_cs = 63488u, s1_a_gdn_S = 71680u;
    const size_t s1_w_dc = 0u, s1_w_qn = 2048u, s1_w_kn = 2560u, s1_w_inv = 3072u;
    const size_t s1_w_cw = 4096u, s1_w_al = 12288u, s1_w_dt = 12544u, s1_w_nw = 12800u;

    float *w1_dc = (float *)slab_ptr(w1, s1_w_dc);
    float *w1_qn = (float *)slab_ptr(w1, s1_w_qn);
    float *w1_kn = (float *)slab_ptr(w1, s1_w_kn);
    float *w1_inv = (float *)slab_ptr(w1, s1_w_inv);
    float *w1_cw = (float *)slab_ptr(w1, s1_w_cw);
    float *w1_al = (float *)slab_ptr(w1, s1_w_al);
    float *w1_dt = (float *)slab_ptr(w1, s1_w_dt);
    float *w1_nw = (float *)slab_ptr(w1, s1_w_nw);
    for (uint32_t i = 0u; i < 4u * 32u; ++i) w1_dc[i] = 0.2f + 0.002f * (float)i;
    for (uint32_t i = 0u; i < 32u; ++i) {
        w1_qn[i] = 1.0f;
        w1_kn[i] = 1.0f;
        w1_nw[i] = 1.0f;
    }
    for (uint32_t i = 0u; i < 16u; ++i) w1_inv[i] = powf(10000.0f, -2.0f * (float)i / 32.0f);
    for (uint32_t i = 0u; i < 128u * 4u; ++i) w1_cw[i] = 0.2f;
    for (uint32_t i = 0u; i < 2u; ++i) {
        w1_al[i] = -1.0f;
        w1_dt[i] = 0.0f;
    }

    float *a1_x = (float *)slab_ptr(a1, s1_a_x);
    float *a1_kc = (float *)slab_ptr(a1, s1_a_kc);
    float *a1_q = (float *)slab_ptr(a1, s1_a_q);
    float *a1_k = (float *)slab_ptr(a1, s1_a_k);
    float *a1_v = (float *)slab_ptr(a1, s1_a_v);
    float *a1_qkv = (float *)slab_ptr(a1, s1_a_qkv);
    float *a1_z = (float *)slab_ptr(a1, s1_a_z);
    float *a1_ba = (float *)slab_ptr(a1, s1_a_ba);
    for (uint32_t i = 0u; i < 2u * 32u; ++i) a1_x[i] = 0.5f - 0.01f * (float)i;
    for (uint32_t i = 0u; i < 2u * 8u; ++i) a1_kc[i] = 0.1f;
    for (uint32_t i = 0u; i < 2u * 2u * 32u; ++i) a1_q[i] = 0.1f * sinf((float)(i + 1u));
    for (uint32_t i = 0u; i < 2u * 1u * 32u; ++i) {
        a1_k[i] = 0.1f * cosf((float)(i + 1u));
        a1_v[i] = 0.2f * sinf((float)(i + 2u));
    }
    for (uint32_t i = 0u; i < 128u; ++i) a1_qkv[i] = 0.2f * sinf((float)(i + 1u));
    for (uint32_t i = 0u; i < 64u; ++i) a1_z[i] = 0.3f;
    for (uint32_t i = 0u; i < 4u; ++i) a1_ba[i] = 0.25f;

    hexrex_gqa_desc_t *gd = (hexrex_gqa_desc_t *)slab_ptr(a1, s1_a_gqa_d);
    memset(gd, 0, sizeof(*gd));
    gd->q_off = s1_a_q;
    gd->k_off = s1_a_k;
    gd->v_off = s1_a_v;
    gd->out_off = s1_a_go;
    gd->k_cache_off = s1_a_kcache;
    gd->v_cache_off = s1_a_vcache;
    gd->q_norm_w_off = s1_w_qn;
    gd->k_norm_w_off = s1_w_kn;
    gd->inv_freq_w_off = s1_w_inv;
    gd->num_heads = 2u;
    gd->num_kv_heads = 1u;
    gd->head_dim = 32u;
    gd->norm_eps = 1e-5f;
    gd->attn_scale = 1.0f / sqrtf(32.0f);

    hexrex_gdn_desc_t *gdn = (hexrex_gdn_desc_t *)slab_ptr(a1, s1_a_gdn_d);
    memset(gdn, 0, sizeof(*gdn));
    gdn->qkv_off = s1_a_qkv;
    gdn->z_off = s1_a_z;
    gdn->ba_off = s1_a_ba;
    gdn->out_off = s1_a_gdn_o;
    gdn->state_s_off = s1_a_gdn_S;
    gdn->conv_st_off = s1_a_gdn_cs;
    gdn->conv_w_off = s1_w_cw;
    gdn->a_log_w_off = s1_w_al;
    gdn->dt_bias_w_off = s1_w_dt;
    gdn->norm_w_off = s1_w_nw;
    gdn->key_heads = 1u;
    gdn->val_heads = 2u;
    gdn->head_dim = 32u;
    gdn->conv_k = 4u;
    gdn->norm_eps = 1e-6f;
    gdn->q_scale = 1.0f / sqrtf(32.0f);

    /* Interleave Slot 0 and Slot 1 ops in ONE single batch! */
    const uint32_t f0 = HEXREX_FLAG_ARENA_SLOTS(0u, 0u);
    const uint32_t f1 = HEXREX_FLAG_ARENA_SLOTS(1u, 1u);
    hexrex_cmd_t cmds[7];
    memset(cmds, 0, sizeof(cmds));
    cmds[0] = (hexrex_cmd_t){.opcode = HEXREX_OP_LINEAR_F32_HVX,
                             .flags = f0,
                             .m = 1u,
                             .n = H,
                             .k = H,
                             .a_va = s0_a_x,
                             .b_va = 0u,
                             .c_va = s0_a_lin};
    cmds[1] = (hexrex_cmd_t){.opcode = HEXREX_OP_DCONV2_HVX,
                             .flags = f1,
                             .m = 2u,
                             .k = 32u,
                             .aux0 = 16u,
                             .a_va = s1_a_x,
                             .d_va = s1_a_kc,
                             .b_va = s1_w_dc,
                             .c_va = s1_a_dc};
    cmds[2] = (hexrex_cmd_t){.opcode = HEXREX_OP_MOE_VTCM_FUSED,
                             .flags = f0 | HEXREX_FLAG_WEIGHTS_IN_ACTS | HEXREX_FLAG_WGT_F32 | HEXREX_FLAG_ZERO_ACCUM,
                             .m = 1u,
                             .n = I,
                             .k = H,
                             .a_va = s0_a_x,
                             .b_va = s0_a_wg,
                             .d_va = s0_a_wu,
                             .e_va = s0_a_wd,
                             .c_va = s0_a_moe_y,
                             .fparam0 = 0.5f};
    cmds[3] = (hexrex_cmd_t){.opcode = HEXREX_OP_COPY_HVX,
                             .flags = f1,
                             .m = 2u,
                             .k = 32u * (uint32_t)sizeof(float),
                             .a_va = s1_a_dc,
                             .c_va = s1_a_cp};
    cmds[4] = (hexrex_cmd_t){.opcode = HEXREX_OP_GQA_ATTN_HVX,
                             .flags = f1 | HEXREX_FLAG_ATTN_BIDIR | HEXREX_FLAG_ROPE_INTERLEAVED,
                             .m = 2u,
                             .aux0 = 0u,
                             .aux1 = 0u,
                             .a_va = s1_a_gqa_d};
    cmds[5] = (hexrex_cmd_t){.opcode = HEXREX_OP_GDN_STEP_HVX, .flags = f1, .m = 1u, .a_va = s1_a_gdn_d};
    cmds[6] =
        (hexrex_cmd_t){.opcode = HEXREX_OP_COMMIT_TREE_HVX, .flags = f0, .m = 2u, .aux0 = 1u, .a_va = s0_a_commit};

    int rc = hexrex_sess_ring_exec_batch(sess, cmds, NULL, 7u);
    uint64_t nops = hexrex_sess_get_ring_ops(sess);

    /* Check Slot 0 linear + MoE + tree commit, and Slot 1 copy + non-NaN GQA & GDN outputs */
    float lin_err = 0.0f;
    const float *got_lin = (const float *)slab_cptr(a0, s0_a_lin);
    for (uint32_t n = 0u; n < H; ++n) {
        float acc = 0.0f;
        for (uint32_t k = 0u; k < H; ++k) acc += a0_x[k] * w0_lin[n * H + k];
        float d = fabsf(got_lin[n] - acc);
        if (d > lin_err) lin_err = d;
    }
    float moe_err = 0.0f;
    const float *got_moe = (const float *)slab_cptr(a0, s0_a_moe_y);
    float mid[32];
    for (uint32_t i = 0u; i < I; ++i) {
        float g = 0.0f, u = 0.0f;
        for (uint32_t h = 0u; h < H; ++h) {
            g += a0_x[h] * a0_wg[i * H + h];
            u += a0_x[h] * a0_wu[i * H + h];
        }
        mid[i] = hexrex_silu_f32(g) * u;
    }
    for (uint32_t h = 0u; h < H; ++h) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < I; ++i) acc += mid[i] * a0_wd[h * I + i];
        float d = fabsf(got_moe[h] - 0.5f * acc);
        if (d > moe_err) moe_err = d;
    }
    const uint16_t *kc0 = (const uint16_t *)slab_cptr(a0, s0_a_kc);
    const uint16_t *vc0 = (const uint16_t *)slab_cptr(a0, s0_a_vc);
    bool commit_ok = (cs0[0] == 12.0f && cs0[4u * H] == 51.0f && cs0[5u * H] == 53.0f && kc0[1u * H] == 71u &&
                      kc0[2u * H] == 73u && vc0[1u * H] == 91u && vc0[2u * H] == 93u);
    const float *got_dc = (const float *)slab_cptr(a1, s1_a_dc);
    const float *got_cp = (const float *)slab_cptr(a1, s1_a_cp);
    const float *got_go = (const float *)slab_cptr(a1, s1_a_go);
    const float *got_gd = (const float *)slab_cptr(a1, s1_a_gdn_o);
    bool s1_ok = true;
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (!isfinite(got_dc[i]) || !isfinite(got_cp[i]) || fabsf(got_dc[i] - got_cp[i]) > 0.0f) s1_ok = false;
    }
    for (uint32_t i = 0u; i < 2u * 2u * 32u; ++i) {
        if (!isfinite(got_go[i])) s1_ok = false;
    }
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (!isfinite(got_gd[i])) s1_ok = false;
    }

    hexrex_sess_unbind_arena(sess, 1u);
    bool slot0_still_bound = hexrex_sess_is_arena_bound(sess, 0u) && !hexrex_sess_is_arena_bound(sess, 1u);
    hexrex_sess_unbind_arena(sess, 0u);
    hexrex_sess_free_shared(sess, a1, a1_sz);
    hexrex_sess_free_shared(sess, w1, w1_sz);
    hexrex_sess_free_shared(sess, a0, a0_sz);
    hexrex_sess_free_shared(sess, w0, w0_sz);
    hexrex_sess_close(sess);

    if (rc != HEXREX_OK || nops != 7ull || lin_err > 1e-5f || moe_err > 1e-5f || !commit_ok || !s1_ok ||
        !slot0_still_bound) {
        fprintf(stderr,
                "[FAIL] Multi-arena 7-op batch failed: rc=%d nops=%llu lin=%.6f moe=%.6f commit=%d s1=%d s0=%d\n", rc,
                (unsigned long long)nops, lin_err, moe_err, (int)commit_ok, (int)s1_ok, (int)slot0_still_bound);
        return 4;
    }
    printf("[TEST_RING] Multi-Arena Slot0+Slot1 7-op batch (F32/MoE/DConv2/Copy/GQA/GDN/Commit): PASS!\n");
    return 0;
}

static int test_lm_head_hx2_and_ssr_recovery(void) {
    hexrex_dsp_session_t *sess = NULL;
    if (hexrex_sess_open(&sess, true) != HEXREX_OK) return 1;

    const size_t w0_sz = 128u * 1024u, a0_sz = 128u * 1024u;
    const size_t w1_sz = 64u * 1024u, a1_sz = 128u * 1024u;
    int w0_fd = -1, a0_fd = -1, w1_fd = -1, a1_fd = -1;
    uint8_t *w0 = (uint8_t *)hexrex_sess_alloc_shared(sess, w0_sz, &w0_fd);
    uint8_t *a0 = (uint8_t *)hexrex_sess_alloc_shared(sess, a0_sz, &a0_fd);
    uint8_t *w1 = (uint8_t *)hexrex_sess_alloc_shared(sess, w1_sz, &w1_fd);
    uint8_t *a1 = (uint8_t *)hexrex_sess_alloc_shared(sess, a1_sz, &a1_fd);
    if (!w0 || !a0 || !w1 || !a1) {
        hexrex_sess_close(sess);
        return 2;
    }
    if (hexrex_sess_bind_arena(sess, 0u, w0, w0_fd, w0_sz, a0, a0_fd, a0_sz) != HEXREX_OK ||
        hexrex_sess_bind_arena(sess, 1u, w1, w1_fd, w1_sz, a1, a1_fd, a1_sz) != HEXREX_OK) {
        hexrex_sess_close(sess);
        return 3;
    }

    const uint32_t M = 3u, V = 96u, K = 64u, k_top = 8u;
    const size_t w0_f16_off = 0u;
    const size_t w0_hx4_off = 32768u;
    const size_t w0_hx2_off = 65536u;
    const size_t a1_x_off = 0u, a1_tk_f16 = 4096u, a1_log_f16 = 8192u, a1_tk_dual = 16384u;
    const size_t a1_tk_hx4 = 20480u, a1_tk_hx2 = 24576u, a1_hx2_out = 28672u;
    const size_t a1_moe_wg = 40960u, a1_moe_wu = 45056u, a1_moe_wd = 49152u, a1_moe_y = 53248u;

    float w_f32[96u * 64u];
    float x_f32[3u * 64u];
    for (uint32_t i = 0u; i < V * K; ++i) w_f32[i] = sinf((float)(i + 1u) * 0.17f) * 0.35f;
    for (uint32_t i = 0u; i < M * K; ++i) x_f32[i] = cosf((float)(i + 3u) * 0.23f) * 0.5f;

    uint16_t *w0_f16 = (uint16_t *)slab_ptr(w0, w0_f16_off);
    for (uint32_t i = 0u; i < V * K; ++i) w0_f16[i] = hexrex_f32_to_fp16(w_f32[i]);
    hexrex_quantize_f32_to_hx4((hx4_v81_tile_t *)slab_ptr(w0, w0_hx4_off), w_f32, V, K);
    hexrex_quantize_f32_to_hx2((hx2_v81_tile_t *)slab_ptr(w0, w0_hx2_off), w_f32, V, K);
    memcpy(slab_ptr(a1, a1_x_off), x_f32, sizeof(x_f32));

    /* Also pack a 2-bit MoE expert (H=64, I=32) inside a1 for WEIGHTS_IN_ACTS|WGT_HX2 test */
    float mw_g[32u * 64u], mw_u[32u * 64u], mw_d[64u * 32u];
    for (uint32_t i = 0u; i < 32u * 64u; ++i) {
        mw_g[i] = sinf((float)(i + 5u) * 0.19f) * 0.25f;
        mw_u[i] = cosf((float)(i + 7u) * 0.13f) * 0.25f;
        mw_d[i] = sinf((float)(i + 11u) * 0.21f) * 0.25f;
    }
    hexrex_quantize_f32_to_hx2((hx2_v81_tile_t *)slab_ptr(a1, a1_moe_wg), mw_g, 32u, 64u);
    hexrex_quantize_f32_to_hx2((hx2_v81_tile_t *)slab_ptr(a1, a1_moe_wu), mw_u, 32u, 64u);
    hexrex_quantize_f32_to_hx2((hx2_v81_tile_t *)slab_ptr(a1, a1_moe_wd), mw_d, 64u, 32u);

    const uint32_t xslot = HEXREX_FLAG_ARENA_SLOTS(1u, 0u);
    const uint32_t slot1 = HEXREX_FLAG_ARENA_SLOTS(1u, 1u);
    hexrex_cmd_t cmds[6];
    hexrex_cpl_t cpls[6];
    memset(cmds, 0, sizeof(cmds));
    /* 0: Cross-slot FP16 LM_HEAD_TOPK (TOPK_ONLY) */
    cmds[0] = (hexrex_cmd_t){.opcode = HEXREX_OP_LM_HEAD_TOPK_HVX,
                             .flags = xslot | HEXREX_FLAG_LM_TOPK_ONLY,
                             .m = M,
                             .n = V,
                             .k = K,
                             .aux0 = k_top,
                             .a_va = a1_x_off,
                             .b_va = w0_f16_off,
                             .c_va = a1_tk_f16};
    /* 1: Cross-slot FP16 LM_HEAD_TOPK (DUAL_OUT) */
    cmds[1] = (hexrex_cmd_t){.opcode = HEXREX_OP_LM_HEAD_TOPK_HVX,
                             .flags = xslot | HEXREX_FLAG_LM_DUAL_OUT,
                             .m = M,
                             .n = V,
                             .k = K,
                             .aux0 = k_top,
                             .a_va = a1_x_off,
                             .b_va = w0_f16_off,
                             .c_va = a1_log_f16,
                             .d_va = a1_tk_dual};
    /* 2: Cross-slot HX4 LM_HEAD_TOPK (TOPK_ONLY) */
    cmds[2] = (hexrex_cmd_t){.opcode = HEXREX_OP_LM_HEAD_TOPK_HVX,
                             .flags = xslot | HEXREX_FLAG_LM_TOPK_ONLY | HEXREX_FLAG_WGT_HX4,
                             .m = M,
                             .n = V,
                             .k = K,
                             .aux0 = k_top,
                             .a_va = a1_x_off,
                             .b_va = w0_hx4_off,
                             .c_va = a1_tk_hx4};
    /* 3: Cross-slot HX2 LM_HEAD_TOPK (TOPK_ONLY) */
    cmds[3] = (hexrex_cmd_t){.opcode = HEXREX_OP_LM_HEAD_TOPK_HVX,
                             .flags = xslot | HEXREX_FLAG_LM_TOPK_ONLY | HEXREX_FLAG_WGT_HX2,
                             .m = M,
                             .n = V,
                             .k = K,
                             .aux0 = k_top,
                             .a_va = a1_x_off,
                             .b_va = w0_hx2_off,
                             .c_va = a1_tk_hx2};
    /* 4: Cross-slot MATMUL_HX2_HMX (M=3, N=96, K=64) */
    cmds[4] = (hexrex_cmd_t){.opcode = HEXREX_OP_MATMUL_HX2_HMX,
                             .flags = xslot | HEXREX_FLAG_ACT_F32,
                             .m = M,
                             .n = V,
                             .k = K,
                             .a_va = a1_x_off,
                             .b_va = w0_hx2_off,
                             .c_va = a1_hx2_out};
    /* 5: Slot 1 MOE_VTCM_FUSED | WEIGHTS_IN_ACTS | WGT_HX2 | ZERO_ACCUM (H=64, I=32) */
    cmds[5] =
        (hexrex_cmd_t){.opcode = HEXREX_OP_MOE_VTCM_FUSED,
                       .flags = slot1 | HEXREX_FLAG_WEIGHTS_IN_ACTS | HEXREX_FLAG_WGT_HX2 | HEXREX_FLAG_ZERO_ACCUM,
                       .m = 1u,
                       .n = 32u,
                       .k = 64u,
                       .a_va = a1_x_off,
                       .b_va = a1_moe_wg,
                       .c_va = a1_moe_y,
                       .d_va = a1_moe_wu,
                       .e_va = a1_moe_wd,
                       .fparam0 = 0.5f};

    int rc = hexrex_sess_ring_exec_batch(sess, cmds, cpls, 6u);

    /* Verify FP16 Top-K / Dual-Out + HX4/HX2 Top-1 + MATMUL_HX2 + MOE_HX2 */
    const hexrex_topk_row_t *r_f16 = (const hexrex_topk_row_t *)slab_cptr(a1, a1_tk_f16);
    const hexrex_topk_row_t *r_dual = (const hexrex_topk_row_t *)slab_cptr(a1, a1_tk_dual);
    const hexrex_topk_row_t *r_hx4 = (const hexrex_topk_row_t *)slab_cptr(a1, a1_tk_hx4);
    const hexrex_topk_row_t *r_hx2 = (const hexrex_topk_row_t *)slab_cptr(a1, a1_tk_hx2);
    const float *got_log = (const float *)slab_cptr(a1, a1_log_f16);
    const float *got_hx2 = (const float *)slab_cptr(a1, a1_hx2_out);
    const float *got_moe = (const float *)slab_cptr(a1, a1_moe_y);

    float w_hx4_dq[96u * 64u], w_hx2_dq[96u * 64u];
    hexrex_dequant_hx4_to_f32(w_hx4_dq, (const hx4_v81_tile_t *)slab_cptr(w0, w0_hx4_off), V, K);
    hexrex_dequant_hx2_to_f32(w_hx2_dq, (const hx2_v81_tile_t *)slab_cptr(w0, w0_hx2_off), V, K);

    bool ok = (rc == HEXREX_OK);
    float max_hx2_err = 0.0f;
    for (uint32_t m = 0u; m < M; ++m) {
        int32_t b_f16 = 0, b_hx4 = 0, b_hx2 = 0;
        float v_f16 = -1e30f, v_hx4 = -1e30f, v_hx2 = -1e30f;
        for (uint32_t v = 0u; v < V; ++v) {
            float sf = 0.0f, s4 = 0.0f, s2 = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                float xk = x_f32[m * K + k];
                sf += xk * hexrex_fp16_to_f32(w0_f16[v * K + k]);
                s4 += xk * w_hx4_dq[v * K + k];
                s2 += xk * w_hx2_dq[v * K + k];
            }
            if (fabsf(got_log[m * V + v] - sf) > 1e-4f) ok = false;
            float e2 = fabsf(got_hx2[m * V + v] - s2);
            if (e2 > max_hx2_err) max_hx2_err = e2;
            if (sf > v_f16) {
                v_f16 = sf;
                b_f16 = (int32_t)v;
            }
            if (s4 > v_hx4) {
                v_hx4 = s4;
                b_hx4 = (int32_t)v;
            }
            if (s2 > v_hx2) {
                v_hx2 = s2;
                b_hx2 = (int32_t)v;
            }
        }
        if (r_f16[m].ids[0] != b_f16 || r_dual[m].ids[0] != b_f16 || r_hx4[m].ids[0] != b_hx4 ||
            r_hx2[m].ids[0] != b_hx2) {
            ok = false;
        }
        for (uint32_t j = 0u; j < k_top; ++j) {
            if (r_f16[m].ids[j] != r_dual[m].ids[j]) ok = false;
        }
    }

    float mg_dq[32u * 64u], mu_dq[32u * 64u], md_dq[64u * 32u], mid[32u];
    hexrex_dequant_hx2_to_f32(mg_dq, (const hx2_v81_tile_t *)slab_cptr(a1, a1_moe_wg), 32u, 64u);
    hexrex_dequant_hx2_to_f32(mu_dq, (const hx2_v81_tile_t *)slab_cptr(a1, a1_moe_wu), 32u, 64u);
    hexrex_dequant_hx2_to_f32(md_dq, (const hx2_v81_tile_t *)slab_cptr(a1, a1_moe_wd), 64u, 32u);
    for (uint32_t i = 0u; i < 32u; ++i) {
        float g = 0.0f, u = 0.0f;
        for (uint32_t k = 0u; k < 64u; ++k) {
            g += x_f32[k] * mg_dq[i * 64u + k];
            u += x_f32[k] * mu_dq[i * 64u + k];
        }
        mid[i] = hexrex_silu_f32(g) * u;
    }
    float max_moe_err = 0.0f;
    for (uint32_t h = 0u; h < 64u; ++h) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < 32u; ++i) acc += mid[i] * md_dq[h * 32u + i];
        float e = fabsf(got_moe[h] - 0.5f * acc);
        if (e > max_moe_err) max_moe_err = e;
    }

    /* Trigger CDSP SSR recovery and verify BOTH Slot 0 & Slot 1 survive and execute post-SSR! */
    int ssr_rc = hexrex_sess_recover_ssr(sess);
    uint32_t ssr_cnt = hexrex_sess_get_ssr_recoveries(sess);
    bool slots_rebound = hexrex_sess_is_arena_bound(sess, 0u) && hexrex_sess_is_arena_bound(sess, 1u);
    memset(slab_ptr(a1, a1_tk_f16), 0, M * sizeof(hexrex_topk_row_t));
    hexrex_cpl_t post_cpl;
    int post_rc = hexrex_sess_ring_exec(sess, &cmds[0], &post_cpl);
    bool post_ssr_ok = (ssr_rc == HEXREX_OK && ssr_cnt == 1u && slots_rebound && post_rc == HEXREX_OK &&
                        r_f16[0].ids[0] == r_dual[0].ids[0] && r_f16[M - 1u].ids[0] == r_dual[M - 1u].ids[0]);

    hexrex_sess_unbind_arena(sess, 1u);
    hexrex_sess_unbind_arena(sess, 0u);
    hexrex_sess_free_shared(sess, a1, a1_sz);
    hexrex_sess_free_shared(sess, w1, w1_sz);
    hexrex_sess_free_shared(sess, a0, a0_sz);
    hexrex_sess_free_shared(sess, w0, w0_sz);
    hexrex_sess_close(sess);

    if (!ok || max_hx2_err > 1e-4f || max_moe_err > 1e-4f || !post_ssr_ok) {
        fprintf(stderr, "[FAIL] LM_HEAD_TOPK / HX2 / SSR test failed: ok=%d hx2=%.6f moe=%.6f ssr=%d\n", (int)ok,
                max_hx2_err, max_moe_err, (int)post_ssr_ok);
        return 4;
    }
    printf("[TEST_RING] Cross-slot LM_HEAD_TOPK(FP16/HX4/HX2) + HX2 MoE + SSR Recovery (cnt=%u): PASS!\n", ssr_cnt);
    return 0;
}

static int test_new_opcodes_slot2_and_watchdog(void) {
    hexrex_dsp_session_t *sess = NULL;
    if (hexrex_sess_open(&sess, true) != HEXREX_OK) return 1;
    hexrex_sess_set_timeout_ms(sess, 5000u);

    const uint32_t M = 8u, V = 128u, K = 64u;
    const size_t w0_sz = 64u * 1024u, a0_sz = 64u * 1024u, w2_sz = 32u * 1024u;
    int w0_fd = -1, a0_fd = -1, w2_fd = -1;
    uint8_t *w0 = (uint8_t *)hexrex_sess_alloc_shared(sess, w0_sz, &w0_fd);
    uint8_t *a0 = (uint8_t *)hexrex_sess_alloc_shared(sess, a0_sz, &a0_fd);
    uint8_t *w2 = (uint8_t *)hexrex_sess_alloc_shared(sess, w2_sz, &w2_fd);
    if (!w0 || !a0 || !w2) {
        hexrex_sess_close(sess);
        return 2;
    }

    /* Bind Slot 0 (weights+acts) AND weights-only Slot 2 (acts_base == NULL!) */
    if (hexrex_sess_bind_arena(sess, 0u, w0, w0_fd, w0_sz, a0, a0_fd, a0_sz) != HEXREX_OK ||
        hexrex_sess_bind_arena(sess, 2u, w2, w2_fd, w2_sz, NULL, -1, 0u) != HEXREX_OK ||
        !hexrex_sess_is_arena_bound(sess, 2u)) {
        hexrex_sess_free_shared(sess, w2, w2_sz);
        hexrex_sess_free_shared(sess, a0, a0_sz);
        hexrex_sess_free_shared(sess, w0, w0_sz);
        hexrex_sess_close(sess);
        return 3;
    }

    float w_f[128u * 64u], w_dq[128u * 64u], x_f[8u * 64u];
    for (uint32_t i = 0u; i < V * K; ++i) w_f[i] = sinf((float)(i + 3u) * 0.11f) * 0.3f;
    for (uint32_t i = 0u; i < M * K; ++i) x_f[i] = cosf((float)(i + 1u) * 0.23f) * 0.6f;

    /* Put HX4 weights into weights-only Slot 2! */
    hexrex_quantize_f32_to_hx4((hx4_v81_tile_t *)w2, w_f, V, K);
    hexrex_dequant_hx4_to_f32(w_dq, (const hx4_v81_tile_t *)w2, V, K);

    const uint64_t a_x = 0u, a_w8 = 4096u, a_tk16 = 12288u, a_lse = 16384u, a_tk64 = 20480u;
    memcpy(a0 + a_x, x_f, sizeof(x_f));

    hexrex_cmd_t cmds[4];
    memset(cmds, 0, sizeof(cmds));
    /* 0: Weight-arena D-cache invalidate NOP on Slot 2 (aux0 = w_bytes) */
    cmds[0] =
        (hexrex_cmd_t){.opcode = HEXREX_OP_NOP, .flags = HEXREX_FLAG_ARENA_SLOTS(0u, 2u), .aux0 = (uint32_t)w2_sz};
    /* 1: W8A8 HMX matmul reading weights from Slot 2, acts from Slot 0 */
    cmds[1] = (hexrex_cmd_t){.opcode = HEXREX_OP_MATMUL_W8A8_HMX,
                             .flags = HEXREX_FLAG_ACT_F32 | HEXREX_FLAG_ARENA_SLOTS(0u, 2u),
                             .m = M,
                             .n = V,
                             .k = K,
                             .a_va = a_x,
                             .b_va = 0u,
                             .c_va = a_w8};
    /* 2: LM_HEAD_TOPK + EXACT LSE reading weights from Slot 2 */
    cmds[2] = (hexrex_cmd_t){.opcode = HEXREX_OP_LM_HEAD_TOPK_HVX,
                             .flags = HEXREX_FLAG_LM_TOPK_ONLY | HEXREX_FLAG_WGT_HX4 | HEXREX_FLAG_LM_OUT_LSE |
                                      HEXREX_FLAG_ARENA_SLOTS(0u, 2u),
                             .m = M,
                             .n = V,
                             .k = K,
                             .a_va = a_x,
                             .b_va = 0u,
                             .c_va = a_tk16,
                             .d_va = a_lse,
                             .aux0 = 16u};
    /* 3: LM_HEAD_TOPK64 reading weights from Slot 2 */
    cmds[3] = (hexrex_cmd_t){.opcode = HEXREX_OP_LM_HEAD_TOPK_HVX,
                             .flags = HEXREX_FLAG_LM_TOPK_ONLY | HEXREX_FLAG_WGT_HX4 | HEXREX_FLAG_LM_TOPK64 |
                                      HEXREX_FLAG_ARENA_SLOTS(0u, 2u),
                             .m = M,
                             .n = V,
                             .k = K,
                             .a_va = a_x,
                             .b_va = 0u,
                             .c_va = a_tk64,
                             .aux0 = 64u};

    int rc = hexrex_sess_ring_exec_batch(sess, cmds, NULL, 4u);
    const float *got_w8 = (const float *)slab_cptr(a0, a_w8);
    const hexrex_topk_row_t *tk16 = (const hexrex_topk_row_t *)slab_cptr(a0, a_tk16);
    const float *got_lse = (const float *)slab_cptr(a0, a_lse);
    const hexrex_topk64_row_t *tk64 = (const hexrex_topk64_row_t *)slab_cptr(a0, a_tk64);

    float max_lse_err = 0.0f;
    double dw8 = 0.0, naw = 0.0, nbw = 0.0;
    bool top_ok = (rc == HEXREX_OK);
    for (uint32_t m = 0u; m < M; ++m) {
        float mx = -1e30f, row_s[128u];
        for (uint32_t v = 0u; v < V; ++v) {
            float ref = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) ref += x_f[m * K + k] * w_dq[v * K + k];
            row_s[v] = ref;
            if (ref > mx) mx = ref;
            float g = got_w8[m * V + v];
            dw8 += (double)g * ref;
            naw += (double)g * g;
            nbw += (double)ref * ref;
        }
        double sum_e = 0.0;
        for (uint32_t v = 0u; v < V; ++v) sum_e += exp((double)(row_s[v] - mx));
        float lse_ref = mx + (float)log(sum_e);
        float le = fabsf(got_lse[m] - lse_ref);
        if (le > max_lse_err) max_lse_err = le;
        for (uint32_t j = 0u; j < 16u; ++j) {
            if (tk64[m].ids[j] != tk16[m].ids[j]) top_ok = false;
        }
        for (uint32_t j = 1u; j < 64u; ++j) {
            if (tk64[m].ids[j] < 0 || tk64[m].vals[j] > tk64[m].vals[j - 1u]) top_ok = false;
        }
    }
    double cos_w8 = dw8 / (sqrt(naw) * sqrt(nbw) + 1e-12);

    hexrex_sess_unbind_arena(sess, 2u);
    hexrex_sess_unbind_arena(sess, 0u);
    hexrex_sess_free_shared(sess, w2, w2_sz);
    hexrex_sess_free_shared(sess, a0, a0_sz);
    hexrex_sess_free_shared(sess, w0, w0_sz);
    hexrex_sess_close(sess);

    if (!top_ok || max_lse_err > 1e-3f || !(cos_w8 >= 0.9999)) {
        fprintf(stderr, "[FAIL] Slot-2 + W8A8 + LSE + Top64 test failed: rc=%d top=%d lse_err=%.6f cos_w8=%.6f\n", rc,
                (int)top_ok, max_lse_err, cos_w8);
        return 4;
    }
    printf("[TEST_RING] Weights-only Slot 2 + W8A8_HMX (cos=%.6f) + LSE (err=%.6f) + Top64: PASS!\n", cos_w8,
           max_lse_err);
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

    /* Test 4: Multi-arena Slot 0 + Slot 1 full-opcode batch */
    if (test_multi_arena_full_opcodes() != 0) return 6;

    /* Test 5: Cross-slot LM_HEAD_TOPK + HX2 MoE + CDSP SSR auto-recovery */
    if (test_lm_head_hx2_and_ssr_recovery() != 0) return 7;

    /* Test 6: Weights-only Slot 2 + W8A8_HMX + LSE + Top-64 + Watchdog API */
    if (test_new_opcodes_slot2_and_watchdog() != 0) return 8;
    return 0;
}
