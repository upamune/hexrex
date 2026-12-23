/*
 * hexrex_probe.c — Phase 0 Fold8 Ultra NPU Hardware Probe & Minimal MatMul Loop
 *
 * Verifies on-device (or host loopback):
 *   1. Unrooted CDSP Unsigned PD open via libcdsprpc.so
 *   2. VTCM 8 MiB acquisition, HMX lock, Turbo+ power vote
 *   3. Minimal FP16 HMX 32x128 x 128x64 matmul numerical parity vs FP32 reference
 *   4. Custom HX4_V81 4-bit matmul (M=32 HMX & M=1 HVX) numerical parity
 *   5. Sustained thermal soak loop (reports throughput, peak RSS, SoC temp)
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "../include/hexrex_types.h"
#include "../include/hexrex_fastrpc.h"

static uint32_t g_rng = 0xCAFEBABEu;
static float frand(float s) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (((float)(int32_t)(g_rng >> 16) - 32768.0f) / 32768.0f) * s;
}

static void quantize_hx4_host(hx4_v81_tile_t *out, const float *w_nk, uint32_t N, uint32_t K) {
    const uint32_t n_ntiles = N >> 5, n_ktiles = K >> 5;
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
                uint16_t sc16 = hexrex_f32_to_fp16(amax > 1e-12f ? amax / 7.0f : 0.0f);
                t->scales[n] = sc16;
                float sc = hexrex_fp16_to_f32(sc16);
                float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                for (uint32_t kp = 0; kp < 16u; ++kp) {
                    int q0 = (int)lrintf(row[2u * kp + 0u] * inv) + 8;
                    int q1 = (int)lrintf(row[2u * kp + 1u] * inv) + 8;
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

int main(int argc, char **argv) {
    bool force_cpu = false;
    bool require_dsp = false;
    int soak_iters = 5;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--cpu") == 0)
            force_cpu = true;
        else if (strcmp(argv[i], "--require-dsp") == 0)
            require_dsp = true;
        else if (strcmp(argv[i], "--soak") == 0 && i + 1 < argc)
            soak_iters = atoi(argv[++i]);
    }

    printf("=============================================================\n");
    printf("HEXREX Phase 0 Hardware Probe (Galaxy Z Fold8 Ultra / v81)\n");
    printf("=============================================================\n");

    hexrex_dsp_session_t *sess = NULL;
    int rc = hexrex_sess_open(&sess, force_cpu);
    if (rc != HEXREX_OK) {
        fprintf(stderr, "[FAIL] hexrex_sess_open failed: %d\n", rc);
        return 1;
    }

    hexrex_hw_info_t hw;
    hexrex_sess_query_hw(sess, &hw);
    printf("[HW]  DSP Arch:      0x%02x (%s)\n", hw.dsp_arch,
           hw.dsp_arch == 0x81 ? "Hexagon v81 CDSP" : "Host Loopback");
    printf("[HW]  Max Threads:   %u (HVX units: %u)\n", hw.max_hw_threads, hw.hvx_units);
    printf("[HW]  VTCM Total:    %.2f MiB (Acquired: %.2f MiB)\n", hw.vtcm_total_bytes / 1048576.0,
           hw.vtcm_avail_bytes / 1048576.0);
    printf("[HW]  HMX Active:    %s (mode=%u) | Unsigned PD: %s | Turbo Vote: %s\n", hw.hmx_available ? "YES" : "NO",
           hw.hmx_available, hw.unsigned_pd ? "YES" : "NO", hw.turbo_voted ? "YES" : "NO");
    printf("[SYS] Initial Temp:  %.1f C\n", hexrex_get_soc_temp_c());

    if (require_dsp && hw.dsp_arch != 0x81u) {
        fprintf(stderr,
                "[FAIL] --require-dsp set, but CDSP 0x81 was not opened (got 0x%02x). Refusing Host Loopback.\n",
                hw.dsp_arch);
        hexrex_sess_close(sess);
        return 2;
    }

    /* Test 1: FP16 HMX MatMul [32 x 256] x [256 x 128] */
    const uint32_t M = 32, K = 256, N = 128;
    uint16_t *A = (uint16_t *)calloc((size_t)M * K, sizeof(uint16_t));
    uint16_t *B = (uint16_t *)calloc((size_t)K * N, sizeof(uint16_t));
    uint16_t *C = (uint16_t *)calloc((size_t)M * N, sizeof(uint16_t));
    for (uint32_t i = 0; i < M * K; ++i) A[i] = hexrex_f32_to_fp16(frand(1.0f));
    for (uint32_t i = 0; i < K * N; ++i) B[i] = hexrex_f32_to_fp16(frand(0.5f));

    uint64_t pcyc = 0;
    double t0 = hexrex_now_sec();
    rc = hexrex_sess_probe_hmx_fp16(sess, A, B, M, N, K, C, &pcyc);
    double dt_ms = (hexrex_now_sec() - t0) * 1e3;

    double dot = 0, na = 0, nb = 0, max_err = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                ref += hexrex_fp16_to_f32(A[m * K + k]) * hexrex_fp16_to_f32(B[k * N + n]);
            }
            float got = hexrex_fp16_to_f32(C[m * N + n]);
            double e = fabs((double)got - ref);
            if (e > max_err) max_err = e;
            dot += (double)got * ref;
            na += (double)got * got;
            nb += (double)ref * ref;
        }
    }
    double cos_fp16 = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    printf("[PROBE FP16] 32x256x128: rc=%d time=%.3f ms pcycles=%llu cos=%.6f max_err=%.5f\n", rc, dt_ms,
           (unsigned long long)pcyc, cos_fp16, max_err);

    /* Test 2: Custom HX4_V81 4-bit MatMul [32 x 256] x [128 x 256]^T + soak */
    float *Wf = (float *)calloc((size_t)N * K, sizeof(float));
    hx4_v81_tile_t *Whx4 = (hx4_v81_tile_t *)calloc((size_t)(N >> 5) * (K >> 5), sizeof(hx4_v81_tile_t));
    float *Chx4 = (float *)calloc((size_t)M * N, sizeof(float));
    for (uint32_t i = 0; i < N * K; ++i) Wf[i] = frand(0.5f);
    quantize_hx4_host(Whx4, Wf, N, K);

    double best_ms = 1e9, sum_ms = 0.0;
    for (int it = 0; it < soak_iters; ++it) {
        double s0 = hexrex_now_sec();
        rc = hexrex_sess_probe_hx4_matmul(sess, A, Whx4, M, N, K, Chx4, &pcyc);
        double ms = (hexrex_now_sec() - s0) * 1e3;
        if (ms < best_ms) best_ms = ms;
        sum_ms += ms;
    }

    dot = na = nb = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < K; ++k) ref += hexrex_fp16_to_f32(A[m * K + k]) * Wf[n * K + k];
            float got = Chx4[m * N + n];
            dot += (double)got * ref;
            na += (double)got * got;
            nb += (double)ref * ref;
        }
    }
    double cos_hx4 = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    double gflops = (2.0 * M * N * K) / ((sum_ms / soak_iters) * 1e6);
    printf("[PROBE HX4]  32x256x128 (%d iters): rc=%d avg=%.3f ms best=%.3f ms (%.2f GFLOP/s) cos_vs_fp32=%.6f\n",
           soak_iters, rc, sum_ms / soak_iters, best_ms, gflops, cos_hx4);
    printf("[MEM] Peak RSS (VmHWM): %.2f MiB | Final Temp: %.1f C\n", hexrex_get_peak_rss_bytes() / 1048576.0,
           hexrex_get_soc_temp_c());

    free(A);
    free(B);
    free(C);
    free(Wf);
    free(Whx4);
    free(Chx4);
    hexrex_sess_close(sess);
    return (rc == HEXREX_OK && cos_fp16 > 0.9999 && cos_hx4 > 0.99) ? 0 : 1;
}
