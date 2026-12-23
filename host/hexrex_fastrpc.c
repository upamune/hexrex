/*
 * hexrex_fastrpc.c — Bare-metal Host ARM64 <-> Hexagon v81 CDSP FastRPC
 * transport (zero QNN, zero root required on Samsung Galaxy Z Fold8 Ultra).
 *
 * Uses Qualcomm FastRPC Unsigned PD on Android CDSP with persistent lock-free
 * C11 SPSC ring execution (zero per-op FastRPC syscall overhead), and provides
 * an opcode-identical POSIX loopback worker for bit-accurate x86_64/ARM64 dev
 * and CI testing without physical hardware.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <pthread.h>
#include <dlfcn.h>

#include "../include/hexrex_types.h"
#include "../include/hexrex_dsp_abi.h"
#include "../include/hexrex_ring.h"
#include "../include/hexrex_fastrpc.h"

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
#include "remote.h"
#include "rpcmem.h"
#include "hexrex_dsp.h"
#endif

struct hexrex_dsp_session {
    bool use_cdsp;
    void *dl_cdsp;
    uint64_t remote_h;
    size_t dmabuf_allocated;
    hexrex_hw_info_t hw;

    /* Lock-free C11 SPSC ring shared memory (loopback or DMA-BUF) */
    hexrex_ring_shm_t *ring_shm;
    int ring_fd;
    pthread_t loopback_tid;
    bool loopback_running;
    uint32_t next_seq;

    /* Bound weights & activations arenas for zero-copy offset-addressed ring ops */
    _Atomic bool ring_bound;
    const uint8_t *weights_base;
    uint8_t *acts_base;
    int weights_fd;
    int acts_fd;
    uint64_t weights_bytes;
    uint64_t acts_bytes;
    pthread_t cdsp_ring_tid;
    bool cdsp_ring_running;
};

/* ============================================================================
 * Portable CPU bit-exact reference kernels (used by loopback & parity tests)
 * ============================================================================ */
static void cpu_matmul_fp16(const uint16_t *a, const uint16_t *b, uint16_t *c, uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                acc += hexrex_fp16_to_f32(a[(size_t)m * K + k]) * hexrex_fp16_to_f32(b[(size_t)k * N + n]);
            }
            c[(size_t)m * N + n] = hexrex_f32_to_fp16(acc);
        }
    }
}

static void cpu_matmul_hx4_generic(const void *a_ptr, bool act_f32, const hx4_v81_tile_t *w, float *c, uint32_t M,
                                   uint32_t N, uint32_t K) {
    const uint32_t n_ntiles = N >> 5;
    const uint32_t n_ktiles = K >> 5;
    for (uint32_t m = 0; m < M; ++m) {
        float *crow = c + (size_t)m * N;
        for (uint32_t nt = 0; nt < n_ntiles; ++nt) {
            float acc[32];
            memset(acc, 0, sizeof(acc));
            const hx4_v81_tile_t *trow = w + (size_t)nt * n_ktiles;
            for (uint32_t kt = 0; kt < n_ktiles; ++kt) {
                const hx4_v81_tile_t *t = &trow[kt];
                const uint32_t k0 = kt << 5;
                float a_k[32];
                if (act_f32) {
                    const float *arow = (const float *)a_ptr + (size_t)m * K + k0;
                    memcpy(a_k, arow, sizeof(a_k));
                } else {
                    const uint16_t *arow = (const uint16_t *)a_ptr + (size_t)m * K + k0;
                    for (uint32_t j = 0; j < 32u; ++j) a_k[j] = hexrex_fp16_to_f32(arow[j]);
                }
                for (uint32_t n = 0; n < 32u; ++n) {
                    float sc = hexrex_fp16_to_f32(t->scales[n]);
                    float sum = 0.0f;
                    for (uint32_t kp = 0; kp < 16u; ++kp) {
                        uint8_t byte = t->qs[kp * 32u + n];
                        float q0 = (float)((int)(byte & 0x0Fu) - 8);
                        float q1 = (float)((int)(byte >> 4) - 8);
                        sum += q0 * a_k[2u * kp + 0u] + q1 * a_k[2u * kp + 1u];
                    }
                    acc[n] += sum * sc;
                }
            }
            memcpy(crow + (nt << 5), acc, sizeof(acc));
        }
    }
}

static void cpu_rmsnorm_rows(float *out_all, const float *in_all, const float *w, uint32_t rows, uint32_t dim,
                             float eps, bool fuse_residual) {
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *in = in_all + (size_t)r * dim;
        float *out = out_all + (size_t)r * dim;
        double ss = 0.0;
        for (uint32_t d = 0u; d < dim; ++d) ss += (double)in[d] * (double)in[d];
        float inv = 1.0f / sqrtf((float)(ss / (double)dim) + eps);
        if (fuse_residual) {
            for (uint32_t d = 0u; d < dim; ++d) out[d] += in[d] * inv * w[d];
        } else {
            for (uint32_t d = 0u; d < dim; ++d) out[d] = in[d] * inv * w[d];
        }
    }
}

static void cpu_shortconv7_rows(float *y_all, const float *bcx_all, const float *w_tap, float *state_6xD, uint32_t rows,
                                uint32_t dim) {
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *B = bcx_all + (size_t)r * (3u * dim);
        const float *C = B + dim;
        const float *X = C + dim;
        float *y = y_all + (size_t)r * dim;
        for (uint32_t d = 0u; d < dim; ++d) {
            float bx = B[d] * X[d];
            float acc = state_6xD[0u * dim + d] * w_tap[0u * dim + d] + state_6xD[1u * dim + d] * w_tap[1u * dim + d] +
                        state_6xD[2u * dim + d] * w_tap[2u * dim + d] + state_6xD[3u * dim + d] * w_tap[3u * dim + d] +
                        state_6xD[4u * dim + d] * w_tap[4u * dim + d] + state_6xD[5u * dim + d] * w_tap[5u * dim + d] +
                        bx * w_tap[6u * dim + d];
            state_6xD[0u * dim + d] = state_6xD[1u * dim + d];
            state_6xD[1u * dim + d] = state_6xD[2u * dim + d];
            state_6xD[2u * dim + d] = state_6xD[3u * dim + d];
            state_6xD[3u * dim + d] = state_6xD[4u * dim + d];
            state_6xD[4u * dim + d] = state_6xD[5u * dim + d];
            state_6xD[5u * dim + d] = bx;
            y[d] = C[d] * acc;
        }
    }
}

static inline const void *resolve_ro_va(const uint8_t *base, uint64_t va) {
    return base ? (const void *)(base + va) : (const void *)(uintptr_t)va;
}

static inline void *resolve_rw_va(uint8_t *base, uint64_t va) {
    return base ? (void *)(base + va) : (void *)(uintptr_t)va;
}

static void *loopback_worker_fn(void *arg) {
    hexrex_dsp_session_t *sess = (hexrex_dsp_session_t *)arg;
    hexrex_ring_shm_t *shm = sess->ring_shm;
    atomic_store_explicit(&shm->dsp_ready, 1u, memory_order_release);

    while (atomic_load_explicit(&shm->shutdown, memory_order_acquire) == 0u) {
        hexrex_cmd_t cmd;
        if (!hexrex_ring_sq_pop(shm, &cmd)) {
            struct timespec ts = {0, 10000}; /* 10 us yield on host */
            nanosleep(&ts, NULL);
            continue;
        }
        if (cmd.opcode == HEXREX_OP_SHUTDOWN) break;

        /* When bound to arenas, VA fields are offsets; when unbound (Phase 0 probe), VA fields are raw pointers */
        const bool is_bound = atomic_load_explicit(&sess->ring_bound, memory_order_acquire);
        const uint8_t *w_base = is_bound ? sess->weights_base : NULL;
        uint8_t *a_base = is_bound ? sess->acts_base : NULL;

        hexrex_cpl_t cpl;
        memset(&cpl, 0, sizeof(cpl));
        cpl.seq = cmd.seq;
        double t0 = hexrex_now_sec();
        switch (cmd.opcode) {
        case HEXREX_OP_NOP:
            cpl.status = HEXREX_OK;
            break;
        case HEXREX_OP_MATMUL_FP16_HMX:
            cpu_matmul_fp16((const uint16_t *)resolve_ro_va(a_base, cmd.a_va),
                            (const uint16_t *)resolve_ro_va(w_base, cmd.b_va),
                            (uint16_t *)resolve_rw_va(a_base, cmd.c_va), cmd.m, cmd.n, cmd.k);
            cpl.status = HEXREX_OK;
            break;
        case HEXREX_OP_MATMUL_HX4_HMX:
        case HEXREX_OP_GEMV_HX4_HVX:
            cpu_matmul_hx4_generic(resolve_ro_va(a_base, cmd.a_va), (cmd.flags & HEXREX_FLAG_ACT_F32) != 0u,
                                   (const hx4_v81_tile_t *)resolve_ro_va(w_base, cmd.b_va),
                                   (float *)resolve_rw_va(a_base, cmd.c_va), cmd.m, cmd.n, cmd.k);
            cpl.status = HEXREX_OK;
            break;
        case HEXREX_OP_RMSNORM_HVX: {
            uint32_t rows = (cmd.m > 0u) ? cmd.m : 1u;
            cpu_rmsnorm_rows((float *)resolve_rw_va(a_base, cmd.c_va), (const float *)resolve_ro_va(a_base, cmd.a_va),
                             (const float *)resolve_ro_va(w_base, cmd.b_va), rows, cmd.k, cmd.fparam0,
                             (cmd.flags & HEXREX_FLAG_FUSE_RESIDUAL) != 0u);
            cpl.status = HEXREX_OK;
            break;
        }
        case HEXREX_OP_SHORTCONV7_HVX: {
            uint32_t rows = (cmd.m > 0u) ? cmd.m : 1u;
            cpu_shortconv7_rows(
                (float *)resolve_rw_va(a_base, cmd.c_va), (const float *)resolve_ro_va(a_base, cmd.a_va),
                (const float *)resolve_ro_va(w_base, cmd.b_va), (float *)resolve_rw_va(a_base, cmd.d_va), rows, cmd.k);
            cpl.status = HEXREX_OK;
            break;
        }
        case HEXREX_OP_SWIGLU_HVX: {
            uint32_t total = ((cmd.m > 0u) ? cmd.m : 1u) * cmd.k;
            const float *g = (const float *)resolve_ro_va(a_base, cmd.a_va);
            const float *u = (const float *)resolve_ro_va(a_base, cmd.b_va);
            float *out = (float *)resolve_rw_va(a_base, cmd.c_va);
            for (uint32_t i = 0u; i < total; ++i) {
                out[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
            }
            cpl.status = HEXREX_OK;
            break;
        }
        case HEXREX_OP_RESIDUAL_ADD_HVX: {
            uint32_t total = ((cmd.m > 0u) ? cmd.m : 1u) * cmd.k;
            const float *src = (const float *)resolve_ro_va(a_base, cmd.a_va);
            float *dst = (float *)resolve_rw_va(a_base, cmd.c_va);
            for (uint32_t i = 0u; i < total; ++i) dst[i] += src[i];
            cpl.status = HEXREX_OK;
            break;
        }
        case HEXREX_OP_LINEAR_F16_HVX: {
            const float *x = (const float *)resolve_ro_va(a_base, cmd.a_va);
            const uint16_t *w = (const uint16_t *)resolve_ro_va(w_base, cmd.b_va);
            float *y = (float *)resolve_rw_va(a_base, cmd.c_va);
            for (uint32_t m = 0u; m < cmd.m; ++m) {
                const float *xr = x + (size_t)m * cmd.k;
                float *yr = y + (size_t)m * cmd.n;
                for (uint32_t n = 0u; n < cmd.n; ++n) {
                    const uint16_t *wr = w + (size_t)n * cmd.k;
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < cmd.k; ++k) {
                        acc += xr[k] * hexrex_fp16_to_f32(wr[k]);
                    }
                    yr[n] = acc;
                }
            }
            cpl.status = HEXREX_OK;
            break;
        }
        default:
            cpl.status = HEXREX_ERR_UNSUPP;
            break;
        }
        double dt = hexrex_now_sec() - t0;
        cpl.pcycles = (uint64_t)(dt * 2.112e9);
        cpl.vtcm_used = HEXREX_VTCM_BYTES;
        while (!hexrex_ring_cq_push(shm, &cpl)) {
            if (atomic_load_explicit(&shm->shutdown, memory_order_acquire) != 0u) return NULL;
            struct timespec ts = {0, 10000};
            nanosleep(&ts, NULL);
        }
    }
    return NULL;
}

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
static void *cdsp_ring_host_thread(void *arg) {
    hexrex_dsp_session_t *s = (hexrex_dsp_session_t *)arg;
    (void)hexrex_dsp_run_ring_worker((remote_handle64)s->remote_h, s->ring_fd, (uint32_t)sizeof(hexrex_ring_shm_t),
                                     s->weights_fd, s->weights_bytes, s->acts_fd, s->acts_bytes);
    return NULL;
}
#endif

int hexrex_sess_open(hexrex_dsp_session_t **out_sess, bool force_cpu) {
    if (!out_sess) return HEXREX_ERR_INVALID;
    hexrex_dsp_session_t *s = (hexrex_dsp_session_t *)calloc(1, sizeof(*s));
    if (!s) return HEXREX_ERR_NOMEM;
    s->ring_fd = -1;
    s->weights_fd = -1;
    s->acts_fd = -1;

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (!force_cpu) {
        /* 1. Request Unsigned PD on CDSP (domain 3) BEFORE opening handle64!
         *    Works on unrooted Snapdragon 8 Elite / 8 Elite Gen 5 Samsung devices. */
        struct remote_rpc_control_unsigned_module data;
        data.domain = CDSP_DOMAIN_ID;
        data.enable = 1;
        int rc_ctrl = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&data, sizeof(data));
        if (rc_ctrl != 0) {
            fprintf(stderr, "[FASTRPC] Warning: remote_session_control(UNSIGNED_MODULE) rc=0x%x\n", rc_ctrl);
        }

        const char *uri = hexrex_dsp_URI "&_dom=cdsp";
        remote_handle64 h = 0;
        int rc = hexrex_dsp_open(uri, &h);
        if (rc == 0) {
            s->use_cdsp = true;
            s->remote_h = (uint64_t)h;
            uint32_t words[8] = {0};
            if (hexrex_dsp_query_hw(h, words, 8) == 0) {
                s->hw.dsp_arch = words[0];
                s->hw.max_hw_threads = words[1];
                s->hw.hvx_units = words[2];
                s->hw.vtcm_total_bytes = words[3];
                s->hw.vtcm_avail_bytes = words[4];
                s->hw.hmx_available = words[5];
                s->hw.unsigned_pd = words[6];
                s->hw.turbo_voted = words[7];
            }
            *out_sess = s;
            return HEXREX_OK;
        }
        fprintf(stderr, "[FASTRPC] CDSP open failed (rc=0x%x); falling back to host loopback.\n", rc);
    }
#else
    (void)force_cpu;
#endif

    /* Host POSIX loopback session using the exact same lock-free C11 SPSC ring */
    s->use_cdsp = false;
    s->hw.dsp_arch = 0x00u; /* Host CPU loopback */
    s->hw.max_hw_threads = 4u;
    s->hw.hvx_units = 0u;
    s->hw.vtcm_total_bytes = HEXREX_VTCM_BYTES;
    s->hw.vtcm_avail_bytes = HEXREX_VTCM_BYTES;
    s->hw.hmx_available = 0u;
    s->hw.unsigned_pd = 0u;
    s->hw.turbo_voted = 0u;

    if (posix_memalign((void **)&s->ring_shm, 128, sizeof(hexrex_ring_shm_t)) != 0) {
        free(s);
        return HEXREX_ERR_NOMEM;
    }
    hexrex_ring_init(s->ring_shm);
    if (pthread_create(&s->loopback_tid, NULL, loopback_worker_fn, s) == 0) {
        s->loopback_running = true;
        while (atomic_load_explicit(&s->ring_shm->dsp_ready, memory_order_acquire) == 0u) {}
    }

    *out_sess = s;
    return HEXREX_OK;
}

void hexrex_sess_unbind_ring(hexrex_dsp_session_t *sess) {
    if (!sess) return;
#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->cdsp_ring_running && sess->ring_shm) {
        atomic_store_explicit(&sess->ring_shm->shutdown, 1u, memory_order_release);
        hexrex_cmd_t stop_cmd;
        memset(&stop_cmd, 0, sizeof(stop_cmd));
        stop_cmd.opcode = HEXREX_OP_SHUTDOWN;
        (void)hexrex_ring_sq_push(sess->ring_shm, &stop_cmd);
        pthread_join(sess->cdsp_ring_tid, NULL);
        sess->cdsp_ring_running = false;
    }
    if (sess->use_cdsp && sess->ring_shm) {
        hexrex_sess_free_shared(sess, sess->ring_shm, sizeof(hexrex_ring_shm_t));
        sess->ring_shm = NULL;
        sess->ring_fd = -1;
    }
#endif
    atomic_store_explicit(&sess->ring_bound, false, memory_order_release);
    sess->weights_base = NULL;
    sess->acts_base = NULL;
    sess->weights_fd = -1;
    sess->acts_fd = -1;
    sess->weights_bytes = 0u;
    sess->acts_bytes = 0u;
}

int hexrex_sess_bind_ring(hexrex_dsp_session_t *sess, const void *weights_base, int weights_fd, uint64_t weights_bytes,
                          void *acts_base, int acts_fd, uint64_t acts_bytes) {
    if (!sess || !weights_base || !acts_base) return HEXREX_ERR_INVALID;
    hexrex_sess_unbind_ring(sess);

    sess->weights_base = (const uint8_t *)weights_base;
    sess->acts_base = (uint8_t *)acts_base;
    sess->weights_fd = weights_fd;
    sess->acts_fd = acts_fd;
    sess->weights_bytes = weights_bytes;
    sess->acts_bytes = acts_bytes;

#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        if (weights_fd < 0 || acts_fd < 0) return HEXREX_ERR_INVALID;
        sess->ring_shm = (hexrex_ring_shm_t *)hexrex_sess_alloc_shared(sess, sizeof(hexrex_ring_shm_t), &sess->ring_fd);
        if (!sess->ring_shm || sess->ring_fd < 0) return HEXREX_ERR_NOMEM;
        hexrex_ring_init(sess->ring_shm);
        if (pthread_create(&sess->cdsp_ring_tid, NULL, cdsp_ring_host_thread, sess) != 0) {
            hexrex_sess_free_shared(sess, sess->ring_shm, sizeof(hexrex_ring_shm_t));
            sess->ring_shm = NULL;
            sess->ring_fd = -1;
            return HEXREX_ERR_DSP_RPC;
        }
        sess->cdsp_ring_running = true;
        while (atomic_load_explicit(&sess->ring_shm->dsp_ready, memory_order_acquire) == 0u) {
            struct timespec ts = {0, 100000};
            nanosleep(&ts, NULL);
        }
        atomic_store_explicit(&sess->ring_bound, true, memory_order_release);
        return HEXREX_OK;
    }
#endif
    atomic_store_explicit(&sess->ring_bound, true, memory_order_release);
    return HEXREX_OK;
}

void hexrex_sess_close(hexrex_dsp_session_t *sess) {
    if (!sess) return;
    hexrex_sess_unbind_ring(sess);
    if (sess->loopback_running && sess->ring_shm) {
        atomic_store_explicit(&sess->ring_shm->shutdown, 1u, memory_order_release);
        hexrex_cmd_t stop_cmd;
        memset(&stop_cmd, 0, sizeof(stop_cmd));
        stop_cmd.opcode = HEXREX_OP_SHUTDOWN;
        (void)hexrex_ring_sq_push(sess->ring_shm, &stop_cmd);
        pthread_join(sess->loopback_tid, NULL);
        sess->loopback_running = false;
    }
    if (sess->ring_shm) {
        free(sess->ring_shm);
        sess->ring_shm = NULL;
    }
#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp && sess->remote_h) {
        hexrex_dsp_close((remote_handle64)sess->remote_h);
    }
#endif
    free(sess);
}

bool hexrex_sess_is_cdsp(const hexrex_dsp_session_t *sess) {
    return sess ? sess->use_cdsp : false;
}

bool hexrex_sess_is_ring_bound(const hexrex_dsp_session_t *sess) {
    return sess ? atomic_load_explicit(&sess->ring_bound, memory_order_acquire) : false;
}

uint64_t hexrex_sess_get_ring_ops(const hexrex_dsp_session_t *sess) {
    return sess ? (uint64_t)sess->next_seq : 0ull;
}

int hexrex_sess_query_hw(hexrex_dsp_session_t *sess, hexrex_hw_info_t *info) {
    if (!sess || !info) return HEXREX_ERR_INVALID;
    *info = sess->hw;
    return HEXREX_OK;
}

void *hexrex_sess_alloc_shared(hexrex_dsp_session_t *sess, size_t bytes, int *out_fd) {
    if (!sess || bytes == 0) return NULL;
    if (sess->dmabuf_allocated + bytes > HEXREX_DMABUF_CEILING) {
        fprintf(stderr, "[HEXREX] Refusing shared alloc of %zu B: exceeds Unsigned PD DMA-BUF ceiling (%.2f GiB)\n",
                bytes, (double)HEXREX_DMABUF_CEILING / (1024.0 * 1024.0 * 1024.0));
        return NULL;
    }
#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        void *p = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)bytes);
        if (!p) return NULL;
        if (out_fd) *out_fd = rpcmem_to_fd(p);
        sess->dmabuf_allocated += bytes;
        return p;
    }
#endif
    void *p = NULL;
    if (posix_memalign(&p, 4096, bytes) != 0) return NULL;
    memset(p, 0, bytes);
    if (out_fd) *out_fd = -1;
    sess->dmabuf_allocated += bytes;
    return p;
}

void hexrex_sess_free_shared(hexrex_dsp_session_t *sess, void *ptr, size_t bytes) {
    if (!sess || !ptr) return;
#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        rpcmem_free(ptr);
        if (sess->dmabuf_allocated >= bytes) sess->dmabuf_allocated -= bytes;
        return;
    }
#endif
    free(ptr);
    if (sess->dmabuf_allocated >= bytes) sess->dmabuf_allocated -= bytes;
}

int hexrex_sess_probe_hmx_fp16(hexrex_dsp_session_t *sess, const uint16_t *a_fp16, const uint16_t *b_fp16, uint32_t M,
                               uint32_t N, uint32_t K, uint16_t *c_fp16, uint64_t *out_pcycles) {
    if (!sess) return HEXREX_ERR_INVALID;
#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        uint64 cyc = 0;
        int rc = hexrex_dsp_probe_hmx_matmul_fp16((remote_handle64)sess->remote_h, a_fp16, (int)(M * K), b_fp16,
                                                  (int)(K * N), M, N, K, c_fp16, (int)(M * N), &cyc);
        if (out_pcycles) *out_pcycles = (uint64_t)cyc;
        return (rc == 0) ? HEXREX_OK : HEXREX_ERR_DSP_RPC;
    }
#endif
    hexrex_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode = HEXREX_OP_MATMUL_FP16_HMX;
    cmd.m = M;
    cmd.n = N;
    cmd.k = K;
    cmd.a_va = (uint64_t)(uintptr_t)a_fp16;
    cmd.b_va = (uint64_t)(uintptr_t)b_fp16;
    cmd.c_va = (uint64_t)(uintptr_t)c_fp16;
    hexrex_cpl_t cpl;
    memset(&cpl, 0, sizeof(cpl));
    int rc = hexrex_sess_ring_exec(sess, &cmd, &cpl);
    if (out_pcycles) *out_pcycles = cpl.pcycles;
    return rc;
}

int hexrex_sess_probe_hx4_matmul(hexrex_dsp_session_t *sess, const uint16_t *a_fp16, const hx4_v81_tile_t *w_hx4,
                                 uint32_t M, uint32_t N, uint32_t K, float *c_fp32, uint64_t *out_pcycles) {
    if (!sess) return HEXREX_ERR_INVALID;
#if defined(__ANDROID__) || defined(HEXREX_ENABLE_FASTRPC)
    if (sess->use_cdsp) {
        uint64 cyc = 0;
        const size_t w_bytes = (size_t)(N >> 5) * (size_t)(K >> 5) * sizeof(hx4_v81_tile_t);
        int rc = hexrex_dsp_probe_hx4_matmul((remote_handle64)sess->remote_h, a_fp16, (int)(M * K),
                                             (const uint8_t *)w_hx4, (int)w_bytes, M, N, K, c_fp32, (int)(M * N), &cyc);
        if (out_pcycles) *out_pcycles = (uint64_t)cyc;
        return (rc == 0) ? HEXREX_OK : HEXREX_ERR_DSP_RPC;
    }
#endif
    hexrex_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode = (M <= 2u) ? HEXREX_OP_GEMV_HX4_HVX : HEXREX_OP_MATMUL_HX4_HMX;
    cmd.m = M;
    cmd.n = N;
    cmd.k = K;
    cmd.a_va = (uint64_t)(uintptr_t)a_fp16;
    cmd.b_va = (uint64_t)(uintptr_t)w_hx4;
    cmd.c_va = (uint64_t)(uintptr_t)c_fp32;
    hexrex_cpl_t cpl;
    memset(&cpl, 0, sizeof(cpl));
    int rc = hexrex_sess_ring_exec(sess, &cmd, &cpl);
    if (out_pcycles) *out_pcycles = cpl.pcycles;
    return rc;
}

int hexrex_sess_ring_exec(hexrex_dsp_session_t *sess, const hexrex_cmd_t *cmd_in, hexrex_cpl_t *cpl_out) {
    if (!sess || !sess->ring_shm || !cmd_in || !cpl_out) return HEXREX_ERR_INVALID;
    hexrex_cmd_t cmd = *cmd_in;
    cmd.seq = ++sess->next_seq;
    while (!hexrex_ring_sq_push(sess->ring_shm, &cmd)) {}
    while (!hexrex_ring_cq_pop(sess->ring_shm, cpl_out)) {}
    return cpl_out->status;
}

int hexrex_sess_ring_exec_batch(hexrex_dsp_session_t *sess, const hexrex_cmd_t *cmds, hexrex_cpl_t *cpls,
                                uint32_t count) {
    if (!sess || !sess->ring_shm || !cmds || count == 0u) return HEXREX_ERR_INVALID;
    uint32_t sent = 0u, recvd = 0u;
    int first_err = HEXREX_OK;
    while (recvd < count) {
        while (sent < count && (sent - recvd) < (HEXREX_RING_CAPACITY - 2u)) {
            hexrex_cmd_t cmd = cmds[sent];
            cmd.seq = ++sess->next_seq;
            if (!hexrex_ring_sq_push(sess->ring_shm, &cmd)) break;
            sent++;
        }
        hexrex_cpl_t cpl;
        while (hexrex_ring_cq_pop(sess->ring_shm, &cpl)) {
            if (cpls && recvd < count) cpls[recvd] = cpl;
            if (cpl.status != HEXREX_OK && first_err == HEXREX_OK) first_err = cpl.status;
            recvd++;
        }
    }
    return first_err;
}

/* ============================================================================
 * Telemetry: Peak RSS (VmHWM), Current RSS (VmRSS), Thermal Zone, Monotonic Time
 * ============================================================================ */
static uint64_t read_proc_status_kb(const char *key) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    size_t klen = strlen(key);
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) == 0) {
            const char *p = line + klen;
            while (*p == ' ' || *p == '\t' || *p == ':') p++;
            kb = strtoull(p, NULL, 10);
            break;
        }
    }
    fclose(f);
    return kb * 1024ull;
}

uint64_t hexrex_get_peak_rss_bytes(void) {
    return read_proc_status_kb("VmHWM");
}
uint64_t hexrex_get_curr_rss_bytes(void) {
    return read_proc_status_kb("VmRSS");
}

double hexrex_get_soc_temp_c(void) {
    /* Scan Linux/Android thermal zones for highest SoC/NPU/CPU temperature */
    double max_c = -1.0;
    char path[128];
    for (int z = 0; z < 32; ++z) {
        snprintf(path, sizeof(path), "/sys/class/thermal/thermal_zone%d/temp", z);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        long val = 0;
        if (fscanf(f, "%ld", &val) == 1 && val > 1000 && val < 150000) {
            double c = (double)val / 1000.0;
            if (c > max_c) max_c = c;
        }
        fclose(f);
    }
    return max_c;
}

double hexrex_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
