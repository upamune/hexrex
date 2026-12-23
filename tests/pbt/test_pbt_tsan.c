/*
 * test_pbt_tsan.c — ThreadSanitizer (-fsanitize=thread) Concurrency Stress & PBT Suite
 *
 * Tests:
 *   1. Spin-then-park worker pool (hexrex_parallel_for): rapid bursts + park/wake transitions
 *      (exposes Dekker lost-wakeup deadlocks & data races!)
 *   2. Lock-free C11 SPSC ring buffer: 200k ops + explicit UINT32_MAX wraparound stress!
 *   3. UFS Bounded-RAM LRU cache: 8 threads concurrently thrashing a 3-slot cache!
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdatomic.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#include <time.h>

#include "../../include/hexrex_hxr.h"
#include "../../include/hexrex_ring.h"
#include "../../include/hexrex_ufs.h"

/* ---- 1. Spin-then-park Pool Stress ---- */
typedef struct {
    uint32_t *arr;
    uint32_t salt;
} pool_job_t;

static void pool_fill_worker(uint32_t s, uint32_t e, void *arg) {
    const pool_job_t *j = (const pool_job_t *)arg;
    for (uint32_t i = s; i < e; ++i) {
        j->arr[i] = i ^ j->salt;
    }
}

static int test_pool_tsan(void) {
    hexrex_set_num_threads(4);
    uint32_t buf[512];
    const uint32_t sizes[] = {0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 33, 64, 255, 512};
    for (int iter = 0; iter < 400; ++iter) {
        uint32_t n = sizes[iter % (sizeof(sizes) / sizeof(sizes[0]))];
        memset(buf, 0xA5, sizeof(buf));
        pool_job_t job = {buf, (uint32_t)(iter * 2654435761u)};
        hexrex_parallel_for(n, pool_fill_worker, &job);
        for (uint32_t i = 0; i < n; ++i) {
            if (buf[i] != (i ^ job.salt)) {
                fprintf(stderr, "[TSAN-POOL FAIL] iter=%d n=%u i=%u got=%u exp=%u\n", iter, n, i, buf[i], i ^ job.salt);
                return 1;
            }
        }
        /* Periodically pause 300 us to force workers into pthread_cond_wait & race wakeups! */
        if ((iter % 17) == 0) {
            struct timespec ts = {0, 300000};
            nanosleep(&ts, NULL);
        }
    }
    printf("[TSAN-1] Spin-then-park pool (400 bursts + park/wake races): PASS\n");
    return 0;
}

/* ---- 2. SPSC Ring Buffer Wraparound Stress (starts near UINT32_MAX - 100!) ---- */
typedef struct {
    hexrex_ring_shm_t *shm;
    uint32_t count;
    int errors;
} ring_ctx_t;

static void *ring_consumer(void *arg) {
    ring_ctx_t *c = (ring_ctx_t *)arg;
    for (uint32_t i = 0; i < c->count; ++i) {
        hexrex_cmd_t cmd;
        while (!hexrex_ring_sq_pop(c->shm, &cmd)) {
            struct timespec ts = {0, 1000};
            nanosleep(&ts, NULL);
        }
        if (cmd.seq != i || cmd.a_va != (uint64_t)i * 1315423911ULL) {
            c->errors++;
        }
        hexrex_cpl_t cpl;
        memset(&cpl, 0, sizeof(cpl));
        cpl.seq = cmd.seq;
        cpl.checksum = cmd.seq ^ 0xDEADBEEFu;
        while (!hexrex_ring_cq_push(c->shm, &cpl)) {
            struct timespec ts = {0, 1000};
            nanosleep(&ts, NULL);
        }
    }
    return NULL;
}

static int test_ring_wraparound_tsan(void) {
    hexrex_ring_shm_t *shm = NULL;
    if (posix_memalign((void **)&shm, 128, sizeof(*shm)) != 0) return 1;
    hexrex_ring_init(shm);
    /* Start head/tail at 0xFFFFFFC0 so uint32 wraparound happens in the first 64 ops! */
    atomic_store(&shm->sq_head, 0xFFFFFFC0u);
    atomic_store(&shm->sq_tail, 0xFFFFFFC0u);
    atomic_store(&shm->cq_head, 0xFFFFFFC0u);
    atomic_store(&shm->cq_tail, 0xFFFFFFC0u);

    ring_ctx_t ctx = {shm, 20000u, 0};
    pthread_t th;
    pthread_create(&th, NULL, ring_consumer, &ctx);

    uint32_t sent = 0, recvd = 0;
    int p_err = 0;
    while (recvd < ctx.count) {
        if (sent < ctx.count) {
            hexrex_cmd_t cmd;
            memset(&cmd, 0, sizeof(cmd));
            cmd.seq = sent;
            cmd.a_va = (uint64_t)sent * 1315423911ULL;
            if (hexrex_ring_sq_push(shm, &cmd)) sent++;
        }
        hexrex_cpl_t cpl;
        if (hexrex_ring_cq_pop(shm, &cpl)) {
            if (cpl.seq != recvd || cpl.checksum != (recvd ^ 0xDEADBEEFu)) p_err++;
            recvd++;
        }
    }
    pthread_join(th, NULL);
    free(shm);
    if (ctx.errors || p_err) {
        fprintf(stderr, "[TSAN-RING FAIL] consumer_err=%d producer_err=%d\n", ctx.errors, p_err);
        return 1;
    }
    printf("[TSAN-2] SPSC ring 20k ops across UINT32_MAX wraparound: PASS\n");
    return 0;
}

/* ---- 3. UFS Bounded-RAM LRU Cache 8-Thread Thrash ---- */
typedef struct {
    hexrex_ufs_cache_t *cache;
    uint32_t tid;
    int errors;
} ufs_thr_t;

static void *ufs_thrash_worker(void *arg) {
    ufs_thr_t *u = (ufs_thr_t *)arg;
    uint8_t buf[4096];
    uint32_t rng = 0x12345678u ^ (u->tid * 0x9E3779B9u);
    for (int i = 0; i < 600; ++i) {
        rng = rng * 1664525u + 1013904223u;
        uint32_t exp = (rng >> 16) % 12u; /* 12 distinct experts competing for 3 slots! */
        int rc = hexrex_ufs_cache_read_copy(u->cache, 0u, exp, (uint64_t)exp * 4096u, buf);
        if (rc != HEXREX_OK) {
            u->errors++;
            continue;
        }
        /* Verify every byte matches exact deterministic pattern for expert `exp` */
        for (size_t b = 0; b < 4096u; b += 64u) {
            uint8_t want = (uint8_t)((exp * 37u + (b >> 6)) & 0xFFu);
            if (buf[b] != want) {
                u->errors++;
                break;
            }
        }
    }
    return NULL;
}

static int test_ufs_tsan(void) {
    char tmpl[] = "/tmp/hexrex_tsan_ufs_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) return 1;
    unlink(tmpl);

    uint8_t page[4096];
    for (uint32_t exp = 0; exp < 12u; ++exp) {
        for (size_t b = 0; b < 4096u; ++b) page[b] = (uint8_t)((exp * 37u + (b >> 6)) & 0xFFu);
        if (write(fd, page, sizeof(page)) != (ssize_t)sizeof(page)) {
            close(fd);
            return 1;
        }
    }

    hexrex_ufs_cache_t cache;
    if (hexrex_ufs_cache_init(&cache, fd, 4096u, 3u * 4096u, true) != HEXREX_OK) {
        close(fd);
        return 1;
    }

    pthread_t th[8];
    ufs_thr_t args[8];
    for (int t = 0; t < 8; ++t) {
        args[t].cache = &cache;
        args[t].tid = (uint32_t)t;
        args[t].errors = 0;
        pthread_create(&th[t], NULL, ufs_thrash_worker, &args[t]);
    }
    int tot_err = 0;
    for (int t = 0; t < 8; ++t) {
        pthread_join(th[t], NULL);
        tot_err += args[t].errors;
    }
    hexrex_ufs_cache_free(&cache);
    close(fd);
    if (tot_err) {
        fprintf(stderr, "[TSAN-UFS FAIL] tot_err=%d\n", tot_err);
        return 1;
    }
    printf("[TSAN-3] UFS LRU cache 8-thread 3-slot thrash (4,800 ops): PASS\n");
    return 0;
}

static int test_ring_session_tsan(void) {
    hexrex_dsp_session_t *sess = NULL;
    if (hexrex_sess_open(&sess, true) != HEXREX_OK) return 1;
    int w0_fd = -1, a0_fd = -1, w1_fd = -1, a1_fd = -1;
    void *w0_buf = hexrex_sess_alloc_shared(sess, 4096u, &w0_fd);
    void *a0_buf = hexrex_sess_alloc_shared(sess, 4096u, &a0_fd);
    void *w1_buf = hexrex_sess_alloc_shared(sess, 4096u, &w1_fd);
    void *a1_buf = hexrex_sess_alloc_shared(sess, 4096u, &a1_fd);
    if (!w0_buf || !a0_buf || !w1_buf || !a1_buf) {
        hexrex_sess_close(sess);
        return 1;
    }
    float *wf0 = (float *)w0_buf;
    float *af0 = (float *)a0_buf;
    float *wf1 = (float *)w1_buf;
    float *af1 = (float *)a1_buf;
    for (uint32_t i = 0; i < 64u; ++i) {
        wf0[i] = 1.0f;
        af0[i] = 0.5f + 0.01f * (float)i;
        wf1[i] = 0.8f;
        af1[i] = -0.25f + 0.02f * (float)i;
    }

    const uint32_t f0 = HEXREX_FLAG_ARENA_SLOTS(0u, 0u);
    const uint32_t f1 = HEXREX_FLAG_ARENA_SLOTS(1u, 1u);
    for (int round = 0; round < 8; ++round) {
        if (hexrex_sess_bind_arena(sess, 0u, w0_buf, w0_fd, 4096u, a0_buf, a0_fd, 4096u) != HEXREX_OK) return 1;
        if (hexrex_sess_bind_arena(sess, 1u, w1_buf, w1_fd, 4096u, a1_buf, a1_fd, 4096u) != HEXREX_OK) return 1;
        hexrex_cmd_t cmds[6];
        memset(cmds, 0, sizeof(cmds));
        cmds[0] = (hexrex_cmd_t){.opcode = HEXREX_OP_RMSNORM_HVX,
                                 .flags = f0 | HEXREX_FLAG_SKIP_CACHE_FLUSH,
                                 .m = 1u,
                                 .n = 64u,
                                 .k = 64u,
                                 .a_va = 0u,
                                 .b_va = 0u,
                                 .c_va = 512u,
                                 .fparam0 = 1e-5f};
        cmds[1] = (hexrex_cmd_t){.opcode = HEXREX_OP_RMSNORM_HVX,
                                 .flags = f1 | HEXREX_FLAG_SKIP_CACHE_FLUSH,
                                 .m = 1u,
                                 .n = 64u,
                                 .k = 64u,
                                 .a_va = 0u,
                                 .b_va = 0u,
                                 .c_va = 512u,
                                 .fparam0 = 1e-5f};
        cmds[2] = (hexrex_cmd_t){.opcode = HEXREX_OP_SWIGLU_HVX,
                                 .flags = f0 | HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH,
                                 .m = 1u,
                                 .n = 64u,
                                 .k = 64u,
                                 .a_va = 512u,
                                 .b_va = 512u,
                                 .c_va = 1024u};
        cmds[3] = (hexrex_cmd_t){.opcode = HEXREX_OP_COPY_HVX,
                                 .flags = f1 | HEXREX_FLAG_SKIP_CACHE_INVAL,
                                 .m = 1u,
                                 .k = 64u * (uint32_t)sizeof(float),
                                 .a_va = 512u,
                                 .c_va = 1024u};
        cmds[4] = (hexrex_cmd_t){.opcode = HEXREX_OP_RESIDUAL_ADD_HVX,
                                 .flags = f0 | HEXREX_FLAG_SKIP_CACHE_INVAL | HEXREX_FLAG_SKIP_CACHE_FLUSH,
                                 .m = 1u,
                                 .n = 64u,
                                 .k = 64u,
                                 .a_va = 1024u,
                                 .c_va = 0u};
        cmds[5] = (hexrex_cmd_t){.opcode = HEXREX_OP_NOP, .flags = f0 | HEXREX_FLAG_SKIP_CACHE_INVAL};
        if (hexrex_sess_ring_exec_batch(sess, cmds, NULL, 6u) != HEXREX_OK) return 1;
        hexrex_sess_unbind_arena(sess, 1u);
        hexrex_sess_unbind_arena(sess, 0u);
    }

    hexrex_sess_free_shared(sess, a1_buf, 4096u);
    hexrex_sess_free_shared(sess, w1_buf, 4096u);
    hexrex_sess_free_shared(sess, a0_buf, 4096u);
    hexrex_sess_free_shared(sess, w0_buf, 4096u);
    hexrex_sess_close(sess);
    printf("[TSAN-4] FastRPC Multi-Arena Slot0+Slot1 bind/interleaved-batch/unbind (8 rounds x 6 ops): PASS\n");
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_pool_tsan();
    rc |= test_ring_wraparound_tsan();
    rc |= test_ufs_tsan();
    rc |= test_ring_session_tsan();
    if (rc == 0) printf("ALL TSAN CONCURRENCY PBT TESTS PASSED!\n");
    return rc;
}
