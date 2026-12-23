/*
 * hexrex_dsp_pool.h — Persistent QuRT Multi-HVX-128B Worker Pool for Hexagon v81
 *
 * Unlocks Hexagon v81's 6 HVX-128B vector units & 12 hardware threads:
 *   - Spawns up to 5 persistent QuRT worker threads (caller + 5 workers = 6 HVX units)
 *   - Uses counting QuRT semaphores (go_sem[w] + done_sem): ZERO lost wakeups,
 *     ZERO barrel-SMT pipeline theft when idle!
 *   - Locks qurt_hvx_lock(QURT_HVX_MODE_128B) ONCE per batch/ring session via
 *     acquire_hvx/release_hvx (zero per-op kernel trap overhead, 100% clean release).
 *   - Gracefully adapts to however many HVX contexts QuRT grants (e.g. 4 on v79, 6 on v81).
 */
#ifndef HEXREX_DSP_POOL_H
#define HEXREX_DSP_POOL_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

#if defined(__hexagon__)
#include "qurt.h"
#include "qurt_hvx.h"
#include "qurt_sem.h"
#include "qurt_thread.h"

#define HEXREX_DSP_MAX_WORKERS  5u
#define HEXREX_DSP_WORKER_STACK 16384u

typedef void (*hexrex_dsp_task_fn)(uint32_t start, uint32_t end, void *arg);

enum { DSP_POOL_CMD_WORK = 1u, DSP_POOL_CMD_LOCK_HVX = 2u, DSP_POOL_CMD_UNLOCK_HVX = 3u, DSP_POOL_CMD_SHUTDOWN = 4u };

struct hexrex_dsp_pool;

typedef struct {
    struct hexrex_dsp_pool *pool;
    uint32_t wid;
} hexrex_dsp_worker_arg_t;

typedef struct hexrex_dsp_pool {
    qurt_thread_t tids[HEXREX_DSP_MAX_WORKERS];
    void *stacks[HEXREX_DSP_MAX_WORKERS];
    qurt_sem_t go_sem[HEXREX_DSP_MAX_WORKERS];
    qurt_sem_t done_sem;

    uint32_t num_workers;
    uint32_t active_workers;
    uint8_t hvx_locked[HEXREX_DSP_MAX_WORKERS];

    /* Per-dispatch task descriptor (published before qurt_sem_up) */
    uint32_t cmd;
    hexrex_dsp_task_fn fn;
    void *arg;
    uint32_t slice_start[HEXREX_DSP_MAX_WORKERS];
    uint32_t slice_end[HEXREX_DSP_MAX_WORKERS];

    _Atomic uint32_t remaining;
    uint32_t worker_ids[HEXREX_DSP_MAX_WORKERS];
    hexrex_dsp_worker_arg_t wargs[HEXREX_DSP_MAX_WORKERS];
} hexrex_dsp_pool_t;

static void hexrex_dsp_worker_entry(void *varg) {
    hexrex_dsp_worker_arg_t *wa = (hexrex_dsp_worker_arg_t *)varg;
    hexrex_dsp_pool_t *p = wa->pool;
    const uint32_t wid = wa->wid;
    int has_hvx = 0;

    for (;;) {
        qurt_sem_down(&p->go_sem[wid]);
        uint32_t cmd = p->cmd;
        if (cmd == DSP_POOL_CMD_SHUTDOWN) {
            if (has_hvx) {
                qurt_hvx_unlock();
                has_hvx = 0;
                p->hvx_locked[wid] = 0u;
            }
            break;
        } else if (cmd == DSP_POOL_CMD_LOCK_HVX) {
            if (!has_hvx) {
                if (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK) {
                    has_hvx = 1;
                    p->hvx_locked[wid] = 1u;
                } else {
                    p->hvx_locked[wid] = 0u;
                }
            }
        } else if (cmd == DSP_POOL_CMD_UNLOCK_HVX) {
            if (has_hvx) {
                qurt_hvx_unlock();
                has_hvx = 0;
                p->hvx_locked[wid] = 0u;
            }
        } else if (cmd == DSP_POOL_CMD_WORK) {
            uint32_t s = p->slice_start[wid];
            uint32_t e = p->slice_end[wid];
            if (e > s && p->fn) {
                p->fn(s, e, p->arg);
            }
        }

        if (atomic_fetch_sub_explicit(&p->remaining, 1u, memory_order_acq_rel) == 1u) {
            qurt_sem_up(&p->done_sem);
        }
    }
}

static inline int hexrex_dsp_pool_init(hexrex_dsp_pool_t *p, uint32_t max_workers) {
    if (!p) return -1;
    memset(p, 0, sizeof(*p));
    if (max_workers > HEXREX_DSP_MAX_WORKERS) max_workers = HEXREX_DSP_MAX_WORKERS;

    qurt_sysenv_max_hthreads_t mhwt;
    mhwt.max_hthreads = 0;
    qurt_sysenv_get_max_hw_threads(&mhwt);
    uint32_t hw_cap = (mhwt.max_hthreads > 2u) ? (uint32_t)(mhwt.max_hthreads - 2u) : 0u;
    if (max_workers > hw_cap) max_workers = hw_cap;

    qurt_sem_init_val(&p->done_sem, 0);
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 10) prio = 100;

    uint32_t created = 0u;
    for (uint32_t w = 0u; w < max_workers; ++w) {
        void *stk = memalign(128, HEXREX_DSP_WORKER_STACK);
        if (!stk) break;
        qurt_sem_init_val(&p->go_sem[w], 0);
        p->stacks[w] = stk;
        p->wargs[w].pool = p;
        p->wargs[w].wid = w;

        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, stk);
        qurt_thread_attr_set_stack_size(&attr, HEXREX_DSP_WORKER_STACK);
        qurt_thread_attr_set_priority(&attr, (unsigned short)prio);
        char name[16] = "hx_hvx_0";
        name[7] = (char)('0' + w);
        qurt_thread_attr_set_name(&attr, name);

        if (qurt_thread_create(&p->tids[w], &attr, hexrex_dsp_worker_entry, &p->wargs[w]) != QURT_EOK) {
            qurt_sem_destroy(&p->go_sem[w]);
            free(stk);
            p->stacks[w] = NULL;
            break;
        }
        created++;
    }
    p->num_workers = created;
    return 0;
}

static inline uint32_t hexrex_dsp_pool_acquire_hvx(hexrex_dsp_pool_t *p) {
    if (!p || p->num_workers == 0u) return 0u;
    p->cmd = DSP_POOL_CMD_LOCK_HVX;
    atomic_store_explicit(&p->remaining, p->num_workers, memory_order_release);
    for (uint32_t w = 0u; w < p->num_workers; ++w) {
        qurt_sem_up(&p->go_sem[w]);
    }
    qurt_sem_down(&p->done_sem);

    uint32_t act = 0u;
    for (uint32_t w = 0u; w < p->num_workers; ++w) {
        if (p->hvx_locked[w]) {
            p->worker_ids[act++] = w;
        }
    }
    p->active_workers = act;
    return act;
}

static inline void hexrex_dsp_pool_release_hvx(hexrex_dsp_pool_t *p) {
    if (!p || p->num_workers == 0u) return;
    p->cmd = DSP_POOL_CMD_UNLOCK_HVX;
    atomic_store_explicit(&p->remaining, p->num_workers, memory_order_release);
    for (uint32_t w = 0u; w < p->num_workers; ++w) {
        qurt_sem_up(&p->go_sem[w]);
    }
    qurt_sem_down(&p->done_sem);
    p->active_workers = 0u;
}

static inline void hexrex_dsp_pool_parallel_for(hexrex_dsp_pool_t *p, uint32_t total, uint32_t min_per_thread,
                                                hexrex_dsp_task_fn fn, void *arg) {
    if (!fn || total == 0u) return;
    if (min_per_thread == 0u) min_per_thread = 1u;
    if (!p || p->active_workers == 0u || total < min_per_thread * 2u) {
        fn(0u, total, arg);
        return;
    }

    uint32_t max_t = 1u + p->active_workers;
    uint32_t want_t = total / min_per_thread;
    if (want_t < 1u) want_t = 1u;
    uint32_t n_threads = (want_t < max_t) ? want_t : max_t;
    if (n_threads <= 1u) {
        fn(0u, total, arg);
        return;
    }

    const uint32_t n_dispatch = n_threads - 1u;
    const uint32_t base_chunk = total / n_threads;
    const uint32_t rem = total % n_threads;

    /* Slice 0 runs on the caller thread itself */
    uint32_t cur = base_chunk + (0u < rem ? 1u : 0u);
    const uint32_t main_end = cur;

    p->cmd = DSP_POOL_CMD_WORK;
    p->fn = fn;
    p->arg = arg;
    for (uint32_t i = 0u; i < n_dispatch; ++i) {
        uint32_t wid = p->worker_ids[i];
        uint32_t len = base_chunk + ((i + 1u) < rem ? 1u : 0u);
        p->slice_start[wid] = cur;
        p->slice_end[wid] = cur + len;
        cur += len;
    }

    atomic_store_explicit(&p->remaining, n_dispatch, memory_order_release);
    for (uint32_t i = 0u; i < n_dispatch; ++i) {
        qurt_sem_up(&p->go_sem[p->worker_ids[i]]);
    }

    fn(0u, main_end, arg);
    qurt_sem_down(&p->done_sem);
}

static inline void hexrex_dsp_pool_destroy(hexrex_dsp_pool_t *p) {
    if (!p) return;
    if (p->num_workers > 0u) {
        p->cmd = DSP_POOL_CMD_SHUTDOWN;
        for (uint32_t w = 0u; w < p->num_workers; ++w) {
            qurt_sem_up(&p->go_sem[w]);
        }
        for (uint32_t w = 0u; w < p->num_workers; ++w) {
            int st = 0;
            (void)qurt_thread_join(p->tids[w], &st);
            qurt_sem_destroy(&p->go_sem[w]);
            free(p->stacks[w]);
            p->stacks[w] = NULL;
        }
    }
    qurt_sem_destroy(&p->done_sem);
    memset(p, 0, sizeof(*p));
}

#endif /* __hexagon__ */
#endif /* HEXREX_DSP_POOL_H */
