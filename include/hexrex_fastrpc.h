/*
 * hexrex_fastrpc.h — Host-side interface to Hexagon v81 CDSP via Qualcomm
 * FastRPC (Unsigned PD on unrooted Android Galaxy Z Fold8 Ultra, zero QNN).
 */
#ifndef HEXREX_FASTRPC_H
#define HEXREX_FASTRPC_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "hexrex_types.h"
#include "hexrex_dsp_abi.h"
#include "hexrex_ring.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hexrex_dsp_session hexrex_dsp_session_t;

/* Open Hexagon v81 CDSP Unsigned PD session (libcdsprpc.so on Android).
 * On x86_64 host (or when force_cpu=true), initializes a POSIX loopback session. */
int hexrex_sess_open(hexrex_dsp_session_t **out_sess, bool force_cpu);

/* Close session, stop persistent ring worker, release DMA-BUF / rpcmem mappings. */
void hexrex_sess_close(hexrex_dsp_session_t *sess);

/* Query Hexagon v81 hardware capabilities (or loopback host info). */
int hexrex_sess_query_hw(hexrex_dsp_session_t *sess, hexrex_hw_info_t *info);

/* Query whether session is bound to real Hexagon v81 CDSP (true) or host loopback (false). */
bool hexrex_sess_is_cdsp(const hexrex_dsp_session_t *sess);
bool hexrex_sess_has_ffn_w4a8(const hexrex_dsp_session_t *sess);
bool hexrex_sess_has_ffn_hx4(const hexrex_dsp_session_t *sess);

/* Query whether persistent SPSC ring arenas are currently bound on this session. */
bool hexrex_sess_is_ring_bound(const hexrex_dsp_session_t *sess);

/* Total number of commands submitted via the SPSC ring on this session (for telemetry/tests). */
uint64_t hexrex_sess_get_ring_ops(const hexrex_dsp_session_t *sess);

/* Allocate DMA-BUF shared memory (rpcmem_alloc2 on Android, posix_memalign on Linux).
 * Enforces strict Unsigned PD DMA-BUF ceiling (HEXREX_DMABUF_CEILING = 2.80 GiB). */
void *hexrex_sess_alloc_shared(hexrex_dsp_session_t *sess, size_t bytes, int *out_fd);
void *hexrex_sess_alloc_uncached(hexrex_dsp_session_t *sess, size_t bytes, int *out_fd);
void hexrex_sess_free_shared(hexrex_dsp_session_t *sess, void *ptr, size_t bytes);

/* Explicit non-coherent DMA-BUF CPU cache sync (DMA_BUF_IOCTL_SYNC on Android/Linux).
 * to_device=true flushes ARM64 CPU writes before DSP reads; to_device=false invalidates
 * ARM64 CPU cache before reading DSP outputs. No-op when fd < 0 or loopback mode. */
void hexrex_sess_sync_dmabuf(hexrex_dsp_session_t *sess, int fd, bool to_device);

/* Bind contiguous weights + activations arenas into slot (0..HEXREX_MAX_ARENAS-1) on the
 * persistent CDSP SPSC ring worker (uses fastrpc_mmap(FASTRPC_MAP_FD) on Android CDSP so
 * multiple models such as LFM3 target + DFlash2 drafter coexist with zero ring restart!).
 * Slot 0 is the default arena used by hexrex_sess_bind_ring(). */
int hexrex_sess_bind_arena(hexrex_dsp_session_t *sess, uint32_t slot, const void *weights_base, int weights_fd,
                           uint64_t weights_bytes, void *acts_base, int acts_fd, uint64_t acts_bytes);
void hexrex_sess_unbind_arena(hexrex_dsp_session_t *sess, uint32_t slot);
bool hexrex_sess_is_arena_bound(const hexrex_dsp_session_t *sess, uint32_t slot);

int hexrex_sess_bind_ring(hexrex_dsp_session_t *sess, const void *weights_base, int weights_fd, uint64_t weights_bytes,
                          void *acts_base, int acts_fd, uint64_t acts_bytes);
void hexrex_sess_unbind_ring(hexrex_dsp_session_t *sess);

/* Phase 0 verification probes */
int hexrex_sess_probe_hmx_fp16(hexrex_dsp_session_t *sess, const uint16_t *a_fp16, const uint16_t *b_fp16, uint32_t M,
                               uint32_t N, uint32_t K, uint16_t *c_fp16, uint64_t *out_pcycles);

int hexrex_sess_probe_hx4_matmul(hexrex_dsp_session_t *sess, const uint16_t *a_fp16, const hx4_v81_tile_t *w_hx4,
                                 uint32_t M, uint32_t N, uint32_t K, float *c_fp32, uint64_t *out_pcycles);

/* Submit single command or pipelined multi-op layer batch via lock-free C11 SPSC ring */
int hexrex_sess_ring_exec(hexrex_dsp_session_t *sess, const hexrex_cmd_t *cmd, hexrex_cpl_t *cpl);
int hexrex_sess_ring_exec_batch(hexrex_dsp_session_t *sess, const hexrex_cmd_t *cmds, hexrex_cpl_t *cpls,
                                uint32_t count);

/* Configure ring spin watchdog timeout in milliseconds (0 = default 15000 ms on CDSP). */
void hexrex_sess_set_timeout_ms(hexrex_dsp_session_t *sess, uint32_t timeout_ms);
uint32_t hexrex_sess_get_watchdog_timeouts(const hexrex_dsp_session_t *sess);

/* Recover from a CDSP Subsystem Restart (SSR, e.g. AEE_ECONNRESET / 0x8000040d):
 * reopens the Unsigned PD CDSP session, restarts the SPSC ring worker, and
 * re-maps/re-binds all previously bound arena slots without dropping model state. */
int hexrex_sess_recover_ssr(hexrex_dsp_session_t *sess);
uint32_t hexrex_sess_get_ssr_recoveries(const hexrex_dsp_session_t *sess);

/* Telemetry helpers (Linux / Android /proc/self/status + thermal zones) */
uint64_t hexrex_get_peak_rss_bytes(void);
uint64_t hexrex_get_curr_rss_bytes(void);
double hexrex_get_soc_temp_c(void);
double hexrex_now_sec(void);

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_FASTRPC_H */
