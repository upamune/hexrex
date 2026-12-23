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

/* Allocate DMA-BUF shared memory (rpcmem_alloc on Android, posix_memalign on Linux).
 * Enforces strict Unsigned PD DMA-BUF ceiling (HEXREX_DMABUF_CEILING = 2.80 GiB). */
void *hexrex_sess_alloc_shared(hexrex_dsp_session_t *sess, size_t bytes, int *out_fd);
void hexrex_sess_free_shared(hexrex_dsp_session_t *sess, void *ptr, size_t bytes);

/* Phase 0 verification probes */
int hexrex_sess_probe_hmx_fp16(hexrex_dsp_session_t *sess, const uint16_t *a_fp16, const uint16_t *b_fp16, uint32_t M,
                               uint32_t N, uint32_t K, uint16_t *c_fp16, uint64_t *out_pcycles);

int hexrex_sess_probe_hx4_matmul(hexrex_dsp_session_t *sess, const uint16_t *a_fp16, const hx4_v81_tile_t *w_hx4,
                                 uint32_t M, uint32_t N, uint32_t K, float *c_fp32, uint64_t *out_pcycles);

/* Submit command via lock-free C11 SPSC ring buffer and await completion */
int hexrex_sess_ring_exec(hexrex_dsp_session_t *sess, const hexrex_cmd_t *cmd, hexrex_cpl_t *cpl);

/* Telemetry helpers (Linux / Android /proc/self/status + thermal zones) */
uint64_t hexrex_get_peak_rss_bytes(void);
uint64_t hexrex_get_curr_rss_bytes(void);
double hexrex_get_soc_temp_c(void);
double hexrex_now_sec(void);

#ifdef __cplusplus
}
#endif

#endif /* HEXREX_FASTRPC_H */
