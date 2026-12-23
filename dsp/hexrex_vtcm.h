/*
 * hexrex_vtcm.h — 8 MiB VTCM Arena & Lifecycle Helpers for Hexagon v81.
 */
#ifndef HEXREX_VTCM_H
#define HEXREX_VTCM_H

#include <stdint.h>
#include <stddef.h>
#include "../include/hexrex_types.h"
#include "../include/hexrex_dsp_abi.h"

typedef struct {
    uint8_t *base;
    uint32_t size;
    uint32_t ctx_handle;
    int acquired_via_hap;
} hexrex_vtcm_t;

static inline uint8_t *hexrex_vtcm_bias_ptr(const hexrex_vtcm_t *v) {
    return v->base + VTCM_OFF_BIAS;
}
static inline uint8_t *hexrex_vtcm_wgt_a(const hexrex_vtcm_t *v) {
    return v->base + VTCM_OFF_WGT_A;
}
static inline uint8_t *hexrex_vtcm_wgt_b(const hexrex_vtcm_t *v) {
    return v->base + VTCM_OFF_WGT_B;
}
static inline uint8_t *hexrex_vtcm_act_ptr(const hexrex_vtcm_t *v) {
    return v->base + VTCM_OFF_ACT;
}
static inline uint8_t *hexrex_vtcm_out_ptr(const hexrex_vtcm_t *v) {
    return v->base + VTCM_OFF_OUT;
}
static inline uint8_t *hexrex_vtcm_moe_ptr(const hexrex_vtcm_t *v) {
    return v->base + VTCM_OFF_MOE;
}
static inline uint8_t *hexrex_vtcm_state_ptr(const hexrex_vtcm_t *v) {
    return v->base + VTCM_OFF_STATE;
}

#endif /* HEXREX_VTCM_H */
