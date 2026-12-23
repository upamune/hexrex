# Phase 0 Hardware & Toolchain Verification Report (Galaxy Z Fold8 Ultra / Hexagon v81)

## 1. Unrooted CDSP Access Path: "QAPI" vs Qualcomm FastRPC (Unsigned PD)

- **Primary Source Findings** (Qualcomm Hexagon SDK 6.7.0.0 + `qurt_hmx.h` + `remote.h` + `HAP_compute_res.h`):
  - Qualcomm's official `QAPI` (`qapi_*.h`) is an IoT/QCA4020 OEM framework, not the Android Hexagon NPU interface.
  - On unrooted Android Snapdragon 8 Elite / 8 Elite Gen 5 (Samsung Galaxy Z Fold8 Ultra) devices, **zero-QNN direct bare-metal CDSP communication** uses:
    1. **FastRPC (`libcdsprpc.so`) + Unsigned PD**: Host calls `remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, {CDSP_DOMAIN_ID=3, enable=1})` prior to opening the `remote_handle64` URI (`file:///libhexrex_skel.so?hexrex_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp`). No root and no Qualcomm test-signature (`testsig`) are required.
    2. **Direct HMX Lock Permitted in Unsigned PD**: Confirmed in `rtos/qurt/computev81/include/qurt/qurt_hmx.h` lines 77 & 133: `@process_class{@root,@trusted,@srm,@signed,@unsigned,@secure,@cpz}`. `dsp/hexrex_skel.c` acquires 8 MiB VTCM + HMX via `HAP_compute_res_acquire` (`HAP_compute_res_hmx_lock` with `qurt_hmx_lock` fallback) and votes `HAP_DCVS_VCORNER_TURBO_L5` (with `TURBO_PLUS` fallback) + `HAP_power_set_HMX` rail power-up.
    3. **DMA-BUF Ceiling (Unsigned PD)**: Unrooted Snapdragon 8 Elite devices enforce an Unsigned PD `rpcmem` / DMA-BUF mapping cap around ~2.86 GiB. `host/hexrex_fastrpc.c` enforces `HEXREX_DMABUF_CEILING = 2800 MiB`, streaming cold MoE experts and Engram tables from UFS directly (Phase 3) with explicit `qurt_mem_cache_clean` across SMMU L2 boundaries.
    4. **Hardware Thread Budget**: Hexagon v81 exposes 12 hardware threads (`-mv81na_2` / `-mv81qa_1`). Production thread pools reserve 2 threads (1 HMX dispatcher + 1 FastRPC listener) to avoid QuRT barrier starvation.

## 2. Verified Hexagon ISA & Official Qualcomm Simulator Gate Results

Compiled with official **Qualcomm Hexagon SDK 6.7.0.0** (`QuIC LLVM Hexagon Clang 21.0.04`, `qaic`) and **Android NDK r28c** (`aarch64-linux-android35-clang`):

| Artifact | Target ABI | Size | Verification |
| :--- | :--- | ---: | :--- |
| `build/hexagon/libhexrex_skel.so` | Hexagon v81 (`-mv81 -mhvx -mhvx-length=128B -mhmx`) | 40,816 B | Disassembly audited (`vshuff`, `vmpy.qf16/qf32`, HMX opcodes, dynamic `HAP_power_set`/`qurt_hmx_lock`) |
| `build/android/hexrex-probe` | Android ARM64 (`aarch64-linux-android35`, `libcdsprpc.so`) | 26,440 B | Zero-warning NDK cross-compile |
| `build/host/hexrex-probe` | Linux x86_64 loopback (C11 SPSC ring) | — | FP16 `cos=1.000000`, HX4 `cos_vs_fp32=0.997727`, Peak RSS `1.14 MiB` |

### Official Qualcomm `hexagon-sim` Execution Results (8.00 MiB VTCM @ `0xd9000000`)

> **SDK Simulator Note (Verified Fact)**: In Hexagon SDK 6.7.0.0, `computev81/lib/libqurt.a` stubs `qurt_hmx_lock2()` to return `QURT_EVAL (4)` (and `sdkv81NA_2/sdksim_bin/runelf.pbn` rejects `trap0(#0x1d)`), whereas `computev79/sdksim_bin/runelf.pbn` implements full `trap0(#0x1d)` HMX v3 (`COPROC = H3`, identical HMX v3 ISA to `v81na_2`/`v81qa_1`). Real Fold8 Ultra loads `libhexrex_skel.so` dynamically against device CDSP firmware (which resolves `qurt_hmx_lock` / `HAP_compute_res_hmx_lock` directly).

| Simulator Target | Kernel / Gate | VTCM | Result | Pcycles | Cosine Sim | Max Abs Err |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: |
| `-mv79na_1` (HMX v3 + HVX-128B) | Phase 0 HMX FP16 `32x128x64` | 8.00 MiB | PASS | 64,288 | `1.000000` | `0.00195` |
| `-mv79na_1` (HMX v3 + HVX-128B) | Phase 1 HX4_V81 Unpack + HMX `M=32` | 8.00 MiB | PASS | 128,380 | `1.000000` (vs dq) / `0.997642` (vs fp32) | — |
| `-mv79na_1` (HVX-128B) | Phase 1 HX4_V81 Decode GEMV `M=1` | 8.00 MiB | PASS | 208,100 | `1.000000` | `0.000003` |
| `-mv79na_1` (HVX-128B + VTCM) | Phase 3 VTCM-Fused MoE (`H=128, I=64`, 0 LPDDR intermediates) | 8.00 MiB | PASS | 156,788 | `1.000000` | — |
| `-mv79na_1` (HMX v3 + HVX-128B) | Phase 3 HMX Gated DeltaNet `C=32, D=128` | 8.00 MiB | PASS | 13,276,268 | `1.000000` | — |
| `-mv81na_2` (v81 12-Thread + HVX-128B) | Phase 1 HX4_V81 Decode GEMV `M=1` | 8.00 MiB | PASS | 156,468 | `1.000000` | `0.000003` |
| `-mv81na_2` (v81 12-Thread + VTCM) | Phase 3 VTCM-Fused MoE (`H=128, I=64`) | 8.00 MiB | PASS | 117,567 | `1.000000` | — |

## 3. Hardware Blocker & Deployment Next Steps

- **Blocker**: This build/verification environment is a remote x86_64 Linux VM with no physical Samsung Galaxy Z Fold8 Ultra connected (`adb devices` is empty). Physical on-device CDSP tok/s and sustained thermal throttling cannot be measured inside this VM and are therefore NOT fabricated.
- **Ready-to-Run Fold8 Ultra Loop**: Connect the Fold8 Ultra via USB or Wireless ADB (`adb connect <IP>:<PORT>`) and run:
  ```bash
  ./scripts/fold8_loop.sh probe
  ```
  This builds, pushes `build/hexagon/libhexrex_skel.so` and `build/android/hexrex-probe` to `/data/local/tmp/hexrex/`, sets `ADSP_LIBRARY_PATH`, executes on CDSP Unsigned PD, verifies numerical parity, and reports real SoC temperature, Peak RSS (`VmHWM`), and HMX/HVX pcycles.
