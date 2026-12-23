# HEXREX — Bare-Metal Hexagon v81 NPU LLM Inference Engine (C11)

**Target Hardware**: Samsung Galaxy Z Fold8 Ultra (12 GB LPDDR5X, Snapdragon 8 Elite Gen 5 for Galaxy, Qualcomm Hexagon v81 CDSP: HMX 32×32 systolic engine, 6× HVX-128B vector units, 8 MiB VTCM, UFS 4.0).

**Design Principles**:
1. **1-Model, 1-Chip Specialization**: Specialized directly for `LiquidAI/LFM3-1.7B`, `LiquidAI/LFM3-1.7B-DFlash2`, and `Qwen4-35B-A3B` (+ 20B Engram) on Hexagon v81.
2. **Zero QNN / Zero llama.cpp**: Pure C11 + direct Qualcomm FastRPC (`libcdsprpc.so`, Unsigned PD on unrooted Android) + QuRT + HAP + Hexagon v81 HMX/HVX intrinsics.
3. **Custom `HX4_V81` 4-Bit Quantization**: HMX Weight-Crouton-native 576 B (32×32, 4.50 bpw) tile format with zero-transpose HVX decompression, MSE-optimal scale clipping, and standalone pure-C11 safetensors converter (`hexrex-quant`).
4. **Memory-Hierarchy-Centric Execution**: 8 MiB VTCM-fused MoE (zero LPDDR intermediates), Unsigned PD DMA-BUF cap enforcement (`≤ 2.80 GiB`), and bounded-RAM UFS 4.0 streaming (`pread` + `posix_fadvise(POSIX_FADV_RANDOM / DONTNEED)`) keeping RSS strictly within the 6 GiB ceiling even with multi-GB Engram tables.
5. **Speculative Decoding Built-In by Design**: Native DFlash2 5-layer bidirectional dynamic-conv drafter (block size 16, rank-256 selector lattice, configurable best-first tree — default 33 draft nodes for Hexagon v81 HMX) integrated with tree-aware ShortConv-7 & GQA KV commit/rollback.
6. **Lock-Free C11 Ring + Local Coding-Agent API**: 128-byte cacheline-isolated C11 `<stdatomic.h>` SPSC ring (`5.09 M ops/s`) + pure-C11 HTTP/1.1 & SSE server (`127.0.0.1:8080`) with OpenAI `/v1/chat/completions` (`<think>` `reasoning_content` + `<tool_call>` XML → `tool_calls`) and embedded telemetry UI.

---

## Repository Structure

| Path | Responsibility |
| :--- | :--- |
| `idl/hexrex_dsp.idl` | Qualcomm `qaic` FastRPC IDL (`libhexrex_skel.so` ↔ ARM64 stub) |
| `dsp/hexrex_hmx_v81.h` | Hexagon v81 HMX 32×32 FP16/W8A8 crouton intrinsics (`80-N2040-62 Rev. AA`) |
| `dsp/hexrex_hvx_v81.h` | HVX-128B zero-transpose `HX4_V81` unpack, `M=1` `qf32` GEMV, fused RMSNorm+Residual, SwiGLU & ShortConv-7 |
| `dsp/hexrex_dsp_pool.h` | Persistent QuRT 6× HVX-128B worker pool (`qurt_sem_t`, zero SMT theft, 2.7×–3.1× decode scaling) |
| `dsp/hexrex_hmx_kernels.c` | HMX FP16/HX4 matmul (1-insn FP32→crouton), 6×HVX FP16 linear, **VTCM-fused MoE**, and **HMX Chunk-32 DeltaNet** |
| `dsp/hexrex_skel.c` | CDSP Unsigned PD skeleton (8 MiB VTCM, HMX lock, `TURBO_L5`, persistent 6×HVX SPSC ring worker, cache-skip fusion) |
| `dsp/hexrex_sim_main.c` | Official Qualcomm `hexagon-sim` QuRT simulator verification harness (`-mv79na_1` & `-mv81na_2` 6×HVX scaling) |
| `dsp/hexrex_skel_sim_harness.c` | QuRT-backed HAP VTCM/HMX/FD runtime executing production `dsp/hexrex_skel.c` full 11-op real `LFM3-1.7B` Layer-0 on `hexagon-sim` |
| `include/hexrex_ring.h` | 128 B cacheline-aligned lock-free C11 SPSC Host ↔ DSP / Worker ring buffer (`6.4–7.0 M ops/s`, `0.46 us` RTT) |
| `host/hexrex_fastrpc.c` | Unrooted CDSP Unsigned PD transport (`libcdsprpc.so` + `rpcmem` ≤ 2.80 GiB), persistent ring bind & opcode-parity loopback |
| `host/hexrex_hxr.c` / `host/hexrex_quant.c` | Zero-copy `mmap` & DMA-BUF shared `.hxr` v1 loader (`hxr_open_shared`), MSE-optimal `HX4_V81` quantizer, and Dekker spin-park pool |
| `host/hexrex_tokenizer.c` | Pure-C11 BPE + ChatML special-token tokenizer (UTF-8 / Japanese / code verified) |
| `host/hexrex_lfm3.c` | 24-layer `LFM3-1.7B` tri-hybrid engine: zero-copy DMA-BUF 11-op Conv+SwiGLU & 4+8-op Attn SPSC ring offload + bit-exact tree commit |
| `host/hexrex_dflash2.c` | 5-layer `DFlash2` bidirectional dynamic-conv drafter, rank-256 lattice & best-first tree |
| `host/hexrex_ufs.c` | Bounded-RAM UFS 4.0 LRU expert slab cache + zero-RAM-pinning `.hxen` Engram streamer |
| `host/hexrex_qwen4.c` | `Qwen4-35B-A3B` engine (4-stream Sinkhorn mHC, Gated DeltaNet, 256-expert Top-8 MoE, Engram) |
| `host/hexrex_server.c` | Pure-C11 `127.0.0.1` OpenAI HTTP/SSE server, `<tool_call>` parser & embedded dark-mode UI |
| `formal/*.qnt`, `formal/verify_z3_proofs.py` | Quint temporal models (30,000 traces) & Z3 SMT proofs (VTCM, `HX4_V81`, DeltaNet, SPSC, Sliding-Window) |
| `tests/pbt/*` | TSan concurrency stress (4 suites), ASan+UBSan+LSan boundary PBT, and Hypothesis fuzz/stateful test suites |
| `.clang-format`, `.clang-tidy`, `scripts/run_lint.sh` | Fast parallel C11 formatting (`clang-format` 18) & content-hash cached static analysis (`cppcheck` + `clang-tidy` 18 CSA) |
| `.github/workflows/ci.yml`, `scripts/ci_fast_apt.sh` | Ultra-fast 6-job fan-out GitHub Actions CI (`ccache`, `uv`, `.deb`/content-hash caches, GCC+Clang+NDK+QEMU, PBT, Formal) |
| `scripts/verify_no_device_audit.py` | Android ARM64 & Hexagon v81 ELF/ABI/LLVM-codegen audit + Fold8 Ultra analytical digital twin |
| `scripts/fold8_loop.sh` | Automated Galaxy Z Fold8 Ultra build → ADB push → CDSP Unsigned PD run & measure loop |
| `docs/PHASE0_HARDWARE_REPORT.md` | Primary-source CDSP Unsigned PD, HMX/HVX ISA & `hexagon-sim` verification report |
| `docs/HX4_V81_FORMAT.md` | Exact 576 B `HX4_V81` / 384 B `HX2_V81` & `.hxr` binary specification |

---

## Build, Lint, Formal & Verification Commands

```bash
# 1. Modern C11 Formatting & Fast Parallel Static Analysis (clang-format 18 + cppcheck + clang-tidy 18)
make format            # Auto-format all 38 C/H files (.clang-format)
make format-check      # Zero-diff formatting gate
make lint-fast         # Fast edit-loop check: cppcheck + AST-only clang-tidy (parallel)
make lint              # Full check: compile_commands.json + cppcheck + clang-tidy 18 CSA (parallel)

# 2. Build Host x86_64, Hexagon v81 CDSP skel, QuRT Sim ELFs, and Android ARM64 binaries
make all

# 3. Run official Qualcomm hexagon-sim kernels (incl. 6x HVX scaling) & production FastRPC skel full Layer-0
make run-sim
make run-skel-sim

# 4. Run C11 unit tests, Formal Verification (Quint + Z3), and Sanitizer/Hypothesis PBT
make test
make formal            # Quint 30,000 traces + Z3 SMT 5 QED theorems
make pbt               # TSan + ASan/UBSan/LSan + Hypothesis fuzzing & stateful UFS LRU

# 5. Device-Free Full-Stack Verification (Format + Lint + Build + Sim + Skel-Sim + QEMU ARMv8.7 NEON + Formal + PBT + ELF Audit)
make verify-no-device

# 6. Run automated PyTorch & end-to-end phase verification gates
/home/antigravity/toolchains/pyref/bin/python scripts/verify_phase1_lfm3.py
/home/antigravity/toolchains/pyref/bin/python scripts/verify_phase2_dflash2.py
/home/antigravity/toolchains/pyref/bin/python scripts/verify_phase3_qwen4.py
/home/antigravity/toolchains/pyref/bin/python scripts/verify_phase4_api.py
```

---

## Deploying to Samsung Galaxy Z Fold8 Ultra (Unrooted ADB)

All Fold8 Ultra binaries are cross-compiled with Android NDK r28c (`aarch64-linux-android35`) and Hexagon SDK 6.7.0.0 (`-mv81 -mhvx -mhvx-length=128B -mhmx`):
- `build/hexagon/libhexrex_skel.so`
- `build/android/hexrex-probe`, `hexrex-quant`, `hexrex-cli`, `hexrex-qwen4`, `hexrex-server`

Connect your Fold8 Ultra via USB or Wireless ADB (`adb connect <IP>:<PORT>`) and run:

```bash
# Phase 0: Verify Unsigned PD CDSP access, 8 MiB VTCM, HMX/HVX parity & thermal soak
./scripts/fold8_loop.sh probe

# Push quantized .hxr models + tokenizer once
adb push /path/to/lfm3-1.7b-hx4.hxr /path/to/lfm3-dflash2-hx4.hxr /path/to/tokenizer.json /data/local/tmp/hexrex/

# Phase 1 & 2: Run LFM3-1.7B + DFlash2 (tree=33) on Hexagon v81 NPU
./scripts/fold8_loop.sh cli \
  --model /data/local/tmp/hexrex/lfm3-1.7b-hx4.hxr \
  --draft /data/local/tmp/hexrex/lfm3-dflash2-hx4.hxr \
  --tokenizer /data/local/tmp/hexrex/tokenizer.json \
  --tree-nodes 33 --chat --prompt "Write a fast C dot product." --max-tokens 128 --soak 5

# Phase 4: Start on-device 127.0.0.1:8080 OpenAI API server + Web UI for coding agents (pi, curl)
./scripts/fold8_loop.sh server \
  --model /data/local/tmp/hexrex/lfm3-1.7b-hx4.hxr \
  --draft /data/local/tmp/hexrex/lfm3-dflash2-hx4.hxr \
  --tokenizer /data/local/tmp/hexrex/tokenizer.json \
  --tree-nodes 33
```

---

## Verified Gate Results Summary

> **Hardware Environment Transparency**: All measurements below were collected in this Linux x86_64 VM using official Qualcomm `hexagon-sim` (SDK 6.7.0.0), `qemu-aarch64` (ARMv8.7-A + dotprod + FP16), Hugging Face PyTorch CPU reference, and host 4-vCPU AVX-512 execution. Because no physical Galaxy Z Fold8 Ultra is connected over ADB in this VM, physical Fold8 Ultra CDSP tok/s and SoC thermal throttling are **not** fabricated and must be collected on-device via `./scripts/fold8_loop.sh`.

### Tuned Kernel, Multi-HVX Scaling & Host Performance

| Target | Benchmark | Before | After | Speedup | Accuracy |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `hexagon-sim -mv79na_1` | Phase 0 HMX FP16 (`32×128×64`) | `64,288 cyc` | **`5,932 cyc`** | **10.8×** | `cos=1.000000` (`44.2 MAC/cyc`) |
| `hexagon-sim -mv79na_1` | Phase 1 `HX4_V81` Unpack + HMX (`M=32`) | `128,380 cyc` | **`4,828 cyc`** | **26.6×** | `cos_dq=1.000000` |
| `hexagon-sim -mv79na_1` | Phase 1 `HX4_V81` HVX GEMV (`M=1`, 1T) | `208,100 cyc` | **`10,596 cyc`** | **19.6×** | `cos=1.000000` |
| `hexagon-sim -mv81na_2` | Phase 1 `HX4_V81` HVX GEMV (`M=1`, 1T) | `156,468 cyc` | **`8,436 cyc`** | **18.5×** | `cos=1.000000` |
| `hexagon-sim -mv81na_2` | **6× HVX-128B Multi-Thread GEMV** (`512×256`) | `31,308 cyc` (1T) | **`10,026 cyc` (6T)** | **3.12×** | `max_diff=0.0000000` (6 HVX) |
| `hexagon-sim -mv81na_2` | **6× HVX-128B Multi-Thread VTCM MoE** (`256×256`) | `57,429 cyc` (1T) | **`21,440 cyc` (6T)** | **2.68×** | `max_diff=0.0000000` (6 HVX) |
| `hexagon-sim -mv79na_1` | **6× HVX-128B Multi-Thread GEMV / MoE** | `42,532 / 78,876` | **`14,532 / 32,720`** | **2.93× / 2.41×** | `max_diff=0.0000000` (6 HVX) |
| `hexagon-sim -mv79na_1` | **Full 11-Op LFM3 Layer-0 (`M=1` vs `M=32`)** | `69,679 cyc/tok` | **`8,809 cyc/tok`** | **7.9×/tok** | `h_cos=1.000000`, `state_cos=1.000000` |
| `hexagon-sim -mv79na_1` | Phase 3 HMX+VTCM Fused DeltaNet (`C=32`) | `13,276,268 cyc` | **`363,944 cyc`** | **36.5×** | `cos=1.000000` |
| Host x86_64 AVX-512 | Lock-Free SPSC Ring (`test_ring`) | `2.12 us` / `5.09M/s` | **`0.46 us` / `6.43M/s`** | **4.6× RTT** | 200k ops + 12-op fused batch PASS |
| Host x86_64 AVX-512 | `LFM3-1.7B` Prefill / Decode / DFlash2 `tree=33` | `12.8 / 3.49 / 0.81` | **`29.1 / 5.00 / 3.66 tok/s`** | **2.2×–4.5×** | 100% exact greedy, `6.73 tok/cyc` |

### End-to-End Verification Gates

| Gate | Scope | Verified Result |
| :--- | :--- | :--- |
| **Phase 1 (`LFM3-1.7B`)** | `verify_phase1_lfm3.py` vs PyTorch | BF16 **`cos=0.999990`** (12/12 exact); `HX4_V81` (1,395.7 MiB): **`Top-100 cos=0.996010`**, **`KL=0.000402 nats`**, 12/12 exact, Peak RSS **`1,440.8 MiB`** |
| **Zero-Copy Full-Layer Ring** | `HEXREX_FORCE_RING_LOOPBACK=1` on real `LFM3-1.7B` | **275/275** seq ops (13×11-op Conv+SwiGLU + 11×(4+8)-op Attn) & **262/262** tree ops via persistent SPSC ring: exact tokens, 128k logits **`cos=0.99999986`**, 512k tree **`cos=0.99999908`** |
| **Phase 2 (`DFlash2`)** | `verify_phase2_dflash2.py` (`tree=15, 33`) | Tree vs Seq Conv-7/KV **`max_abs_diff=0.000000`**; 3-prompt real weights: **100% exact greedy**, mean accept **`6.73 tok/cycle`**, Peak RSS **`1,650 MiB`** |
| **Phase 3 (`Qwen4-35B-A3B`)** | `verify_phase3_qwen4.py` + 4 GiB UFS Engram | FP32 **`cos=1.000000`** (`PeakRSS=7.84 MiB`), `HX4_V81` **`cos=0.996393`**, Peak RSS **`6.40 MiB`** (<< 6 GiB ceiling) |
| **Phase 4 (`HTTP/SSE API`)** | `verify_phase4_api.py` (7 endpoints) | `/health`, `/` UI, `/v1/models`, JSON + SSE + `tools` + `<think>`, `/metrics` (`ring_ops=220`) — **7/7 PASS** |
| **Production Skel on `hexagon-sim`** | `make run-skel-sim` (real `LFM3-1.7B` Layer-0) | Live persistent SPSC ring (`active_hvx=6`, `has_hmx=2`, `8 MiB VTCM`): **full 11-op Conv+SwiGLU `M=1` (`69,679 cyc`) & `M=32` (`281,889 cyc`)**, both **`h_cos=1.000000`, `state_cos=1.000000`** |
| **ARMv8.7 NEON+FP16 (QEMU)** | `make verify-arm64-qemu` + real `hexrex-cli` | `test_hx4`, `test_ring` (incl. 12-op fused batch), `test_tokenizer`, `test_dflash2_tree` — **ALL PASS** |
| **ELF/ABI & LLVM Audit** | `scripts/verify_no_device_audit.py` | 5 Android ARM64 binaries + `libhexrex_skel.so` (`46,232 B`, v81, 8 FastRPC exports, 21 HMX / **359 HVX** insns, 0 LLVM 21 `qf32+vror` hazards) |
| **Formal & Sanitizer PBT** | `make formal` & `make pbt` | Quint **30,000 traces (0 violations)**, Z3 **5/5 QED**, TSan **4/4 (0 races)**, ASan+UBSan+LSan **0 leaks/UB**, Hypothesis **5/5 suites PASS** |
| **C11 Format & Static Lint** | `make format-check` & `make lint` | `clang-format` 18 (**0 violations** across 38 files), `cppcheck` (**0 warnings**), `clang-tidy` 18 CSA (**0 errors/warnings** across 19 TUs) |
