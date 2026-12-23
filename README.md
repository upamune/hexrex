<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/hexrex-dark.svg">
    <img src="docs/brand/hexrex.svg" alt="HEXREX" width="320">
  </picture>
</h1>

Bare-metal LLM inference on the Hexagon v81 NPU, written in C11.

**Target Hardware**: Samsung Galaxy Z Fold8 Ultra (12 GB LPDDR5X, Snapdragon 8 Elite Gen 5 for Galaxy, Qualcomm Hexagon v81 CDSP: HMX 32×32 systolic engine, 6× HVX-128B vector units, 8 MiB VTCM, UFS 4.0).

**Design Principles**:
1. **1-Model, 1-Chip Specialization**: Specialized directly for `LiquidAI/LFM3-1.7B`, `LiquidAI/LFM3-1.7B-DFlash2`, and `Qwen4-35B-A3B` (+ 20B Engram) on Hexagon v81.
2. **Zero QNN / Zero llama.cpp**: Pure C11 + direct Qualcomm FastRPC (`libcdsprpc.so`, Unsigned PD on unrooted Android) + QuRT + HAP + Hexagon v81 HMX/HVX intrinsics.
3. **Custom `HX4_V81` (4-Bit) & `HX2_V81` (2-Bit) Quantization**: HMX Weight-Crouton-native 576 B `HX4_V81` (4.50 bpw) and 384 B affine `HX2_V81` (3.00 bpw) tile formats with zero-transpose HVX decompression, MSE-optimal scale/min clipping, and a pure-C11 multi-shard `.safetensors` + `config.json` converter & `.hxen` Engram builder (`hexrex-quant`).
4. **Memory-Hierarchy-Centric Execution**: 8 MiB VTCM-fused MoE (`HX4`/`HX2`/`FP32`, zero LPDDR intermediates), zero-DRAM NPU-resident `lm_head` Top-K (`128 B/row` flush vs `512 KiB/row`), Unsigned PD DMA-BUF cap enforcement (`≤ 2.80 GiB`), and bounded-RAM UFS 4.0 streaming (`pread` + `posix_fadvise(POSIX_FADV_RANDOM / DONTNEED)`) keeping RSS strictly within the 6 GiB ceiling even with multi-GB Engram tables.
5. **Speculative Decoding Built-In by Design**: Native DFlash2 5-layer bidirectional dynamic-conv drafter (block size 16, rank-256 selector lattice, configurable best-first tree — default 33 draft nodes for Hexagon v81 HMX) integrated with tree-aware ShortConv-7 & GQA KV commit/rollback, cross-slot NPU `lm_head` (`Slot 1 -> Slot 0`), and unbiased coupled speculative sampling (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `seed`).
6. **Lock-Free C11 Ring + Local Coding-Agent API**: 128-byte cacheline-isolated C11 `<stdatomic.h>` SPSC ring with CDSP SSR auto-recovery (`AEE_ECONNRESET`) + pure-C11 HTTP/1.1 & live SSE server (`127.0.0.1:8080`) with multi-turn KV + ShortConv-7 prefix cache, OpenAI `/v1/chat/completions` (incremental `delta.reasoning_content` & `delta.tool_calls` streaming), Qwen4-35B-A3B auto-detect serving mode, and embedded telemetry UI.

---

## Repository Structure

| Path | Responsibility |
| :--- | :--- |
| `idl/hexrex_dsp.idl` | Qualcomm `qaic` FastRPC IDL (`libhexrex_skel.so` ↔ ARM64 stub) |
| `dsp/hexrex_hmx_v81.h` | Hexagon v81 HMX 32×32 FP16/W8A8 crouton intrinsics (`80-N2040-62 Rev. AA`) + row-major `W_nk` FP16 packer |
| `dsp/hexrex_hvx_v81.h` | HVX-128B zero-transpose `HX4_V81` & `HX2_V81` unpack, `M=1` `qf32` GEMV, zero-`libm` DSP math (Cody-Waite `sincosf`/`expf`/`rsqrtf`), fused RMSNorm+Residual, SwiGLU, ShortConv-7 (seq + tree) & DConv2 |
| `dsp/hexrex_dsp_pool.h` | Persistent QuRT 6× HVX-128B worker pool (`qurt_sem_t`, zero SMT theft, 2.7×–4.2× decode/GQA/GDN scaling) |
| `dsp/hexrex_hmx_kernels.c` | HMX FP16/HX4/HX2 matmul (+ hybrid `M % 32 <= 2` 6×HVX tail), **NPU-resident zero-DRAM `LM_HEAD_TOPK` (`FP16`/`HX4`/`HX2`/`FP32`)**, **VTCM-fused MoE (`HX4`/`HX2`/`FP32`)**, **HMX Chunk-32 & 6×HVX Gated DeltaNet**, and **6×HVX Online FlashAttention GQA** (Full/Sliding/Bidir/Tree + RoPE + Gate) |
| `dsp/hexrex_skel.c` | CDSP Unsigned PD skeleton (8 MiB VTCM, HMX lock, `TURBO_L5`, 4-slot dynamic multi-arena `HAP_mmap_get`, persistent 6×HVX SPSC ring worker, cross-slot `LM_HEAD_TOPK`, DSP-side tree commit & surgical DCACHE range sync) |
| `dsp/hexrex_sim_main.c` | Official Qualcomm `hexagon-sim` QuRT simulator verification harness (`-mv79na_1` & `-mv81na_2` 6×HVX scaling for GEMV, VTCM MoE `HX4`/`HX2`/`FP32`, FP16 hybrid `M=33`, `LM_HEAD_TOPK`, GQA, Bidir, GDN, DConv2, ShortConv-7 Tree) |
| `dsp/hexrex_skel_sim_harness.c` | QuRT-backed HAP VTCM/HMX/FD runtime executing production `dsp/hexrex_skel.c` real `LFM3-1.7B` Layer-0 + Multi-Arena Slot 1 (`BIND`/`DConv2`/`COPY`/cross-slot `LM_HEAD_TOPK`/`MATMUL_HX2`/`COMMIT_TREE`/`UNBIND`) on `hexagon-sim` |
| `include/hexrex_ring.h` | 128 B cacheline-aligned lock-free C11 SPSC Host ↔ DSP / Worker ring buffer (`4–7 M ops/s`, sub-us RTT, surgical DCACHE sync metadata) |
| `host/hexrex_fastrpc.c` | Unrooted CDSP Unsigned PD transport (`libcdsprpc.so` + `rpcmem` ≤ 2.80 GiB + `fastrpc_mmap(FASTRPC_MAP_FD)`), 4-slot concurrent multi-arena ring, **CDSP SSR auto-recovery (`AEE_ECONNRESET` rebind)** & full 20-opcode SIMD loopback |
| `host/hexrex_hxr.c` / `host/hexrex_quant.c` | Zero-copy `mmap` & DMA-BUF shared `.hxr` v1 loader (`hxr_open_shared`), MSE-optimal `HX4_V81` & `HX2_V81` quantizers, **multi-shard `.safetensors` (`index.json` + lazy single-shard mmap) + `config.json` auto-parser + Qwen4 cross-shard MoE slab packer + pure-C11 `.hxen` Engram builder**, and Dekker spin-park pool |
| `host/hexrex_tokenizer.c` | Pure-C11 BPE + ChatML special-token tokenizer (UTF-8 / Japanese / code verified) |
| `host/hexrex_lfm3.c` | 24-layer `LFM3-1.7B` tri-hybrid engine: **100% 24-layer + NPU `lm_head` Top-K uninterrupted single-batch SPSC ring offload** (Prefill, Decode & Tree Verify on Arena Slot 0), DSP-side `COMMIT_TREE_HVX`, OpenAI sampler & multi-turn prefix snapshot API |
| `host/hexrex_dflash2.c` | 5-layer `DFlash2` bidirectional dynamic-conv drafter, rank-256 lattice & best-first tree — **zero-copy Arena Slot 1 SPSC ring offload + cross-slot `Slot 1 -> Slot 0` NPU `lm_head` Top-16** & unbiased coupled speculative sampling (`dflash2_step_sampled` + `dflash2_specinfer_reject_step`) |
| `host/hexrex_ufs.c` | Bounded-RAM UFS 4.0 LRU expert slab cache + zero-RAM-pinning `.hxen` Engram streamer |
| `host/hexrex_qwen4.c` | `Qwen4-35B-A3B` engine (4-stream Sinkhorn mHC, **batched Chunk-32 prefill**, live `HEXREX_OP_GDN_HMX_CHUNK` + 6×HVX GDN, Full GQA, **MoE unique-expert token grouping**, 256-expert Top-8 UFS→VTCM-fused MoE `HX4`/`HX2`/`FP32` + shared expert, NPU `lm_head` Top-K, Engram) |
| `host/hexrex_server.c` | Pure-C11 `127.0.0.1` OpenAI HTTP/SSE server with **multi-turn KV + ShortConv-7 prefix cache**, full sampling parameters, live incremental SSE `reasoning_content` & `tool_calls` streaming, **Qwen4 auto-detect serving mode** & embedded dark-mode UI |
| `formal/*.qnt`, `formal/verify_z3_proofs.py` | Quint temporal models (**4 specs, 40,000 traces** incl. `multi_arena.qnt` SSR recovery) & Z3 SMT proofs (**9/9 QED**: VTCM, `HX4_V81`, DeltaNet, SPSC, Sliding-Window, SMMU cache clean, `COMMIT_TREE`, Online FlashAttn softmax, `HX2_V81` + SpecInfer) |
| `tests/pbt/*` | TSan concurrency stress (4 suites incl. concurrent Slot 0+1 multi-arena), ASan+UBSan+LSan boundary PBT (incl. `HX2_V81`, sampler/SpecInfer 50k MC unbiasedness, prefix snapshot restore), and Hypothesis fuzz/stateful test suites |
| `.clang-format`, `.clang-tidy`, `scripts/run_lint.sh` | Fast parallel C11 formatting (`clang-format` 18) & content-hash cached static analysis (`cppcheck` + `clang-tidy` 18 CSA) |
| `.github/workflows/ci.yml`, `scripts/ci_fast_apt.sh` | Ultra-fast 6-job fan-out GitHub Actions CI (`ccache`, `uv`, `.deb`/content-hash caches, GCC+Clang+NDK+QEMU, PBT, Formal) |
| `scripts/verify_no_device_audit.py` | Android ARM64 & Hexagon v81 ELF/ABI/LLVM-codegen audit + Fold8 Ultra analytical digital twin |
| `scripts/fold8_loop.sh` | Automated Galaxy Z Fold8 Ultra build → ADB push → CDSP Unsigned PD run & measure loop |
| `docs/PHASE0_HARDWARE_REPORT.md` | Primary-source CDSP Unsigned PD, HMX/HVX ISA & `hexagon-sim` verification report |
| `docs/HX4_V81_FORMAT.md` | Exact 576 B `HX4_V81` / 384 B `HX2_V81` & `.hxr` binary specification |
| [`docs/brand/`](docs/brand/) | Logos and design tokens ([JSON](docs/brand/tokens.json) · [CSS](docs/brand/tokens.css)) |
| [`website/`](website/) | Landing page, interactive simulator benchmarks and local preview instructions |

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

# 3. Run official Qualcomm hexagon-sim kernels (incl. 6x HVX scaling, HX2, LM_HEAD_TOPK) & production FastRPC skel
make run-sim
make run-skel-sim

# 4. Run C11 unit tests, Formal Verification (Quint + Z3), and Sanitizer/Hypothesis PBT
make test-parallel
make formal            # Quint 40,000 traces (4 specs) + Z3 SMT 9/9 QED theorems
make pbt               # TSan + ASan/UBSan/LSan + Hypothesis fuzzing & stateful UFS LRU

# 5. Device-Free Full-Stack Verification (Format + Lint + Build + Sim + Skel-Sim + QEMU ARMv8.7 NEON + Formal + PBT + ELF Audit)
make verify-no-device

# 6. Multi-shard quantization & pure-C11 Engram (.hxen) packing
./build/host/hexrex-quant --input /path/to/hf_checkpoint_dir --output model.hxr --arch auto --mode hx4 --expert-mode hx2
./build/host/hexrex-quant --build-engram engram.safetensors --output engram.hxen --engram-heads 8 --engram-dim 256

# 7. Run automated PyTorch & end-to-end phase verification gates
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

# Phase 1 & 2: Run LFM3-1.7B + DFlash2 (tree=33) on Hexagon v81 NPU (Slot 0 + Slot 1 concurrent ring + sampling)
./scripts/fold8_loop.sh cli \
  --model /data/local/tmp/hexrex/lfm3-1.7b-hx4.hxr \
  --draft /data/local/tmp/hexrex/lfm3-dflash2-hx4.hxr \
  --tokenizer /data/local/tmp/hexrex/tokenizer.json \
  --tree-nodes 33 --temp 0.7 --top-p 0.9 --chat --prompt "Write a fast C dot product." --max-tokens 128 --soak 5

# Phase 4: Start on-device 127.0.0.1:8080 OpenAI API server + Web UI (supports both LFM3+DFlash2 and Qwen4+Engram!)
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
| `hexagon-sim -mv79na_1` | Phase 1 `HX4_V81` Unpack + HMX (`M=32`) | `128,380 cyc` | **`4,896 cyc`** | **26.2×** | `cos_dq=1.000000` |
| `hexagon-sim -mv79na_1` | **Hybrid HMX+HVX FP16 Linear (`M=33`)** | `71,073 cyc` (HVX) | **`46,368 cyc`** (32 HMX + 1 HVX) | **1.53×** | `cos=1.000000` |
| `hexagon-sim -mv79na_1` | **`HX2_V81` 2-bit Unpack + HMX (`M=32`) & MoE** | `458,895 cyc` (HVX) | **`5,120 cyc`** (HMX) | **89.6×** | `cos32=1.000000`, `cos1=1.000000`, `MoE=1.000000` |
| `hexagon-sim -mv81na_2` | **NPU Zero-DRAM `LM_HEAD_TOPK` (`M=4, V=256, K=64`)** | Host CPU | **`69,315 cyc`** (6×HVX) | Zero DRAM | `FP16`/`HX4`/`HX2` Top-16 **`EXACT`** |
| `hexagon-sim -mv81na_2` | **6× HVX-128B Multi-Thread GEMV** (`512×256`) | `31,314 cyc` (1T) | **`10,026 cyc` (6T)** | **3.12×** | `max_diff=0.0000000` (6 HVX) |
| `hexagon-sim -mv81na_2` | **6× HVX-128B Multi-Thread VTCM MoE** (`256×256`) | `57,429 cyc` (1T) | **`21,440 cyc` (6T)** | **2.68×** | `max_diff=0.0000000` (6 HVX) |
| `hexagon-sim -mv81na_2` | **6× HVX-128B Online FlashAttn GQA** (`M=4, H=16, D=64`) | `233,736 cyc` (1T) | **`55,710 cyc` (6T)** | **4.20×** | `cos=0.999980`, `1vM=0.0000000` |
| `hexagon-sim -mv81na_2` | **6× HVX-128B Qwen4 Gated DeltaNet** (`VH=6, D=64, M=2`) | `201,171 cyc` (1T) | **`58,101 cyc` (6T)** | **3.46×** | `cos=1.000000`, `1vM=0.0000002` |
| `hexagon-sim -mv79na_1` | **Full 11-Op LFM3 Layer-0 (`M=1` vs `M=32`)** | `69,855 cyc/tok` | **`7,879 cyc/tok`** | **8.87×/tok** | `h_cos=1.000000`, `state_cos=1.000000` |
| `hexagon-sim -mv79na_1` | Phase 3 HMX+VTCM Fused DeltaNet (`C=32`) | `13,276,268 cyc` | **`363,944 cyc`** | **36.5×** | `cos=1.000000` |
| Host x86_64 AVX-512 | Lock-Free SPSC Ring (`test_ring`) | `2.12 us` / `5.09M/s` | **`1.23 us` / `4.08M/s`** | 0 errors | 200k ops + 12-op + Multi-Arena + Cross-Slot `LM_HEAD_TOPK` + SSR PASS |
| Host x86_64 AVX-512 | `LFM3-1.7B` Prefill / Decode / DFlash2 `tree=33` | `12.8 / 3.49 / 0.81` | **`29.1 / 5.00 / 3.66 tok/s`** | **2.2×–4.5×** | 100% bit-exact greedy & coupled sampled parity |

### End-to-End Verification Gates

| Gate | Scope | Verified Result |
| :--- | :--- | :--- |
| **Phase 1 (`LFM3-1.7B`)** | `verify_phase1_lfm3.py` vs PyTorch | BF16 **`cos=0.999990`** (12/12 exact); `HX4_V81` (1,395.7 MiB): **`Top-100 cos=0.996010`**, **`KL=0.000402 nats`**, 12/12 exact, Peak RSS **`1,440.8 MiB`** |
| **100%-NPU Ring + Sampling** | Real `LFM3-1.7B` + `DFlash2` (`HEXREX_FORCE_RING_LOOPBACK=1`) | **4-way 100% bit-exact parity**: Greedy CPU == Greedy 100%-NPU Ring (`ring_ops=2,796`) AND Sampled (`temp=0.7, top_p=0.9, seed=42`) CPU == Coupled Sampled 100%-NPU Ring (`ring_ops=2,384`) including cross-slot `Slot 1 -> Slot 0` NPU `lm_head` |
| **Phase 2 (`DFlash2`)** | `verify_phase2_dflash2.py` (`tree=15, 33`) | Tree vs Seq Conv-7/KV **`max_abs_diff=0.000000`** (GCC & Clang!); 3-prompt real weights: **100% exact greedy**, mean accept **`6.73 tok/cycle`**, Peak RSS **`1,650 MiB`** |
| **Phase 3 (`Qwen4-35B-A3B`)** | `verify_phase3_qwen4.py` (Gates 3A–3D + 4 GiB UFS Engram) | **Gate 3A** FP32 `cos=1.000000` (`PeakRSS=9.43 MiB`); **Gate 3B** `HX4_V81` `cos=0.996393` (`7.42 MiB`); **Gate 3C** Live Ring + NPU Top-K + MoE Grouping (`ring_ops=713`, `cos vs CPU=1.000000`, `moe_grp=177 < 352`); **Gate 3D** Live `HEXREX_OP_GDN_HMX_CHUNK` (`C=32, D=128`, `cos=1.000000`, `gdn_hmx32=2`, `moe_grp=89 < 312`) |
| **Multi-Shard `HX2` & Engram** | `hexrex-quant` multi-shard + `config.json` + `--build-engram` | 2-shard Qwen4 checkpoint + cross-shard `HX2_V81` MoE slab packing + pure-C11 `.hxen` (`PeakRSS=1.79 MiB`): CPU vs Live Ring **`cos=1.000000`**, **`max_abs_err=0.000000`** |
| **Phase 4 (`HTTP/SSE API`)** | `verify_phase4_api.py` (8/8 endpoints & modes) | `/health`, `/` UI, `/v1/models`, **multi-turn KV+Conv-7 prefix cache exact parity (`turn2_reused=37`, `sys_reused=16`)**, seeded OpenAI sampling, live SSE `reasoning_content` + `tool_calls`, `/metrics` (`cache_hits=3`, `ring_ops=344`), and **Qwen4 live-ring HTTP mode** — **8/8 PASS** |
| **Production Skel on `hexagon-sim`** | `make run-skel-sim` (real `LFM3-1.7B` Layer-0 + Slot 1) | Live persistent SPSC ring (`active_hvx=6`, `has_hmx=2`, `8 MiB VTCM`): **11-op LFM3 Layer-0 `M=1` (`69,855 cyc`) / `M=32` (`252,128 cyc`, `h_cos=1.000000`)** + **Multi-Arena Slot 1 `BIND`/`DConv2`/`COPY`/cross-slot `LM_HEAD_TOPK` (`TOPK_ONLY` & `DUAL_OUT` `err=0.00000`, `EXACT`)/`MATMUL_HX2` (`err=0.00000`)/`COMMIT_TREE`/`UNBIND`** |
| **ARMv8.7 NEON+FP16 (QEMU)** | `make verify-arm64-qemu` + real `hexrex-cli` | `test_hx4` (`HX4`+`HX2`), `test_ring` (incl. cross-slot `LM_HEAD_TOPK` + `HX2` MoE + SSR recovery), `test_tokenizer`, `test_dflash2_tree` (real 1.7B `0.000000` diff) — **ALL PASS** |
| **ELF/ABI & LLVM Audit** | `scripts/verify_no_device_audit.py` | 5 Android ARM64 binaries + `libhexrex_skel.so` (`113,112 B`, v81, 8 FastRPC exports, **42 HMX / 715 HVX-128B** insns, 0 unexpected UND, 0 LLVM 21 `qf32+vror` hazards) |
| **Formal & Sanitizer PBT** | `make formal` & `make pbt` | Quint **40,000 traces across 4 specs incl. `multi_arena.qnt` (0 violations)**, Z3 **9/9 QED**, TSan **4/4 (0 races)**, ASan+UBSan+LSan **0 leaks/UB** (incl. SpecInfer 50k MC `max_err=0.00300` & prefix snapshot restore `0.0000000`), Hypothesis **5/5 suites PASS** |
| **C11 Format & Static Lint** | `make format-check` & `make lint` | `clang-format` 18 (**0 violations** across 38 files), `cppcheck` (**0 warnings**), `clang-tidy` 18 CSA (**0 errors/warnings** across 19 TUs) |
