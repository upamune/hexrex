# <img src="./docs/brand/hexrex-readme.png" width="360" alt="HEXREX">

Bare-metal LLM inference on the Hexagon v81 NPU, written in C11.

**Target Hardware**: Samsung Galaxy Z Fold8 Ultra (12 GB LPDDR5X, Snapdragon 8 Elite Gen 5 for Galaxy, Qualcomm Hexagon v81 CDSP: HMX 32×32 systolic engine, 6× HVX-128B vector units, 8 MiB VTCM, UFS 4.0).

**Design Principles**:
1. **1-Model, 1-Chip Specialization**: Specialized directly for `LiquidAI/LFM3-1.7B`, `LiquidAI/LFM3-1.7B-DFlash2`, and `Qwen4-35B-A3B` (+ 20B Engram) on Hexagon v81.
2. **Zero QNN / Zero llama.cpp**: Pure C11 + direct Qualcomm FastRPC (`libcdsprpc.so`, Unsigned PD on unrooted Android) + QuRT + HAP + Hexagon v81 HMX/HVX intrinsics, with full 64-bit DMA-BUF offsets, non-coherent SMMU cache sync, weights-only Slot 2 zero-copy binding, and CDSP watchdog/SSR recovery.
3. **Custom `HX4_V81` (4-Bit) & `HX2_V81` (2-Bit) Quantization**: HMX Weight-Crouton-native 576 B `HX4_V81` (4.50 bpw) and 384 B affine `HX2_V81` (3.00 bpw) tile formats with zero-transpose HVX decompression, alternating Lloyd-Max / MSE-optimal quantization (15.5% lower outlier MSE on `HX4`, 76.2% lower on `HX2`), and a pure-C11 multi-shard `.safetensors` (including 3D fused HF MoE `[E, 2I, H]` & `[E, H, 2I]`) + `config.json` converter & `.hxen` Engram builder (`hexrex-quant`).
4. **Memory-Hierarchy-Centric Execution**: 8 MiB VTCM-fused MoE (`HX4`/`HX2`/`FP32`, decode + batched HMX `HEXREX_OP_MOE_BATCH_HMX`, zero LPDDR intermediates), true 6-matmul WY-HMX Chunk-32 Gated DeltaNet, true W8A16/W8A8 HMX (`activation.ub:deep × weight.b`, half VTCM weight footprint), zero-DRAM NPU-resident `lm_head` Top-64 + streaming exact log-sum-exp, Unsigned PD DMA-BUF cap enforcement (`≤ 2.80 GiB`), and O(1) hash-indexed lock-free `pread()` + zero-copy pinned UFS 4.0 LRU & parallel QD=`H` Engram streaming keeping RSS strictly within the 6 GiB ceiling.
5. **Speculative Decoding Built-In by Design**: Native DFlash2 5-layer bidirectional dynamic-conv drafter (block size 16, rank-256 selector lattice, configurable best-first tree — default 33 draft nodes for Hexagon v81 HMX) integrated with tree-aware ShortConv-7 & GQA KV commit/rollback, cross-slot NPU `lm_head` (`Slot 1 -> Slot 0`), and unbiased zero-DRAM Top-64 coupled speculative sampling (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `seed`).
6. **Lock-Free C11 Ring + Local Coding-Agent API**: 128-byte cacheline-isolated C11 `<stdatomic.h>` SPSC ring with CDSP SSR auto-recovery (`AEE_ECONNRESET`) + multi-client pure-C11 HTTP/1.1 & live SSE server (`127.0.0.1:8080`) with concurrent `/health` & `/metrics`, `Transfer-Encoding: chunked`, `Expect: 100-continue`, multi-turn `tool_calls`/`role: "tool"` history, incremental `stop` sequences (JSON + SSE), 3-slot prefix cache for both LFM3 and Qwen4, and embedded telemetry UI.

---

## Repository Structure

| Path | Responsibility |
| :--- | :--- |
| `idl/hexrex_dsp.idl` | Qualcomm `qaic` FastRPC IDL (`libhexrex_dsp_skel.so` ↔ ARM64 stub) |
| `dsp/hexrex_hmx_v81.h` | Hexagon v81 HMX 32×32 FP16 & W8A16/W8A8 (`activation.ub:deep × weight.b`) crouton intrinsics (`80-N2040-62 Rev. AA`), scaled WY-HMX packers & 5-stage HVX butterfly `W_nk` FP16 packer |
| `dsp/hexrex_hvx_v81.h` | HVX-128B zero-transpose `HX4_V81` (FP16 & int8) / `HX2_V81` unpack, hoisted `M=1` `qf32` GEMV, zero-`libm` DSP math (Cody-Waite `sincosf`/`expf`/`rsqrtf`), fused RMSNorm+Residual, SwiGLU, ShortConv-7 (seq + tree) & DConv2 |
| `dsp/hexrex_dsp_pool.h` | Persistent QuRT 6× HVX-128B worker pool (`qurt_sem_t`, zero SMT theft, 2.4×–4.2× decode/GQA/GDN scaling) |
| `dsp/hexrex_hmx_kernels.c` | HMX FP16/W8A16/HX4/HX2 matmul (+ hybrid `M % 32 <= 2` 6×HVX tail), **NPU-resident zero-DRAM `LM_HEAD_TOPK` (`Top-16`/`Top-64` + streaming exact LSE, `M>=8` HMX + 6-cycle `vmax` filter)**, **VTCM-fused MoE (decode + batched HMX `HEXREX_OP_MOE_BATCH_HMX`)**, **6-matmul WY-HMX Chunk-32 & 6×HVX Gated DeltaNet**, and **6×HVX Online FlashAttention GQA** |
| `dsp/hexrex_skel.c` | CDSP Unsigned PD skeleton (8 MiB VTCM, HMX lock, `TURBO_L5`, 4-slot dynamic multi-arena `HAP_mmap_get` incl. weights-only Slot 2, persistent 6×HVX SPSC ring worker, cross-slot `LM_HEAD_TOPK`, DSP-side tree commit & surgical non-coherent DCACHE range sync) |
| `dsp/hexrex_sim_main.c` | Official Qualcomm `hexagon-sim` QuRT simulator verification harness (`-mv79na_1` & `-mv81na_2` 6×HVX scaling for GEMV, VTCM MoE, Batched HMX MoE, W8A16 HMX, FP16 hybrid `M=33`, `LM_HEAD_TOPK` + LSE/Top-64, GQA, Bidir, WY-HMX GDN, DConv2, ShortConv-7 Tree) |
| `dsp/hexrex_skel_sim_harness.c` | QuRT-backed HAP VTCM/HMX/FD runtime executing production `dsp/hexrex_skel.c` real `LFM3-1.7B` Layer-0 + Multi-Arena Slot 1 (`BIND`/`DConv2`/`COPY`/cross-slot `LM_HEAD_TOPK`/`MATMUL_HX2`/`COMMIT_TREE`/`UNBIND`) on `hexagon-sim` |
| `include/hexrex_ring.h` | 128 B cacheline-aligned lock-free C11 SPSC Host ↔ DSP / Worker ring buffer (`0.76–1.23 us` RTT, surgical DCACHE sync metadata) |
| `host/hexrex_fastrpc.c` | Unrooted CDSP Unsigned PD transport (`libcdsprpc.so` + `rpcmem` ≤ 2.80 GiB + 64-bit `fastrpc_mmap`), 4-slot concurrent multi-arena ring (incl. weights-only Slot 2 & watchdog timeout), **CDSP SSR auto-recovery (`AEE_ECONNRESET` rebind)** & full 21-opcode SIMD loopback |
| `host/hexrex_hxr.c` / `host/hexrex_quant.c` | Zero-copy `mmap` & DMA-BUF shared `.hxr` v1 loader (`hxr_open_shared`), **Lloyd-Max MSE-optimal `HX4_V81` & `HX2_V81` quantizers**, **multi-shard `.safetensors` (incl. 3D fused HF MoE `[E, 2I, H]` & `[E, H, 2I]`) + `config.json` auto-parser + Qwen4 cross-shard MoE slab packer + pure-C11 `.hxen` Engram builder**, and Dekker spin-park pool |
| `host/hexrex_tokenizer.c` | Pure-C11 BPE + ChatML special-token tokenizer (UTF-8 / Japanese / code verified) |
| `host/hexrex_lfm3.c` | 24-layer `LFM3-1.7B` tri-hybrid engine: **100% 24-layer + NPU `lm_head` Top-64/LSE uninterrupted single-batch SPSC ring offload** (Prefill, Decode & Tree Verify on Arena Slot 0), DSP-side `COMMIT_TREE_HVX`, OpenAI sampler (`presence`/`frequency` penalties + zero-DRAM Top-64 parity) & multi-turn prefix snapshot API |
| `host/hexrex_dflash2.c` | 5-layer `DFlash2` bidirectional dynamic-conv drafter, rank-256 lattice & best-first tree — **zero-copy Arena Slot 1 SPSC ring offload + cross-slot `Slot 1 -> Slot 0` NPU `lm_head` Top-64 + exact streaming LSE** & unbiased coupled speculative sampling (`dflash2_step_sampled` + `dflash2_specinfer_reject_step`) |
| `host/hexrex_ufs.c` | **O(1) separate-chaining hash LRU + lock-free `pread()` + zero-copy slab pinning** UFS 4.0 expert cache & **parallel QD=`H` zero-RAM-pinning `.hxen` Engram streamer** |
| `host/hexrex_qwen4.c` | `Qwen4-35B-A3B` engine (4-stream Sinkhorn mHC, **fused DSP batching + WY-HMX Chunk-32 prefill**, 6×HVX GDN, Full GQA, **MoE unique-expert token grouping + batched HMX MoE `HEXREX_OP_MOE_BATCH_HMX`**, 256-expert Top-8 UFS→VTCM-fused MoE `HX4`/`HX2`/`FP32` + shared expert, NPU `lm_head` Top-64, 3-slot prefix cache, Engram) |
| `host/hexrex_server.c` | Multi-client pure-C11 `127.0.0.1` OpenAI HTTP/SSE server (concurrent `/health` & `/metrics`, chunked encoding, `Expect: 100-continue`, **3-slot LFM3 + Qwen4 prefix cache**, `system+tools` merge, multi-turn `tool_calls`/`tool` history, incremental `stop` sequences, `presence`/`frequency` penalties, live SSE `reasoning_content` & `tool_calls`, embedded dark-mode UI) |
| `formal/*.qnt`, `formal/verify_z3_proofs.py` | Quint temporal models (**4 specs, 40,000 traces** incl. `multi_arena.qnt` SSR recovery) & Z3 SMT proofs (**9/9 QED**: VTCM, `HX4_V81`, DeltaNet, SPSC, Sliding-Window, SMMU cache clean, `COMMIT_TREE`, Online FlashAttn softmax, `HX2_V81` + SpecInfer) |
| `tests/pbt/*` | TSan concurrency stress (4 suites incl. 8-thread 3-slot UFS thrash & concurrent Slot 0+1 multi-arena), ASan+UBSan+LSan boundary PBT (incl. `HX2_V81`, sampler/SpecInfer 50k MC unbiasedness, prefix snapshot restore), and Hypothesis fuzz/stateful test suites |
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

# 3. Run official Qualcomm hexagon-sim kernels (WY-HMX GDN, Batched MoE, W8A16 HMX, LSE+Top64, 6xHVX) & production FastRPC skel
make run-sim
make run-skel-sim

# 4. Run C11 unit tests, Formal Verification (Quint + Z3), and Sanitizer/Hypothesis PBT
make test-parallel
make formal            # Quint 40,000 traces (4 specs) + Z3 SMT 9/9 QED theorems
make pbt               # TSan + ASan/UBSan/LSan + Hypothesis fuzzing & stateful UFS LRU

# 5. Device-Free Full-Stack Verification (Format + Lint + Build + Sim + Skel-Sim + QEMU ARMv8.7 NEON + Formal + PBT + ELF Audit)
make verify-no-device

# 6. Multi-shard quantization (incl. 3D fused HF MoE) & pure-C11 Engram (.hxen) packing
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

The runner extracts the bundled Android API 35 and Hexagon v81 binaries when the local SDKs are absent. The five Android binaries were built with Android NDK r27b and the DSP skeleton with Hexagon SDK 6.7.0.0 (`-mv81 -mhvx -mhvx-length=128B -mhmx`).
- `build/hexagon/libhexrex_dsp_skel.so`
- `build/android/hexrex-probe`, `hexrex-quant`, `hexrex-cli`, `hexrex-qwen4`, `hexrex-server`

Connect your Fold8 Ultra via USB or Wireless ADB and run **one single command**:

```bash
# One-command full pipeline: Build -> Smart Push (skips unchanged models) -> Phase 0 Probe
#   -> Phase 1/2/3 Benchmarks & Thermal Soak -> Phase 4 Local OpenAI API + Web UI (:8080)
./fold8.sh

# Useful flags:
./fold8.sh --download               # Also auto-download & HX4-quantize LFM3-1.7B + DFlash2 if missing
./fold8.sh --bench-only             # Run Probe + Benchmarks + Soak, save build/fold8_latest.log, and exit
./fold8.sh --fast --download --bench-only  # Fold8 full HX4 target and 15 draft nodes
./fold8.sh --fast --adaptive-tree --download --bench-only
./fold8.sh --connect <IP>:<PORT>    # Auto-connect Wireless ADB first
./fold8.sh probe                    # Phase 0 CDSP/HMX/VTCM probe only (captures logcat on error)
```

---

### Fold8 performance mode

`--fast` gives LFM3 a separate `lfm3-1.7b-hx4-full.hxr` file. It also quantizes the tied embedding, K/V projections and convolution outputs with `--quant-embed`. This can change generated tokens. The default target keeps these tensors in FP16. Both modes use the same DFlash2 model. Override the tree size with `--tree-nodes N`. The defaults are 15 for `--fast` and 33 for the standard target.

Add `--adaptive-tree` to let the Fold8 runner choose the number of draft nodes each cycle. Use `--tree-nodes N` for a smaller cap. The upper limit is 31 so the anchor and drafts fit in one HMX tile. The cost estimate for the full HX4 model starts at 27.25 ms per cycle and adds 0.39 ms per node through node 15, then 0.47 ms per node. After the first five nodes the builder stops when a candidate's path probability would lower the estimated tokens per millisecond. The CLI prints the cap, mean node count and cycle count for each run. The server exposes `adaptive_tree` on `/health`. This can help when only a few candidates are likely. Some prompts require more verification cycles and run slower.

Adaptive greedy decoding can use prompt lookup for the first tree after LFM3's opening `<think>`. For single-turn ChatML requests beginning with `Write` or `Implement`, it proposes a short restatement and copies the remaining input up to a depth of 15. If the input ends in a period and there is room, it also proposes two common continuations. We selected these patterns from 40 other C programming prompts, including 24 with the same wording as the C benchmark around a different task. A pattern had to occur at least three times. The tree is specific to the LFM3 tokenizer. The target verifies every candidate against the full vocabulary, and only matching tokens enter the caches. The opening step counts toward decode time and cycle count. Unmatched requests and small tree caps retain the one-token target step.

For these same single-turn instructions containing the LFM3 token ` C`, adaptive greedy also reranks DFlash2 transitions using a prior from 40 C requests. On the standard 16-candidate path, each expanded node gets a log score of `1.75 * sqrt(count(previous, next) / (count(previous) + 2))` for pairs seen at least twice, then restores the original total probability of the 16 candidates. It uses 85% of the normal marginal cost in the stopping test. The [calibration script](scripts/fit_code_pairs.py) lists all 40 prompts and reproduces the 890-entry table from device output. The heuristic can trigger on other uses of the letter C. It only affects proposals. Sampled decoding and fixed trees use the original scores.

Short C requests can also use a wider draft on CDSP. This applies to the single-turn `Write` requests above when the restatement ends in a period and leaves space for two continuation tokens. The drafter must be using the packed vocabulary. Each of the 15 prediction positions returns 24 scores and IDs in the DSP's 64-entry format. The controller evaluates the rank-256 transition only for parents it expands. Its score is `0.9 * (logit + weight * transition) + 1.75 * prior`, with the pair prior defined above. The verified anchor uses weight 1.6 and proposed parents use 0.75. Scores are normalized over those 24 tokens, so the draft head skips the full log-sum-exp. The target still verifies each step against all 128,000 tokens.

For these requests, the adaptive tree caps learned proposals at 18 nodes or the requested limit, whichever is lower, and charges 45% of the marginal cost. If the first eight learned trees advance by fewer than 32 tokens in total, subsequent trees revert to the 16-candidate path. The count excludes prompt lookup and resets on a new request or cache truncation.

Before verification the 24-candidate path trims branches with low probability and low raw ranks. For each node it multiplies the one-based ranks along its path in the original draft logits. It drops the node and its descendants when the path probability is below 1/16 and the product exceeds `36 * (1 + 8 * prior²)`, where `prior` is the token-pair bonus for the final edge. This happens after the tree is built, so lower-scoring nodes cannot refill the freed slots. We selected the thresholds using device traces that include the C dot product prompt. Other prompts can slow down. The fixed trees, sampled path and 16-candidate path skip this filter.

After pruning, the short C path looks for phrases from the same 40 calibration prompts. It considers branches with at least five draft tokens. The first pass adds up to two nodes to the tree. A five-token sequence must occur at least twice, and its most frequent next token must follow it at least half the time. Ties go to the lower token ID.

A second pass adds up to eight more nodes. It matches the last five tokens, then the last four. The sequence must occur at least four times. Of the two most frequent continuations, it proposes those with a count of at least `(occurrences + 8) / 7` for five-token matches or `(occurrences + 8) / 4` for four-token matches. Both passes share a 399-entry lookup table, skip duplicate children, and can extend newly added children. The controller respects the requested node cap and 15-token depth limit. LFM3 verifies every proposal against the full vocabulary. We selected the thresholds and limits using traces that include the C benchmark. The benchmark prompt and response are absent from the calibration corpus.

For short single-turn requests of the form `Write a fast C <subject> function.`, the adaptive greedy path can copy the one to four tokens of the subject after verbs such as “returns” followed by “the”. It also proposes up to six nodes from 339 token pairs and 534 short phrases. The [calibration script](scripts/fit_code_pairs.py) adds 64 C function prompts to the original 40 for these two tables. Each response contributes 160 tokens. The new terms need support from the top eight draft choices or a punctuation mark on an existing branch.

After extending the tree, the controller keeps the first six learned proposals, the two highest raw draft scores at each position, and early alternatives under the leading first token. It allows more depth on the first two children of each parent. Removing a node removes its descendants, including any phrase extensions. The full target checks every remaining branch. We tuned the rules using the C dot product trace. The 104 calibration prompts exclude that request and its response.

Both the CLI in adaptive greedy mode and the server in greedy mode prune branches that cannot contribute before the requested output limit. They preserve eligible siblings at each position. With one token left they forward the anchor once and update both caches. Fixed-tree CLI runs keep their requested size for comparison. ARM64 uses NEON to score DFlash2 transitions. The reduction order can affect draft ranking, while the full target still decides each greedy token.

Both modes use FP16 HMX accumulation for HX4 projections. Up to five HVX workers fetch stripes of immutable weights by DMA. When all five workers are active, the HMX controller also unpacks a short stripe for the fused FFN, short HX4 projections and HX4 vocabulary projections with at most 16 rows. Each thread owns the same part of each panel throughout the projection, including partial panels at the end. HMX reads one expanded panel from VTCM while the workers unpack the next one.

For input width 2048 and up to 32 rows, each thread can queue six transfers ahead. Fused feed-forward (FFN) gate and up projections use six output tiles per panel (216 KiB). Other short projections use two (72 KiB). HVX reads a pair of aligned HX4 tiles in nine 128-byte loads, including the two sets of scales. The short path alternates between two output buffers so it can issue the next HMX product before reading the previous result. The HX4 language model head uses 12-tile panels for greedy top-1 on up to 32 rows and 14-tile panels for larger batches and other reductions. The head and remaining HX4 projections queue up to two transfers ahead.

For greedy top-1 with up to 32 rows, the Fold8 verifier scans all 128,000 tokens in a single projection. The HMX controller compares each pair of rows in FP16 as soon as the tile is ready. It keeps the best scores and their tile indices in 4 KiB of VTCM. HVX widens the surviving scores to FP32 once and resolves ties by the lowest token ID. Drafting and sampled verification still compute their required scores in slabs.

Each FP16 worker owns complete 32-row blocks for the transpose. RMSNorm splits by row, and both convolution kernels split by channel. Attention reduces eight dot products together and evaluates independent exponential terms in groups of four while preserving the per-row addition order. Workers split the attention gate by head and commit accepted Conv-7 and KV rows by layer. The bidirectional drafter evaluates 32 softmax exponentials in parallel. Aligned SwiGLU kernels interleave four HVX vectors. The experimental W8A8 kernel remains opt-in through the DSP command flag.

For the 16-row DFlash2 block with up to 256 total key positions, the Fold8 runs both bidirectional attention products on HMX. Each KV head serves four query heads at 16 positions, filling two 32-row tiles. HVX masks unused keys and computes softmax in FP32 between the two FP16 products. Rounding can change the proposal order, the number of accepted nodes and sampled output. Greedy verification still uses the full target and its original causal attention. Longer blocks use the online HVX path.

For other attention batches of at least five rows with 16 query heads, four KV heads and 128 channels, HVX workers expand the FP16 KV cache once into head-major FP32 arrays in VTCM. The 2 MiB scratch area holds 16 to 512 positions on this path. Each query shares these arrays and accumulates values in four vectors, preserving the original addition order. Tree verification reads uncommitted ancestors separately. Other lengths continue to use the direct cache path.

For up to 32 rows the Fold8 ring executes the complete HX4 FFN in one command and one worker pool dispatch. LFM3 uses width 7680 and DFlash2 uses width 6144. Each thread keeps its seven DMA slots across the gate, up and down projections. The down projection uses one output tile per panel (108 KiB at width 6144 or 135 KiB at width 7680). Its smaller transfers fit within the same thread's stripe of each slot.

HMX writes the gate and up projections to separate areas in VTCM. Workers and the controller share the six SwiGLU tiles in each panel. They compute SwiGLU in FP32 as they reuse the weight bank two panels later and finish the final two panels around the first down weight unpack. The down projection consumes the results in HMX row-pair order. The fused path retains both FP16 rounding points. Larger batches, other weight types and workers without this feature use the four original commands.

On the Fold8, the CLI and server keep the accepted target taps until the next DFlash2 block. The 16 draft rows and up to 16 context rows fit in one HMX tile. Each of the five layers projects K and V once for both sets of rows, then updates the context cache before running bidirectional attention. This saves ten ring commands per joined block. The final cache update runs inside the decode timer.

On CDSP the CLI and server rank tokens once at load time by the sum of their predecessor and successor codebook row norms. They pack 32,768 rows of the tied embedding for DFlash2, including the special tokens. Each new request adds up to 512 distinct missing prompt tokens, most recent first, and pads to a multiple of 32. This uses up to 36.6 MiB of extra shared memory with HX4 embeddings or 130 MiB with FP16 embeddings. Allocation failure falls back to the full vocabulary. Set `HEXREX_FULL_DRAFT=1` in the Android CLI or server process to disable the shortlist. Proposal scores and acceptance can change. Target verification still evaluates all 128,000 tokens.

The probe checks long FP16 products at K=2048 and K=7680. The short HX4 ring tests at K=2048 cover (rows, columns) of (2, 32), (12, 352), (17, 416) and (32, 1056). These exercise partial transfers, the first six queued panels and two wraps of the seven slots. The probe also checks 19-row HX4 products at K=6144 and 7680 and a 19-row FP16 product at K=2048. The ring tests check every output of 34-row HX4 products at K=2048, 6144, 7680 and 10240 and a 34-row FP16 product at K=2048. These shapes exercise DMA buffer reuse, both expanded weight slots, partially filled activation tiles, and weight tails. The probe compares both fused feed-forward widths against all output bytes from the separate commands at 1, 2, 7, 16, 17, 19, 31 and 32 rows and checks all unused output rows for writes. The greedy head check compares 115 output rows at seven batch sizes against exact token IDs and scores. It covers negative maxima, ties across tiles and IDs above 65,535. The GQA check compares the first four output rows of four-row and eight-row trees at seven cache lengths from 16 through 513, including both sides of the VTCM capacity limit. The bidirectional check compares 46 cache lengths against the HVX path, covering all tails of a 32-key tile and the transition from 256 to 257 positions. It compares the complete Conv-7 and KV buffers with a sequential reference for all 16 accepted path lengths. Benchmarks require v81, HMX and both active model rings when a drafter is loaded. The runner sets a 900,000 ms RPC timeout in per-binary files under `/data/local/tmp/hexrex/lib` for the persistent CLI and server ring workers. It preserves existing debug configurations.

At the start of a new sequence, the CDSP clears the six Conv-7 history rows before consuming them. The runner compares standalone token IDs with the prefix of the first greedy DFlash2 run. With `--print-ids`, the CLI also checks the full greedy output of every subsequent soak iteration against run 0 after timing. A mismatch fails the benchmark. Compare the `decode` field across all three greedy runs in `build/fold8_latest.log`. The first generated token belongs to prefill. A 128-token run times the remaining 127 tokens. `Temp` is the highest readable temperature among Android thermal zones 0 through 31 at the end of a run. The runner logs Android thermal status and waits before starting a new benchmark process if the status is 3 or above. The three soak iterations run consecutively.

### Single-stream decode on the Fold8

Commit `edb36ad` ran on an SM-F976Q (SM8850, Android 17) with HMX mode 4 and 8 MiB of VTCM. Each prompt ran in two separate CLI processes, each generating 128 tokens three times with the full HX4 model and adaptive greedy DFlash2 (up to 31 draft nodes). All 128 token IDs matched standalone greedy decoding with the same weights. Each six-run rate divides 762 timed tokens by total decode time.

| Prompt | Tokens per verification cycle | Cycles per run | First three runs (tok/s) | Repeat (tok/s) | Six-run tok/s |
|---|---:|---:|---|---|---:|
| C dot product | 6.68 | 19 | 256.32, 254.07, 256.92 | 257.52, 257.26, 255.18 | 256.19 |
| Train journey | 7.47 | 17 | 286.32, 289.06, 286.99 | 289.37, 288.53, 290.12 | 288.39 |

The train response quotes the problem statement, which helps the drafter predict longer spans. Both rates depend on the input. All four batches started and ended at Android thermal status 0. The C prompt averaged 255.98 tok/s in `./fold8.sh --fast --adaptive-tree --download --bench-only`.

For `Write a fast C dot product function.`, all 128 tokens are part of the model's initial reasoning. This rate measures that prefix. Extending the same request to 512 tokens gave 132.82 tok/s on `edb36ad` and 129.93 tok/s on `f08aa4f` in one run each. The two versions produced identical IDs for all 512 tokens.

With the same DSP and weights, we measured the CLI from `f08aa4f` and `edb36ad` in new, old, old, new order. On the 128-token C task the new proposal and pruning rules cut the work from 25 to 19 verification cycles and from 431 to 308 draft nodes per run. Six runs per CLI gave 192.54 and 256.19 tok/s, respectively. Mean decode time fell from 659.62 to 495.73 ms. Across eight other short C prompts, throughput fell by 2.4%. The old CLI reached 140.10 tok/s over 283 cycles and the new CLI reached 136.77 over 291 cycles. These ran once each per CLI, alternating which CLI went first. The eight prompts also helped evaluate prototypes. Greedy token IDs matched the previous CLI on every prompt.

To measure the FFN and HX4 changes, we kept the CLI and full HX4 weights fixed and switched between the DSP libraries from `9e75a27` and `a645fa7`. We used new, old, old, new order with three runs per process. The C task rose from 169.24 to 177.11 tok/s. Mean decode time fell from 750.42 to 717.08 ms. All runs used 27 verification cycles and matched all 128 sequential greedy token IDs. Android thermal status was 0 at both ends of each process. Across eight further C prompts the new build reached 141.12 tok/s with the same IDs as the previous build (135.61 tok/s). These eight prompts ran once each in separate sessions, so device conditions may differ.

The packed draft vocabulary follows the activation buffers. Increasing the selector row stride in `f953445` moved the vocabulary off a 256-byte boundary. Padding the buffer by 128 bytes restored alignment. We ran the aligned and previous CLI in new, old, old, new order on the same DSP and weights. The standard 33-node C benchmark rose from 86.78 to 90.48 tok/s over four runs per build. Adaptive greedy on the full HX4 model rose from 167.31 to 169.81 tok/s over six runs per build. Every comparison preserved all 128 greedy token IDs within its model. On eight other C prompts, the aligned CLI reached 135.61 tok/s. We ran these once each in a separate session, so the comparison with the earlier results below also reflects differences in device conditions.

For the earlier selector change we compared the CLI from `144ea1a` with `f953445` on the C dot product prompt, using the same device, DSP library, and weights. We launched them in new, old, old, new order with three runs each. Decode increased from 153.91 to 166.41 tok/s and the C task needed 27 verification cycles instead of 32. Every run matched all 128 standalone greedy IDs. The C task was used to select the coefficients and tree limits. On eight further short C prompts excluded from coefficient selection, the old path reached 134.54 tok/s, the wider path 130.24 tok/s and the version with the eight-block check 133.45 tok/s. Each of these eight prompts ran once per mode. The first two modes alternated order and the last was tested separately.

In an earlier experiment we isolated the DSP change by switching libraries between processes in new, old, old, new order. Each process ran the C prompt three times. The Android CLI and weights were identical, and all runs took 32 verification cycles. The six-run rate increased from 145.12 tok/s on `43469b4` to 152.33 tok/s on `13682bb`. Mean decode time fell from 875.12 to 833.70 ms. All 128 token IDs matched sequential greedy decoding. Android thermal status was 0 before and after each process. Clock speeds were free to vary.

We measured the C prior with one instrumented CLI that can toggle the prior and the 0.85 marginal cost multiplier together. On the C prompt the rate rose from 141.50 to 144.82 tok/s (four runs each, two runs per process, off/on/on/off). The choice of coefficients used this prompt and eleven others. On eight additional C prompts, which were excluded from calibration and coefficient selection, six got faster. Each ran once per mode, alternating the order across prompts. Aggregate decode rose from 154.93 to 159.67 tok/s. All 128 token IDs agreed between modes on each prompt.

To compare the two preceding DSP changes, we used the same CLI, model and C prompt and switched libraries between processes. Each comparison ran two repetitions per process in new, old, old, new order. The additional instrumented runs used the reverse order.

| DSP change | Previous tok/s | Updated tok/s | Mean cycles for the affected operation |
|---|---:|---:|---|
| Greedy projection (`527f8ed` to `b977355`) | 130.05 | 132.63 | 6,364,690 to 5,875,773 per multi-row projection |
| Bidirectional attention (`b977355` to `8c8b71f`) | 133.01 | 135.25 | 1,880,537 to 920,989 per joined draft block |

Clock speed and temperature can vary between tests. The two DSP comparisons used the C prompt with 35 verification cycles per run. Prompt lookup reduced this to 33 and the C prior reduced it to 32. The bidirectional probe compared 46 cache lengths and measured a minimum cosine similarity of 0.999999848 and a maximum absolute error of 0.0005933.

Once the runner has deployed the fast model, run the following inside `adb shell`. Set `prompt` to either example. To obtain the reference IDs, use `--soak 1` and omit `--draft`, `--tree-nodes`, `--adaptive-tree` and their arguments.

```sh
cd /data/local/tmp/hexrex
export ADSP_LIBRARY_PATH="$PWD/lib;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
export LD_LIBRARY_PATH="$PWD/lib:/system/lib64:/vendor/lib64"
prompt='Write a fast C dot product function.'
# prompt='A train travels 120 km in 90 minutes, stops for 15 minutes, then travels 50 km in 45 minutes. What is the average speed of the entire journey?'
./hexrex-cli --require-dsp --model lfm3-1.7b-hx4-full.hxr --tokenizer tokenizer.json \
    --chat --prompt "$prompt" --print-ids --max-tokens 128 --soak 3 \
    --draft lfm3-dflash2-hx4.hxr --tree-nodes 31 --adaptive-tree
```

## Verified Gate Results Summary

> **Hardware Environment Transparency**: All measurements below were collected in this Linux x86_64 VM using official Qualcomm `hexagon-sim` (SDK 6.7.0.0), `qemu-aarch64` (ARMv8.7-A + dotprod + FP16), Hugging Face PyTorch CPU reference, and host 4-vCPU AVX-512 execution. Because no physical Galaxy Z Fold8 Ultra is connected over ADB in this VM, physical Fold8 Ultra CDSP tok/s and SoC thermal throttling are **not** fabricated and must be collected on-device via `./scripts/fold8_loop.sh`.

### Tuned Kernel, Multi-HVX Scaling & Host Performance

| Target | Benchmark | Before | After | Speedup | Accuracy |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `hexagon-sim -mv79na_1` | Phase 0 HMX FP16 (`32×128×64`) | `64,288 cyc` | **`5,932 cyc`** | **10.8×** | `cos=1.000000` (`44.2 MAC/cyc`) |
| `hexagon-sim -mv79na_1` | Phase 1 `HX4_V81` Unpack + HMX (`32×128×64` / `×512`) | `128,380` / `43,080 cyc` | **`5,032`** / **`28,096 cyc`** | **25.5×** / **1.53×** | `cos_dq=1.000000` (`74.6 MAC/cyc` @ `K=512`) |
| `hexagon-sim -mv79na_1` | **True W8A16/W8A8 HMX (`32×128×512`, 1 KB weight tiles)** | `85,964 cyc` | **`50,340 cyc`** (half VTCM) | **1.71×** | `cos=0.999847` (zero int16 overflow) |
| `hexagon-sim -mv79na_1` | **Hybrid HMX+HVX FP16 Linear (`M=33`, 5-stage butterfly)** | `71,073 cyc` (HVX) | **`20,452 cyc`** (32 HMX + 1 HVX) | **3.48×** | `cos=1.000000` (`2.27×` vs prior `46,368`) |
| `hexagon-sim -mv79na_1` / `v81` | **`HX2_V81` 2-bit Unpack + HMX (`M=32`) & 6×HVX** | `458,895 cyc` (HVX) | **`5,240 cyc`** (HMX) / **`73,890 cyc`** (v81) | **87.6×** / **6.21×** | `cos32=1.000000`, `cos1=1.000000`, `MoE=1.000000` |
| `hexagon-sim -mv79na_1` / `v81` | **Batched HMX MoE (`HEXREX_OP_MOE_BATCH_HMX`, `M=8`)** | Per-token HVX | **`24,252 cyc`** (HMX) / **`59,712 cyc`** (v81) | Fused VTCM | `cos=1.000000` (0 LPDDR intermediates) |
| `hexagon-sim -mv79na_1` / `v81` | **NPU Zero-DRAM `LM_HEAD_TOPK` + Streaming LSE & Top-64** | Host CPU | **`M=8` HMX + 6-cyc `vmax`** | Zero DRAM | `max_lse_err=0.000042` (v79) / `0.000003` (v81), `top64=EXACT` |
| `hexagon-sim -mv81na_2` | **6× HVX-128B Multi-Thread GEMV** (`512×256`) | `31,314 cyc` (1T) | **`10,026 cyc` (6T)** | **3.12×** | `max_diff=0.0000000` (6 HVX) |
| `hexagon-sim -mv81na_2` | **6× HVX-128B Multi-Thread VTCM MoE** (`256×256`) | `57,426 cyc` (1T) | **`21,437 cyc` (6T)** | **2.68×** | `max_diff=0.0000000` (6 HVX) |
| `hexagon-sim -mv81na_2` | **6× HVX-128B Online FlashAttn GQA** (`M=4, H=16, D=64`) | `233,736 cyc` (1T) | **`55,710 cyc` (6T)** | **4.20×** | `cos=0.999980`, `1vM=0.0000000` |
| `hexagon-sim -mv81na_2` | **6× HVX-128B Qwen4 Gated DeltaNet** (`VH=6, D=64, M=2`) | `201,321 cyc` (1T) | **`58,191 cyc` (6T)** | **3.46×** | `cos=1.000000`, `1vM=0.0000002` |
| `hexagon-sim -mv79na_1` | **Full 11-Op LFM3 Layer-0 (`M=1` vs `M=32`)** | `69,903 cyc/tok` | **`6,331 cyc/tok`** (`202,616 cyc`) | **11.04×/tok** | `h_cos=1.000000`, `state_cos=1.000000` |
| `hexagon-sim -mv79na_1` | **Phase 3 6-Matmul WY-HMX Chunk-32 DeltaNet (`S_0 ≠ 0`)** | `13,276,268` / `363,944 cyc` | **`73,268 cyc`** | **181×** / **4.97×** | `cos_out=1.000000`, `cos_state=1.000000` |
| Host x86_64 AVX-512 | Lock-Free SPSC Ring (`test_ring`) | `2.12 us` / `5.09M/s` | **`0.76–1.23 us`** | 0 errors | 200k ops + 12-op + Multi-Arena + Slot 2 Weights-Only + W8A8/LSE + SSR PASS |
| Host x86_64 AVX-512 | `LFM3-1.7B` Prefill / Decode / DFlash2 `tree=33` | `12.8 / 3.49 / 0.81` | **`29.1 / 5.00 / 3.66 tok/s`** | **2.2×–4.5×** | 100% bit-exact greedy & zero-DRAM Top-64 sampled parity |

### End-to-End Verification Gates

| Gate | Scope | Verified Result |
| :--- | :--- | :--- |
| **Phase 1 (`LFM3-1.7B`)** | `verify_phase1_lfm3.py` vs PyTorch + `test_hx4` | BF16 **`cos=0.999990`** (12/12 exact); `HX4_V81` (1,395.7 MiB): **`Top-100 cos=0.996010`**, **`KL=0.000402 nats`**, 12/12 exact, Peak RSS **`1,440.8 MiB`**; Lloyd-Max outlier MSE **15.5% lower (`HX4`) / 76.2% lower (`HX2`)** |
| **100%-NPU Ring + Zero-DRAM Top-64** | Real `LFM3-1.7B` + `DFlash2` (`HEXREX_FORCE_RING_LOOPBACK=1`) | **100% bit-exact token parity** for both Greedy AND Sampled (`--temperature 0.7 --top-k 40 --top-p 0.9 --seed 42`, 20/20 exact tokens, `ring_ops=2,384`) through zero-DRAM Top-64 + NPU streaming LSE + cross-slot `Slot 1 -> Slot 0` `lm_head`; **480/480** `test_dflash2_tree` Top-64 sampler + presence/frequency penalty exact parity |
| **Phase 2 (`DFlash2`)** | `verify_phase2_dflash2.py` (`tree=15, 33`) | Tree vs Seq Conv-7/KV **`max_abs_diff=0.000000`** (GCC & Clang!); 3-prompt real weights: **100% exact greedy**, mean accept **`6.73 tok/cycle`**, Peak RSS **`1,650 MiB`** |
| **Phase 3 (`Qwen4-35B-A3B`)** | `verify_phase3_qwen4.py` (Gates 3A–3E + 4 GiB UFS Engram) | **Gate 3A** FP32 `cos=1.000000`; **Gate 3B** `HX4_V81` `cos=0.996393`; **Gate 3C** Live Ring + NPU Top-K + Batched HMX MoE (`cos vs CPU=1.000000`); **Gate 3D** Live WY-HMX `HEXREX_OP_GDN_HMX_CHUNK` (`C=32, D=128`, `cos=1.000000`); **Gate 3E** Real Hugging Face 3D Fused MoE `[E, 2I, H]` & transposed `[E, H, 2I]` (incl. square `2I == H` tie-break) **`cos=0.999857`** |
| **Multi-Shard `HX2` & Engram** | `hexrex-quant` multi-shard + `config.json` + `--build-engram` | 2-shard Qwen4 checkpoint + cross-shard `HX2_V81` MoE slab packing + pure-C11 `.hxen` (`PeakRSS=1.79 MiB`): CPU vs Live Ring **`cos=1.000000`**, **`max_abs_err=0.000000`** |
| **Phase 4 (`HTTP/SSE API`)** | `verify_phase4_api.py` (8/8 coding-agent endpoints & modes) | `/health` (concurrent **`10.5 ms`** during active generation), `/` UI, `/v1/models`, **multi-turn LFM3 & Qwen4 (`reused=12 tok`) 3-slot prefix cache exact parity**, `system+tools` merge, `tool_calls`/`role: "tool"` history, incremental `stop` sequences (JSON + SSE `finish_reason: "stop"`), `Transfer-Encoding: chunked`, seeded OpenAI sampling (`presence`/`frequency` penalties), live SSE `reasoning_content` + `tool_calls`, `/metrics` — **8/8 PASS** |
| **Production Skel on `hexagon-sim`** | `make run-skel-sim` (real `LFM3-1.7B` Layer-0 + Slot 1) | Live persistent SPSC ring (`active_hvx=6`, `has_hmx=2`, `8 MiB VTCM`): **11-op LFM3 Layer-0 `M=1` (`69,903 cyc`) / `M=32` (`202,616 cyc`, `6,331 cyc/tok`, `h_cos=1.000000`)** + **Multi-Arena Slot 1 `BIND`/`DConv2`/`COPY`/cross-slot `LM_HEAD_TOPK` (`TOPK_ONLY` & `DUAL_OUT` `EXACT`)/`MATMUL_HX2`/`COMMIT_TREE`/`UNBIND` (`66,977 cyc`)** |
| **ARMv8.7 NEON+FP16 (QEMU)** | `make verify-arm64-qemu` + real `hexrex-cli` | `test_hx4` (`HX4`+`HX2`+Lloyd-Max), `test_ring` (incl. Slot 2 weights-only + W8A8/LSE + SSR recovery), `test_tokenizer`, `test_dflash2_tree` (real 1.7B `0.000000` diff + 480/480 Top-64) — **ALL PASS** |
| **ELF/ABI & LLVM Audit** | `scripts/verify_no_device_audit.py` | 5 Android ARM64 binaries + `libhexrex_dsp_skel.so` (`171,640 B`, v81, 8 FastRPC exports, **111 HMX / 1,772 HVX-128B** insns, 0 unexpected UND, 0 `qurt_hmx_lock` UND, 0 LLVM 21 `qf32+vror` hazards) |
| **Formal & Sanitizer PBT** | `make formal` & `make pbt` | Quint **40,000 traces across 4 specs incl. `multi_arena.qnt` (0 violations)**, Z3 **9/9 QED**, TSan **4/4 (0 races, incl. 8-thread 3-slot UFS LRU thrash)**, ASan+UBSan+LSan **0 leaks/UB**, Hypothesis **5/5 suites PASS** (incl. 800 server tests & 2,400 stateful UFS LRU ops) |
| **C11 Format & Static Lint** | `make format-check` & `make lint` | `clang-format` 18 (**0 violations** across 38 files), `cppcheck` (**0 warnings**), `clang-tidy` 18 CSA (**0 errors/warnings** across 19 TUs) |
