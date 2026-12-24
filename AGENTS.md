# Working on Hexrex

Hexrex runs C11 inference on an Android host and a Hexagon v81 compute DSP. The primary device is the Galaxy Z Fold8 Ultra. Optimize for the actual phone. Keep a reproducible path from the checkout to the binaries that ran.

## Find the right code

- Start at `fold8.sh` and `scripts/fold8_loop.sh` for model selection, deployment, benchmarking and server arguments.
- The Android host owns tokenization, scheduling, sampling and HTTP. Follow `host/hexrex_server.c` into `host/hexrex_lfm3.c` and `host/hexrex_dflash2.c`. The chat page is embedded in `include/hexrex_chat_ui.h`.
- The [native Fold8 app](android/README.md) uses `android/src/Chat.java` and a bound `:engine` service. Its JNI entry point in `android/entry.c` runs the same server over a private Unix socket. Rebuild the APK after changing the server or the bundled DSP. The ADB runner and the app load separate copies.
- The FastRPC boundary spans `host/hexrex_fastrpc.c`, `include/hexrex_ring.h`, `include/hexrex_dsp_abi.h`, `idl/` and `dsp/hexrex_skel.c`. Check both sides of any command, offset or flag change.
- DSP kernels live in `dsp/hexrex_hmx_kernels.c` and the v81 headers. Read [the HX4 layout](docs/HX4_V81_FORMAT.md) before changing quantization. Read [the Fold8 measurements](docs/FOLD8_PERFORMANCE.md) before repeating tuning experiments.

## Preserve correctness

- Compare greedy token IDs to sequential LFM3 with identical weights, tokenizer, ChatML, prompt and token budget. Compare the full generated sequence for each run. The runner's prefix check alone covers only part of this.
- The draft can propose or prune candidates. The target chooses the committed greedy tokens. Keep the sampled path separate and test it with fixed settings.
- Treat ARM and DSP caches as non-coherent. Identify the writer, flush its dirty range and invalidate the reader's range. Check reset, tree commit, rollback, cancellation and the next request. Prefix snapshots refer to in-place KV rows.
- Keep offsets and file sizes 64-bit. Observe the 2,800 MiB DMA-BUF budget in `include/hexrex_types.h`. The LFM3 context includes serialized history, input and output. Test both sides of the resident limit when changing KV handling.
- In the UI, count generated token IDs. A UTF-8 character can span several tokens and SSE may combine tokens. Keep response metrics tied to the request and render model output as untrusted text.

## Run checks that cover the change

From the repository root, use `make -j4 test-parallel` and `git diff --check`. Run `make format-check` with clang-format 18 for C changes. Linux CI also runs `make lint`, `make pbt` and `make formal`. A missing model may skip live tests. Look for `[SKIP]` in the output.

With local weights, pass the actual model to the tree test. The API suite expects the standard HX4 model, DFlash2 and the original tokenizer under the specified directory.

```sh
build/host/test_dflash2_tree build/fold8_models/hxr/lfm3-1.7b-hx4-full.hxr
HEXREX_MODEL_DIR="$PWD/build/fold8_models" uv run --with numpy python scripts/verify_phase4_api.py
```

For a device run, verify the ADB target first. Stop if the intended device is missing or unauthorized. Avoid running a benchmark alongside a live inference server.

```sh
adb devices -l
./fold8.sh probe
./fold8.sh --fast --adaptive-tree --bench-only
```

Check DSP arch `0x81`, HMX active, the model rings, real output and token IDs. Host Loopback and simulator results are separate evidence. Keep the dated report under `build/` before another run moves `build/fold8_latest.log`. On failure retain the original output and relevant FastRPC logcat lines. Let the device cool at Android thermal status 3 or higher.

For API changes, exercise JSON, streaming, a Japanese prompt, cancellation and a follow-up. To force KV paging cheaply, start the server with `--max-seq 704 --resident-seq 64` and compare with `--max-seq 704` on the same inputs. Include a prompt longer than 256 tokens and a response crossing the boundary.

For the native app, run both [device checks](android/README.md#device-checks) and restore the normal APK. For the 300 tok/s Japanese decode goal, use [complete replies](docs/FOLD8_PERFORMANCE.md#measuring-complete-japanese-replies) and check the answer body, tail and slowest window. Report a limited run as a subset.

## Report and ship

- Record the commit, device, model variant, prompt, output length, tree setting, run count, thermal state and token agreement. Separate prefill from decode. Report timing across repeated runs and disclose any prompt used for tuning.
- A source edit does not update the shipped Fold8 binaries. Rebuild affected ARM64 and DSP targets before device verification. Check the extracted archive against `prebuilt/fold8-v81/SHA256SUMS.txt` when publishing it. The launcher can reuse an older local build with `--no-build`.
- Keep checkpoints, device logs, private prompts, SDKs and local paths out of commits. Keep the server on loopback unless a different binding is requested.
