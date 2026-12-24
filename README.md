# <img src="docs/brand/hexrex-readme.png" width="320" alt="HEXREX">

Hexrex runs **LFM3-1.7B on the Hexagon v81 NPU** of a Galaxy Z Fold8 Ultra. Chat offline in the [native Android app](android/README.md) or connect over USB and open the chat page in a browser on your computer. The model and tokenizer run on the phone.

The engine is written in C11. Android talks directly to the compute DSP through FastRPC. The DSP runs HMX matrix kernels and HVX vector kernels under QuRT. The device path uses an unsigned protection domain on an unrooted phone. It requires neither QNN nor llama.cpp.

[Run on a Fold8](#run-on-a-fold8) · [Chat API](#chat-api) · [Performance](#performance) · [Development](#development)

## Run on a Fold8

Tested on an SM-F976Q with Snapdragon 8 Elite Gen 5 (SM8850), Android 17 and 12 GB RAM. The repository ships the [v81 DSP library and five Android ARM64 executables](prebuilt/fold8-v81). You can run them without installing the Android NDK or Hexagon SDK.

1. Install ADB and enable USB debugging. For the first model download, have Python 3 with `huggingface_hub`, Make and a host C compiler available.
2. Connect the Fold8 and approve debugging on the phone. Check that the intended device appears as `device`.
3. Probe the hardware before downloading weights.

```sh
adb devices -l
./fold8.sh probe
```

Look for `DSP Arch: 0x81`, `HMX Active: YES`, 8 MiB VTCM, unsigned PD and a successful turbo vote. Check the FP16 and HX4 cosine results. If the probe fails, inspect [the troubleshooting steps](#troubleshooting) before continuing.

### Chat on the phone

The [Android app](android/README.md) includes the inference engine and works without a computer after installation. Open **Hexrex**, wait for the green NPU indicator and send a message. Tap the speed below a reply for the answer body, final 32 tokens and slowest 32 tokens. The app saves conversations and drafts on the device. Building the APK requires the Android and Hexagon development tools.

### First browser chat

```sh
export HEXREX_MODEL_DIR="$PWD/build/fold8_models"
uv run --with huggingface_hub ./fold8.sh --fast --adaptive-tree --download
```

If your Python environment already has `huggingface_hub`, run the command starting at `./fold8.sh`. The runner fetches [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) and [DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2), quantizes the weights, deploys them to `/data/local/tmp/hexrex`, runs the benchmarks and forwards the server port.

Open **[127.0.0.1:8080](http://127.0.0.1:8080/)** when the server is listening. Enter inserts a newline. Use **⌘ Enter** or **Ctrl Enter** to send. The square button stops generation. The page shows a live decode estimate, then records measured prefill and decode rates for each answer. The generation total includes reasoning tokens. The answer line also shows the body rate, the last 32 tokens and the slowest 32-token window when available. The browser holds the conversation until you start a new one or reload.

### Start again with weights already on the phone

This skips quantization and benchmarks. The direct subcommand takes paths on Android.

```sh
root=/data/local/tmp/hexrex
./fold8.sh server \
  --model "$root/lfm3-1.7b-hx4-full.hxr" \
  --draft "$root/lfm3-dflash2-hx4.hxr" \
  --tokenizer "$root/tokenizer.json" \
  --adaptive-tree --tree-nodes 31
```

For the experimental Japanese greedy path, add `--ja-draft` after the other server arguments. See [measuring complete Japanese replies](docs/FOLD8_PERFORMANCE.md#measuring-complete-japanese-replies) for the sequential comparison and the 300 tok/s goal.

Use Ctrl+C to stop the foreground runner. The server listens on device loopback and has no authentication. Keep the ADB connection active while using it from the computer.

### Context and memory

The LFM3 server defaults to **262,144 tokens total**. This includes ChatML formatting, prior messages, new input, reasoning and the answer. The default output setting uses the remaining space. EOS can end the answer sooner. A prompt filling the entire context returns HTTP 400. The HTTP request limit is 4 MiB.

Up to 24,576 positions fit in the resident LFM3 KV cache. With a draft loaded, DFlash2 can accelerate generation here. For larger prompts or continuations, the server uses sequential LFM3 and reuses the same DSP memory for one attention layer at a time. Absolute positions are preserved. Six full-attention layers can use about 3 GiB of temporary storage in total. Five sliding layers keep their latest 256 positions. The file is unlinked on creation and released when the request finishes.

Long requests can be much slower. The server pauses on Android thermal status 3 or higher and resumes after cooling. The page shows input progress and cooling waits. Use `--max-seq` to set a smaller context or choose a smaller output budget in the page. The benchmark CLI has separate token settings.

**Validation scope.** On the Fold8, a 2,214-token input completed and a 262,143-token prompt was accepted and then cancelled. With synthetic KV history, the DSP computed the last position and rejected the next position. We also compared paged and resident output with a reduced resident limit. A 24,597-token prefill was stopped during a thermal pause. A full 262,144-token conversation remains unverified.

## Chat API

```sh
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm3-1.7b-hx4","messages":[{"role":"user","content":"日本語で短く自己紹介してください。"}],"temperature":0}'
```

| Route | What to inspect |
| --- | --- |
| `GET /health` | Check `cdsp`, `draft_cdsp`, `arch`, `dflash2`, `tree_nodes`, `adaptive_tree`, `max_seq` and `resident_seq`. |
| `GET /v1/models` | The model ID accepted by local clients. |
| `POST /v1/chat/completions` | JSON with usage and `hexrex_metrics`. Set `stream: true` for server-sent events with separate reasoning and answer deltas. |
| `POST /v1/chat/completions?metrics=1` | Streaming clients receive `hexrex_prefill`, `hexrex_progress` and final `hexrex_metrics`. JSON clients also receive `hexrex_token_ids` for verification (excluding EOS). |
| `GET /metrics` | Last completed request rates, cumulative counts, prefix reuse, RSS and temperature. |

Clients send the conversation in `messages` each turn. The worker serializes inference and can reuse exact prefixes. Prefill throughput counts freshly processed tokens. Decode timing starts after the first token, so a one-token answer has no measured decode rate.

## Performance

Run a standalone target, a three-run greedy soak and a sampled request without leaving the server running.

```sh
./fold8.sh --download --bench-only
./fold8.sh --fast --adaptive-tree --download --bench-only
```

For the experimental [calibrated W4A8 target and SpecForge benchmark](docs/W4A8.md), run `./fold8.sh --w4a8 --download --serve-only`. This configuration uses native four-bit weights and eight-bit activations for the LFM3 backbone. The tied head and draft keep HX4.

The standard HX4 target keeps embeddings, K/V and convolution outputs in FP16 and defaults to 33 draft nodes. `--fast` quantizes these weights too and writes a separate `-full.hxr` file. This can change the answer. Fast mode defaults to 15 nodes. `--adaptive-tree` adjusts the node count each cycle with a cap of 31.

The following single-stream measurements used full HX4 and adaptive greedy DFlash2 on the Fold8. The earlier CLI runs used revision `edb36ad`. The release check used the bundled binaries from `bd0e151`. They measured generated tokens, including reasoning.

| Workload | Generated tokens | Runs | Decode tok/s |
| --- | ---: | ---: | ---: |
| C dot product, release check | 128 | 3 | 264.97 |
| C dot product, earlier initial reasoning | 128 | 6 | 256.19 |
| Same C request, longer output | 512 | 1 | 132.82 |
| Train journey arithmetic | 128 | 6 | 288.39 |
| Japanese self-introduction in the chat UI | 289 | 1 | 58.51 |

The C prompt was used to tune proposal and pruning rules. Its first 128 tokens are all reasoning. The three release runs measured 265.28, 265.75 and 263.87 tok/s at Android thermal status 1. All 128 greedy IDs matched the standalone target with the same weights. The Japanese row is a separate interactive observation. Prompt, output length, cache reuse and temperature all affect throughput. See [prompts, verification cycles, repeat runs and kernel notes](docs/FOLD8_PERFORMANCE.md) for the CLI comparisons.

## Troubleshooting

- **No device or unauthorized** — Check the USB connection and approve the debugging prompt. Use `adb devices -l` again.
- **Host Loopback or inactive HMX** — Save the dated report referenced by `build/fold8_latest.log`. The probe requires the DSP and captures diagnostics on failure. For additional details run the command below.
- **Missing weights** — Set `HEXREX_MODEL_DIR` to a directory with the selected target, `lfm3-dflash2-hx4.hxr` and `tokenizer.json`, or rerun with `--download`. The runner also checks existing device files.
- **Empty answer** — Check `finish_reason` and `reasoning_content`. A small output budget can run out during reasoning.
- **Connection lost** — Check `adb forward --list` and `adb shell pidof hexrex-server`. Restore a missing forward with `adb forward tcp:8080 tcp:8080`. Restart the server if its process exited.

```sh
adb logcat -d -t 500 | grep -iE 'fastrpc|adsprpc|cdsp|rpcmem|avc|hexrex|qurt'
```

## Development

| Path | Purpose |
| --- | --- |
| [host](host) | Checkpoint conversion, tokenization, LFM3, DFlash2, the HTTP server and experimental Qwen4 / UFS support |
| [dsp](dsp) | FastRPC skeleton, QuRT workers, HMX and HVX kernels |
| [include](include) and [idl](idl) | Shared layouts, command ABI, ring buffer and FastRPC interface |
| [tests](tests) and [formal](formal) | C tests, sanitizer and property tests, Quint models and Z3 checks |

```sh
make -j4 test-parallel
make format-check
```

Linux CI also runs `make lint`, `make pbt` and `make formal`. For a source build, configure `HEXAGON_SDK_ROOT`, `ANDROID_NDK_HOME` and the matching `ANDROID_CC`, then run `make android-all`. The simulator targets are `make run-sim` and `make run-skel-sim`. See [AGENTS.md](AGENTS.md) for device comparisons and [HX4_V81](docs/HX4_V81_FORMAT.md) for the weight layout.
