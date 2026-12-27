# <img src="docs/brand/hexrex-readme.png" width="320" alt="HEXREX">

Hexrex runs **LFM3-1.7B on the Hexagon v81 NPU** of a Galaxy Z Fold8 Ultra. Chat offline in the [Android app](android/README.md) or connect a browser or API client over USB. The phone handles tokenization and inference.

[Run on a Fold8](#run-on-a-fold8) · [Device results](#performance) · [Chat API](#chat-api) · [Build from source](#development) · [Website](https://upamune.github.io/hexrex/) · [License](#license)

## Run on a Fold8

Tested on an unrooted SM-F976Q with Snapdragon 8 Elite Gen 5 (SM8850), Android 17 and 12 GB RAM. Firmware determines whether Hexagon accepts unsigned DSP code. Check the probe before downloading weights.

### 1. Build the engine and check the NPU

Build on Linux x86-64 with the [Hexagon SDK](https://www.qualcomm.com/developer/software/hexagon-npu-sdk) 6.7.0.0, Hexagon Tools 21.0.04 and Android NDK r28c. Set `HEXAGON_SDK_ROOT` and `ANDROID_NDK_HOME` to the respective installation directories. From the repository root, run

```sh
make android-all
```

This produces the v81 DSP library in `build/hexagon/` and five ARM64 programs in `build/android/`. For a separate ADB host, copy both directories into the same paths in its checkout and pass `--no-build` to the launcher. The repository distributes source only.

Connect the Fold8 over USB, enable USB debugging and approve the computer. Check that only the intended device is listed as `device`.

```sh
adb devices -l
./fold8.sh probe
```

Look for `DSP Arch: 0x81`, `HMX Active: YES`, 8 MiB VTCM, unsigned PD and a successful turbo vote. Check the FP16 and HX4 cosine results. See [Troubleshooting](#troubleshooting) if the probe fails.

### 2. Start a browser chat

For the first run, install [uv](https://docs.astral.sh/uv/), Make and a host C compiler. The launcher downloads [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) and [DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2), quantizes them on the host, copies the files to the phone and forwards port 8080. `--serve-only` skips benchmark warm-up.

```sh
export HEXREX_MODEL_DIR="$PWD/build/fold8_models"
uv run --with huggingface_hub ./fold8.sh --fast --adaptive-tree --download --serve-only
```

Open **[127.0.0.1:8080](http://127.0.0.1:8080/)**. Press **⌘ Enter** or **Ctrl Enter** to send. Enter inserts a newline. The square button stops generation. Reloading clears the conversation. The server listens on device loopback and has no authentication. Keep USB connected and press Ctrl+C to stop the runner.

### 3. Optional Android app

Follow the [build and install guide](android/README.md#build-and-install) to provision the native app with the same models. Stop the browser chat runner first. The app binds its own engine, requires no Internet permission and saves chats and drafts locally. Wait for the green **NPU** indicator. Tap the rate under a reply to inspect the visible answer, final 32 tokens, slowest 32-token window and cooling time.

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

### Context and memory

The LFM3 server defaults to **262,144 tokens total**. This includes ChatML formatting, prior messages, new input, reasoning and the answer. The default output setting uses the remaining space. EOS can end the answer sooner. A prompt filling the entire context returns HTTP 400. The HTTP request limit is 4 MiB.

Up to 24,576 positions fit in the resident LFM3 KV cache. With a draft loaded, DFlash2 can accelerate generation here. For larger prompts or continuations, the server uses sequential LFM3 and reuses the same DSP memory for one attention layer at a time. Absolute positions are preserved. Six full-attention layers can use about 3 GiB of temporary storage in total. Five sliding layers keep their latest 256 positions. The file is unlinked on creation and released when the request finishes.

Long requests can be much slower. By default Hexrex pauses at Android thermal status 3 or higher and resumes after cooling. The native app lets you change this setting by tapping **Hexrex**. The page shows input progress and cooling waits. Use `--max-seq` to set a smaller context or choose a smaller output budget in the page. The benchmark CLI has separate token settings.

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

### Japanese chat on the Fold8

The [experimental W4A8 target](docs/W4A8.md) uses four-bit weights and eight-bit activations for the LFM3 backbone. The tied head and draft keep HX4. To start the W4A8 server, replace `--fast` with `--w4a8` and add `--ja-draft` in the browser chat command above.

The [W4A8 device run](docs/FOLD8_PERFORMANCE.md#longer-dflash2-context-and-causal-prefill-on-v81) used an adaptive tree capped at 31 nodes and the Japanese draft vocabulary. Each row is **one run**. The follow-up began at Android thermal status 2 and includes 17.02 seconds of cooling. The document question was a separate test with a 4,694-token prompt.

| Request | Generated / visible tokens | Decode tok/s | Visible answer tok/s | Slowest 32 tok/s | Cooling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weekend ideas at home | 1,393 / 245 | 106.41 | 210.86 | 110.28 | 0 s |
| Follow-up asking for a free activity | 2,067 / 632 | 50.44 | 72.06 | 42.38 | 17.02 s |
| Question about the documentation | 2,070 / 66 | 66.36 | 58.09 | 44.63 | 0 s |

Decode includes reasoning after the first token. The visible answer covers only the text shown to the user. All 5,530 generated token IDs matched sequential greedy decoding with the same W4A8 weights through end of sequence. These three requests do not establish sustained throughput.

### HX4 benchmarks

Stop any running chat session first. Run a standalone target, a three-run greedy soak and a sampled request without leaving the server running.

```sh
export HEXREX_MODEL_DIR="$PWD/build/fold8_models"
uv run --with huggingface_hub ./fold8.sh --download --bench-only
uv run --with huggingface_hub ./fold8.sh --fast --adaptive-tree --download --bench-only
```

The standard HX4 target keeps embeddings, K/V and convolution outputs in FP16 and defaults to 33 draft nodes. `--fast` quantizes these weights too and writes a separate `-full.hxr` file. This can change the answer. Fast mode defaults to 15 nodes. `--adaptive-tree` adjusts the node count each cycle with a cap of 31.

The following single-stream measurements used full HX4 and adaptive greedy DFlash2 on the Fold8. The earlier CLI runs used revision `2e094e3`. The release check used binaries built from `64b410d`. They measured generated tokens, including reasoning.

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

The C11 host talks directly to the compute DSP through FastRPC. QuRT runs HMX matrix kernels and HVX vector kernels. The device path works without QNN or llama.cpp. LFM3 checks the tokens proposed by DFlash2 before committing them.

| Path | Purpose |
| --- | --- |
| [host](host) | Checkpoint conversion, tokenization, LFM3, DFlash2, the HTTP server and experimental Qwen4 / UFS support |
| [dsp](dsp) | FastRPC skeleton, QuRT workers, HMX and HVX kernels |
| [include](include) and [idl](idl) | Shared layouts, command ABI, ring buffer and FastRPC interface |
| [android](android/README.md) | Native offline chat app and model installer |
| [website](website/README.md) | GitHub Pages site, preview and benchmark sources |
| [tests](tests) and [formal](formal) | C tests, sanitizer and property tests, Quint models and Z3 checks |

```sh
make -j4 test-parallel
make format-check
```

Linux CI also runs `make lint`, `make pbt` and `make formal`. For an Android and DSP build, set `HEXAGON_SDK_ROOT` (6.7.0.0), `ANDROID_NDK_HOME` (r28c) and `ANDROID_CC` (the matching ARM64 API 35 compiler), then run `make android-all`. The simulator targets are `make run-sim` and `make run-skel-sim`. See [AGENTS.md](AGENTS.md) for device comparisons and [HX4_V81](docs/HX4_V81_FORMAT.md) for the weight layout.

## License

The original Hexrex source code and documentation are available under the [MIT License](LICENSE), copyright © 2026 upamune.

- Model weights and tokenizers are separate downloads. See the [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) and [DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2) repositories for their terms.
- The [Hexagon SDK](https://www.qualcomm.com/developer/software/hexagon-npu-sdk), Android toolchains and any third-party components in compiled artifacts retain their own terms. The MIT license grants no additional rights to those components.
- The website includes [Geist fonts and Phosphor icons](website/public/assets/licenses.txt) under their respective licenses.
