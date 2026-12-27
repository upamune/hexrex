# Hexrex

[Open the Hexrex project site](https://upamune.github.io/hexrex-site/)

Hexrex runs LFM3-1.7B on the Hexagon v81 NPU of a Galaxy Z Fold8 Ultra. The phone handles the model, tokenizer and chat API. This repository contains the static website and benchmark notes. The engine, Android app and model files are separate. The site runs no inference.

## Device measurements

We ran one two-turn Japanese conversation and one separate document question on an unrooted Galaxy Z Fold8 Ultra (SM-F976Q, Snapdragon 8 Elite Gen 5, Android 17). Each request ran once per configuration. The figures below come from the grouped draft and causal prefill configuration.

| Request | Generated tokens | Answer tokens | Decode tok/s | Answer tok/s | Slowest 32 tok/s | Cooling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weekend ideas at home | 1,393 | 245 | 106.41 | 210.86 | 110.28 | 0 s |
| Free activity, follow-up | 2,067 | 632 | 50.44 | 72.06 | 42.38 | 17.02 s |
| Documentation question | 2,070 | 66 | 66.36 | 58.09 | 44.63 | 0 s |

- **First turn** asked for three ways to unwind at home over the weekend. The follow-up asked for one free option and instructions. Android thermal status was 1 at the start of the first turn and 2 at the start of the follow-up.
- **Document question** asked where to tap to inspect generation speed. The 4,694-token input included the engine README and part of its W4A8 guide. Android thermal status started at 1.
- **Decoding** used an experimental W4A8 target, DFlash2, an adaptive tree of up to 31 draft nodes and a Japanese draft vocabulary. All 5,530 generated token IDs matched sequential greedy decoding with the same W4A8 weights through the end of each reply.
- **Decode** includes reasoning after the first token. **Answer** measures the visible reply. **Slowest 32** measures the slowest sliding window of 32 answer tokens. Timings include cooling pauses. These individual measurements depend on the prompt and thermal state.

## Simulator measurements

The interactive chart compares cycle counts for individual kernels on the Hexagon v81 simulator with SDK 6.7. Each speedup divides the single-worker count by the six-worker count.

| Kernel | One HVX worker | Six HVX workers |
| --- | ---: | ---: |
| GEMV | 31,314 | 10,026 |
| Mixture of experts | 57,429 | 21,440 |
| Grouped query attention | 233,736 | 55,710 |
| Gated DeltaNet | 201,171 | 58,101 |

## Website

GitHub Pages serves [docs/](docs/) from the main branch at the project path `/hexrex-site/`. For a local preview, run `node preview.mjs` from the repository root and open [localhost:3000/hexrex-site/](http://127.0.0.1:3000/hexrex-site/). The site uses only local assets. The chip illustration is a concept rendering.

[MIT license](LICENSE) for the original site code and documentation. [Third-party notices](docs/assets/licenses.txt) cover the Geist fonts and Phosphor icons.
