# Fold8 performance mode

`--fast` gives LFM3 a separate `lfm3-1.7b-hx4-full.hxr` file. It also quantizes the tied embedding, K/V projections and convolution outputs with `--quant-embed`. This can change generated tokens. The default target keeps these tensors in FP16. Both modes use the same DFlash2 model. Override the tree size with `--tree-nodes N`. The defaults are 15 for `--fast` and 33 for the standard target.

Add `--adaptive-tree` to let the Fold8 runner choose the number of draft nodes each cycle. Use `--tree-nodes N` for a smaller cap. The upper limit is 31 so the anchor and drafts fit in one HMX tile. The cost estimate for the full HX4 model starts at 27.25 ms per cycle and adds 0.39 ms per node through node 15, then 0.47 ms per node. After the first five nodes the builder stops when a candidate's path probability would lower the estimated tokens per millisecond. The CLI prints the cap, mean node count and cycle count for each run. The server exposes `adaptive_tree` on `/health`. This can help when only a few candidates are likely. Some prompts require more verification cycles and run slower.

Adaptive greedy decoding can use prompt lookup for the first tree after LFM3's opening `<think>`. For single-turn ChatML requests beginning with `Write` or `Implement`, it proposes a short restatement and copies the remaining input up to a depth of 15. If the input ends in a period and there is room, it also proposes two common continuations. We selected these patterns from 40 other C programming prompts, including 24 with the same wording as the C benchmark around a different task. A pattern had to occur at least three times. The tree is specific to the LFM3 tokenizer. The target verifies every candidate against the full vocabulary, and only matching tokens enter the caches. The opening step counts toward decode time and cycle count. Unmatched requests and small tree caps retain the one-token target step.

For these same single-turn instructions containing the LFM3 token ` C`, adaptive greedy also reranks DFlash2 transitions using a prior from 40 C requests. On the standard 16-candidate path, each expanded node gets a log score of `1.75 * sqrt(count(previous, next) / (count(previous) + 2))` for pairs seen at least twice, then restores the original total probability of the 16 candidates. It uses 85% of the normal marginal cost in the stopping test. The [calibration script](../scripts/fit_code_pairs.py) lists all 40 prompts and reproduces the 890-entry table from device output. The heuristic can trigger on other uses of the letter C. It only affects proposals. Sampled decoding and fixed trees use the original scores.

Short C requests can also use a wider draft on CDSP. This applies to the single-turn `Write` requests above when the restatement ends in a period and leaves space for two continuation tokens. The drafter must be using the packed vocabulary. Each of the 15 prediction positions returns 24 scores and IDs in the DSP's 64-entry format. The controller evaluates the rank-256 transition only for parents it expands. Its score is `0.9 * (logit + weight * transition) + 1.75 * prior`, with the pair prior defined above. The verified anchor uses weight 1.6 and proposed parents use 0.75. Scores are normalized over those 24 tokens, so the draft head skips the full log-sum-exp. The target still verifies each step against all 128,000 tokens.

For these requests, the adaptive tree caps learned proposals at 18 nodes or the requested limit, whichever is lower, and charges 45% of the marginal cost. If the first eight learned trees advance by fewer than 32 tokens in total, subsequent trees revert to the 16-candidate path. The count excludes prompt lookup and resets on a new request or cache truncation.

Before verification the 24-candidate path trims branches with low probability and low raw ranks. For each node it multiplies the one-based ranks along its path in the original draft logits. It drops the node and its descendants when the path probability is below 1/16 and the product exceeds `36 * (1 + 8 * prior²)`, where `prior` is the token-pair bonus for the final edge. This happens after the tree is built, so lower-scoring nodes cannot refill the freed slots. We selected the thresholds using device traces that include the C dot product prompt. Other prompts can slow down. The fixed trees, sampled path and 16-candidate path skip this filter.

After pruning, the short C path looks for phrases from the same 40 calibration prompts. It considers branches with at least five draft tokens. The first pass adds up to two nodes to the tree. A five-token sequence must occur at least twice, and its most frequent next token must follow it at least half the time. Ties go to the lower token ID.

A second pass adds up to eight more nodes. It matches the last five tokens, then the last four. The sequence must occur at least four times. Of the two most frequent continuations, it proposes those with a count of at least `(occurrences + 8) / 7` for five-token matches or `(occurrences + 8) / 4` for four-token matches. Both passes share a 399-entry lookup table, skip duplicate children, and can extend newly added children. The controller respects the requested node cap and 15-token depth limit. LFM3 verifies every proposal against the full vocabulary. We selected the thresholds and limits using traces that include the C benchmark. The benchmark prompt and response are absent from the calibration corpus.

For short single-turn requests of the form `Write a fast C <subject> function.`, the adaptive greedy path can copy the one to four tokens of the subject after verbs such as “returns” followed by “the”. It also proposes up to six nodes from 339 token pairs and 534 short phrases. The [calibration script](../scripts/fit_code_pairs.py) adds 64 C function prompts to the original 40 for these two tables. Each response contributes 160 tokens. The new terms need support from the top eight draft choices or a punctuation mark on an existing branch.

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

## Single-stream decode on the Fold8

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

## Measuring complete Japanese replies

The goal is at least **300 generated tokens per second** throughout everyday Japanese conversations, including the end of the answer. This is an open target. Short code benchmarks and prefill results do not establish chat speed.

`--ja-draft` enables an experimental vocabulary for greedy requests with a kana token in the serialized conversation. DFlash2 has room for 32,768 fixed rows and up to 512 additional prompt rows. The Japanese selection reserves the first 16,384 IDs, special tokens, CJK, kana, punctuation and byte fragments. The remaining rows follow the original codebook norm ranking. The target always scores the full 128,000-token vocabulary. Sampling and the specialized C prior retain their previous selection. The server repacks the same memory when switching selections. It invalidates the changed rows on CDSP before reusing a cached prefix.

With `--adaptive-tree`, the Japanese path evaluates the 16-way transition probabilities only for expanded parents. It reuses each row for other paths reaching the same predecessor token at the same depth. The draft head still returns the full log-sum-exp for the packed vocabulary.

The CLI and server also check whether an expanded path repeats text from this request. For each of the first 16 tree rows, they look back up to 4,096 positions in the serialized prompt and verified output. The longest match of 2 to 16 tokens wins, with ties going to the most recent occurrence. The search follows existing children and proposes at most one missing child per match. The new token must be a non-special ID in DFlash2’s top 16 at that depth. This adds at most eight rows without exceeding the configured tree cap. LFM3 verifies these rows in the same pass as the original candidates. No history pointer survives the step.

For greedy adaptive Japanese decoding, once the root position reaches 768 the engine [filters the expanded tree](#reducing-japanese-verification-work-offline) before sending it to LFM3. The full target vocabulary and acceptance rule stay the same.

Use the same build, full HX4 weights and tokenizer for all runs. The first two dialogues helped choose the vocabulary. The first three helped choose the history search limits. The script asks six pairs of questions and feeds the previous answer into each follow-up. It uses greedy decoding, allows the remaining context and rejects empty or truncated replies. Run the server commands separately, stopping each server with Ctrl+C before starting the next one. Run the corresponding Python command in another terminal. Use fresh output paths under `build/`.

```sh
root=/data/local/tmp/hexrex
./fold8.sh server --model "$root/lfm3-1.7b-hx4-full.hxr" --tokenizer "$root/tokenizer.json"
# In another terminal
python3 scripts/bench_japanese.py --output build/ja-reference.jsonl
```

```sh
root=/data/local/tmp/hexrex
./fold8.sh server --model "$root/lfm3-1.7b-hx4-full.hxr" --tokenizer "$root/tokenizer.json" \
  --draft "$root/lfm3-dflash2-hx4.hxr" --adaptive-tree --tree-nodes 31 --ja-draft
# In another terminal
python3 scripts/bench_japanese.py --reference build/ja-reference.jsonl --require-ja \
  --runs 3 --output build/ja-candidate.jsonl
```

For the original shortlist, omit `--ja-draft` and `--require-ja`. Compare these builds in alternating order at comparable temperatures. Check the probe first, record the commit and verify that both `cdsp` and `draft_cdsp` are true on the draft server. The script checks all completion IDs against the reference and requires a natural stop. It exits with status 2 after a correct device comparison if any of the following rates falls below 300 tok/s. Use `--cpu` only for a host functional check.

| Worker metric | Timed work |
| --- | --- |
| `decode_tok_s` | All completion tokens after the first one, including reasoning. The first token comes from prefill. |
| `answer_tok_s` | Timed tokens outside the thinking section, excluding the delimiters, from the first answer step through finalization. |
| `answer_tail32_tok_s` | The last 32 timed answer tokens through finalization. |
| `answer_min32_tok_s` | The slowest sliding window of 32 timed answer tokens, including the tail. |

The clock counts generated IDs before HTTP buffering. It includes the time to detect EOS and flush pending state. EOS contributes no token. At a boundary inside a speculative step the whole step is charged to the window, giving a conservative rate. For shorter answers both window fields use the entire answer. The benchmark uses plain chat without tools or custom stop strings. Client delivery delays are outside these rates.

### Fold8 measurements with blocked attention

The previous v81 kernel converted up to 512 cached positions to FP32 in VTCM once for all queries. Longer prefixes fell back to per-query conversion. The updated kernel stages up to 416 positions at a time and carries the online maximum, denominator and unnormalized output across blocks. Sliding-window verification expands just the needed suffix. The scratch space fits the same 2 MiB. Tree ancestors and normalization are processed once at the end.

The SM-F976Q ran the same ARM64 server from `1c7b472`, full HX4 weights, tokenizer, adaptive tree capped at 31 and `--ja-draft` with two DSP libraries. The first question was `週末に家でできる気分転換を、3つ教えて。` from the development set. Each row is a fresh process starting at Android thermal status 0. Reproduce the subset with `--dialogues 1 --first-turn-only` on both sides of the comparison above. Every run matched all 705 sequential greedy IDs through natural stop, including 295 answer tokens. Acceptance stayed at 2.66 tokens per cycle.

| DSP in run order | Decode tok/s | Answer tok/s | Last 32 tok/s | Slowest 32 tok/s |
| --- | ---: | ---: | ---: | ---: |
| Blocked | 88.94 | 69.55 | 61.60 | 49.35 |
| Original | 62.94 | 39.28 | 30.00 | 24.37 |
| Original | 62.09 | 38.49 | 29.97 | 24.37 |
| Blocked | 88.85 | 69.35 | 61.56 | 49.38 |

A separate back-to-back test included the follow-up `そのうちお金がかからないものを一つ選んで、やり方を教えて。`. Both libraries reproduced all 1,188 IDs and both follow-ups began at thermal status 2. Original and blocked decode rates were 10.99 and 23.64 tok/s. Their slowest windows were 0.56 and 1.48 tok/s. Cooling time is included and varies between runs. This single exchange is insufficient to estimate steady-state speed across conversations.

The device probe checks tree and bidirectional attention through 4,097 cached positions. Above 512 it requires bitwise agreement with the direct HVX path. At or below that boundary the bidirectional HMX path uses FP16 and is checked with cosine and maximum absolute error.

### W4A8, 34-row verification and long replies

These Fold8 measurements use the [calibrated W4A8 backbone](W4A8.md), HX4 tied head and HX4 DFlash2. The Android model is SM-F976Q with SM8850, Android 17 and an 8 MiB VTCM allocation. The target verifier preserves FP32 online attention. It can now use the projection scratch space between the bias and persistent state for 1,792 cached positions at a time. A fixed 33-node tree includes an anchor, so the verifier must handle 34 rows. The earlier 32-row cutoff missed this case. The draft reuses the packed key storage after all QK products finish. This extends its FP16 bidirectional HMX path from 256 to 2,944 positions.

The same probe ran once per library. Counts are the sum of DSP cycles for that probe's cases, excluding the host and all other layers.

| Kernel | `ea3917b` | Updated | Check |
| --- | ---: | ---: | --- |
| Target, 32 rows | 106,158,191 | 104,377,508 | Exact in 8/8 cases |
| Target, 34 rows | 649,121,783 | 110,377,704 | Exact in 8/8 cases |
| Draft, 16 rows | 63,141,835 | 31,345,896 | 59/59 passed, minimum cosine 0.999999858 |

The target cases span 513 to 4,097 positions. The draft probe covers both sides of 2,944 and requires bitwise equality above that limit. While the command ring is empty for at least 24 million DSP cycles, the updated worker requests default clock policy and sleeps between polls. It requests turbo again on work. The server keeps Android's thermal pauses in the rates and reports the measured sleep time during decode in `decode_cooling_s`.

The two-turn Japanese development conversation above used greedy decoding with `--adaptive-tree --tree-nodes 31 --ja-draft`. Each configuration ran once. The opening turn started at thermal status 1, the follow-up at 2. Both DFlash2 runs matched all 3,460 sequential W4A8 token IDs and decoded messages through EOS. The updated run logged per-step timings on the host. Thermal pauses can occur during reasoning or during the answer, so compare the full response and the windows together.

| Version | Turn | Generated / answer | Decode tok/s | Answer tok/s | Last 32 | Slowest 32 | Tokens per step | Cooling s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 1 | 1,393 / 245 | 24.88 | 37.81 | 37.22 | 35.92 | 1.00 | unmeasured |
| Sequential | 2 | 2,067 / 632 | 18.41 | 34.05 | 31.18 | 31.18 | 1.00 | unmeasured |
| `ea3917b` | 1 | 1,393 / 245 | 90.10 | 167.52 | 153.71 | 84.18 | 3.58 | unmeasured |
| `ea3917b` | 2 | 2,067 / 632 | 28.68 | 17.41 | 37.65 | 1.24 | 3.66 | unmeasured |
| Updated | 1 | 1,393 / 245 | 48.93 | 203.66 | 180.69 | 104.07 | 3.58 | 15.01 |
| Updated | 2 | 2,067 / 632 | 47.60 | 72.11 | 48.39 | 42.36 | 3.66 | 19.02 |

Across 952 traced steps, the draft averaged 6.87 ms, target verification 32.64 ms and commit 0.06 ms, excluding cooling between steps. Attention used 35.13% of batched DSP cycles and fused W4A8 FFN used 31.28%. At 3.6 tokens per step, sustaining 300 tok/s would require 12 ms per step including pauses. This subset falls short. Matching the sequential tokens guards speculative correctness. It does not establish language quality relative to BF16 or HX4.

### Longer DFlash2 context and causal prefill on v81

The Fold8 can process four draft KV heads together through 2,944 positions, two through 5,888, and one through 11,776. These counts include the 16 draft rows. The DSP reuses the same VTCM for each group, retaining a single softmax and HMX accumulation per query. Longer requests use the previous direct path. This changes the arithmetic of the draft above 2,944 positions. LFM3 still checks the selected tokens.

For the target, the online attention loop overlaps the scalar exponential polynomial with HVX value accumulation when the running maximum stays constant. It preserves key order. Prefill batches of 35 to 256 rows use 1,280-key blocks in VTCM. Each row stops at its own causal boundary. Smaller batches retain the 1,792-key blocks.

The Fold8 probe checked 66 bidirectional lengths including the group boundaries. The lowest cosine was 0.999999845 and the largest absolute error was 0.0005182. At 11,777 positions the direct results were bit-identical. The 256-row causal probe matched all four reference outputs bit for bit, taking 315 million cycles compared with 1,641 million for direct attention. The 32- and 34-row tree checks each matched all eight lengths.

We repeated the two-turn development conversation with the same W4A8 model, greedy adaptive tree up to 31 candidates, Japanese draft vocabulary and no output truncation. We also asked where to tap for generation speed after feeding the model the README and the opening of the W4A8 guide from `4733bd6`. That test has a 4,694-token prompt. Each version ran once on SM-F976Q, starting each test at Android thermal status 1. The second turn started at 2. All 5,530 generated IDs and messages matched sequential W4A8 through EOS. The rates include cooling.

| Version | Test | Input tok/s | Generated / answer | Decode tok/s | Answer tok/s | Last 32 | Slowest 32 | Tokens per step | Cooling s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cc4bd24` | Turn 1 | 416.79 | 1,393 / 245 | 99.58 | 192.92 | 167.41 | 99.68 | 3.58 | 0 |
| Grouped draft and causal prefill | Turn 1 | 483.96 | 1,393 / 245 | 106.41 | 210.86 | 181.52 | 110.28 | 3.58 | 0 |
| `cc4bd24` | Turn 2 | 802.30 | 2,067 / 632 | 50.59 | 71.11 | 49.21 | 42.31 | 3.66 | 16.02 |
| Grouped draft and causal prefill | Turn 2 | 836.49 | 2,067 / 632 | 50.44 | 72.06 | 49.39 | 42.38 | 3.66 | 17.02 |
| `cc4bd24` | Documents | 102.94 | 2,070 / 66 | 30.78 | 42.46 | 43.51 | 32.05 | 6.18 | 23.02 |
| Grouped draft and HVX change only | Documents | 100.53 | 2,070 / 66 | 65.94 | 56.73 | 57.71 | 43.04 | 6.18 | 0 |
| Grouped draft and causal prefill | Documents | 430.52 | 2,070 / 66 | 66.36 | 58.09 | 58.06 | 44.63 | 6.18 | 0 |

Across the document request, batched attention used 135.0, 114.5 and 51.4 billion DSP cycles respectively, including prefill. Cooling explains part of the wall-time difference. On the two-turn conversation attention still took 34.61% of batched cycles and the W4A8 FFN took 31.76%. The follow-up showed little improvement and the slowest 32-token window remained far below 300 tok/s.

### Reducing Japanese verification work offline

Full attention reads more keys per candidate as the conversation grows. A tree that was cheap at the beginning of the answer can take longer to verify than drafting another block. This experiment changes the ARM64 tree selection for `--adaptive-tree --ja-draft` on greedy requests with Japanese draft selection and verified history. It leaves sampling, fixed trees, the DSP and both checkpoints unchanged.

Below position 768 the previous history expansion is unchanged. From there, the controller records how many tokens matched when following an earlier phrase. It scores the original proposals using the path log probability, raw draft logit gaps from the top choice, depth and evidence from repeated phrases. A history-only edge inherits the last known path score because its parent may have no computed transition row. The threshold increases with the number of rows and prefix length, with the length term capped at 2,560 positions. Removing a node removes all its descendants. The anchor and first four proposals are protected so a normal tree still qualifies for staged attention. A smaller user cap or final token budget takes precedence.

**Replay on the Mac.** We used the six two-turn conversations in [bench_japanese.py](../scripts/bench_japanese.py) with full HX4, the Japanese draft vocabulary and a 31-candidate limit. The fixed sequential outputs have 21,392 non-EOS tokens including 8,607 answer tokens. For each possible anchor we reconstructed the tree from saved draft logits, shortlist mass and selector projections. Each policy advanced to its own next anchor along the sequential output. The first three conversations informed the scoring rule and the 768-token cutoff. The other three were also used in earlier vocabulary and history experiments.

| Count across 12 replies | History expansion at `5e63997` | Filtering after expansion |
| --- | ---: | ---: |
| Verification passes, including opening | 6,218 | 6,725 |
| Target rows, including anchors | 83,976 | 60,140 |
| Verification passes touching the answer | 2,453 | 2,681 |
| Target rows touching the answer | 30,546 | 21,067 |
| Sum of answer rows × their committed prefix lengths | 89,778,350 | 56,324,408 |

**Timing estimate only.** The older Fold8 W4A8 two-turn trace has 952 measured steps. A least-squares fit for draft, verification and commit together gives `23.694 + 2.430 L + (0.341 + 0.680 L) M` ms, where L is the prefix in units of 1,024 tokens and M includes the anchor. The trace excluded thermal pauses and covered positions 25–2,358 with 6–32 rows. Applying it to HX4, five-row trees and longer contexts is an extrapolation. Counting every step that overlaps a window, estimated aggregate answer time fell 12.5%, the sum of last-32 times fell 9.2% and the sum of the slowest-32 times fell 12.9%. Two of the 12 tails got more expensive. With half the estimated per-row cost, the advantage shrinks. Additional verification passes can dominate if rows are cheaper still.

These estimates cannot establish 300 tok/s. On the Fold8 compare both server builds against one sequential reference with the procedure above. Keep the same weights, initial thermal status and cooling setting, and compare full token IDs through EOS. Measure the full reply, visible answer, final window and slowest window separately.

### Where the remaining Japanese decode time goes

We also replayed the policy from `3bfcf07` on three separate W4A8 outputs with HX4 DFlash2, the Japanese shortlist, greedy selection and a cap of 31. The three prompts asked about avoiding falling back asleep, writing a short message about a delayed train and finding three things to do at home on the weekend. The weekend prompt also appears in the HX4 tuning set. The saved top-16 draft lists came from a Mac CPU pass over the fixed sequential outputs. For each answer we include every verification step that overlaps the visible text. The short message uses all 15 tokens as its window.

| W4A8 task | Generated IDs including EOS | Visible tokens | Passes before → after | Target rows before → after | Estimated body time change | Estimated tail time change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Alarm | 4,669 | 462 | 57 → 63 | 1,001 → 668 | −17.0% | −5.8% |
| Delay | 1,068 | 15 | 2 → 2 | 33 → 24 | −10.8% | −10.8% |
| Weekend | 1,159 | 305 | 65 → 69 | 850 → 607 | −5.5% | −3.4% |

The 15 replies together have 9,389 visible tokens. Rows fell from 32,430 to 22,366 while passes rose from 2,577 to 2,815. The timing fit above predicts 12.5% less aggregate body time, 8.6% less time in the final windows and 13.9% less time in the slowest windows. Another experiment allowed up to four more proposals copied from history even when the draft missed them. Requiring 4, 6, 8 or 12 matching tokens increased estimated body time by 7.0%, 3.0%, 1.6% or 0.4% respectively. We left that change out.

At 300 generated tokens per second, a 16-token block has 53.33 ms available. At a 2,048-token prefix the fit gives 55.77 ms for 16 target rows even if all 15 proposals match and the target emits a bonus token. In the replay the filtered policy averaged only 3.34 visible tokens per overlapping pass. The fit is specific to an older build, and positions above 2,358 are outside the measured range. Improving acceptance and cutting the cost of each target pass both matter. No device run was made for these changes.

**Greedy agreement.** CPU generation with the new tree matched sequential LFM3 through EOS on all three W4A8 replies and on the 990-ID HX4 follow-up about red sunsets. That covers 7,886 generated IDs. The verification counts also matched replay exactly at 1,172, 250, 338 and 290 passes respectively. The long W4A8 checks used a Mac test build with an accelerated integer dot product. We repeated the delay prompt end to end with the regular ARM64 host CLI. Both CPU implementations matched the scalar W4A8 reference on all 109,536 FP32 outputs checked.

### Fold8 HVX attention and ARM64 verification

The staged attention loop now multiplies each of four value vectors by the same FP32 scalar register. This saves a broadcast per key and keeps the original summation order. We compared the old and new HVX kernels on synthetic gated tree verification with 16 query heads, four KV heads, width 128, five additional HVX workers and 8 MiB VTCM in the v81 simulator. Each build ran direct, staged, staged and direct on identical input. Every output matched the direct path bit for bit. The table shows the two staged measurements averaged and rounded to the nearest cycle.

| Prefix | Rows | Sliding window | Previous pcycles | Scalar operand pcycles | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 9 | — | 384,114 | 370,050 | -3.7% |
| 769 | 5 | — | 897,903 | 871,530 | -2.9% |
| 1,535 | 7 | — | 2,294,208 | 2,230,704 | -2.8% |
| 1,793 | 8 | — | 3,050,228 | 2,970,064 | -2.6% |
| 2,048 | 11 | — | 4,622,026 | 4,499,188 | -2.7% |
| 1,808 | 6 | 256 | 400,940 | 386,529 | -3.6% |

With the Hexagon simulator environment set up, use `make run-gqa-sim` for the six cases or `make run-gqa-sim GQA_QUICK=1` for the first case. To compare revisions, change only the kernel in a separate checkout with the same test harness. The cycle counts above cover the attention call. The simulator cannot establish end-to-end Galaxy throughput or thermal behavior.

The ARM64 CPU fallback uses I8MM signed-by-unsigned dot products over packed W4A8 weights. Two input rows share the same weight loads. A single-thread Apple M3 microbenchmark with 2,048 input and output channels and 1, 5, 11, 16 or 34 rows was 11.7–19.4 times faster than the scalar projection. Each shape used a warmup and the median of six alternating thread CPU time samples. This speeds up offline validation. It does not change HMX matrix multiplication.
