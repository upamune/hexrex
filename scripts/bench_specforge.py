#!/usr/bin/env python3
"""Run the five SpecForge text tasks on a Fold8 W4A8 server. Never run generated code."""
import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from bench_japanese import request

# Task splits and prompt formats from SpecForge (Apache 2.0), revision bc90241.
SETS = {
    "math500": ("HuggingFaceH4/MATH-500", None, "test", 500),
    "gsm8k": ("openai/gsm8k", "main", "test", 1319),
    "humaneval": ("openai/openai_humaneval", None, "test", 164),
    "mbpp": ("google-research-datasets/mbpp", "sanitized", "test", 257),
    "mtbench": ("HuggingFaceH4/mt_bench_prompts", None, "train", 80),
}
MODES = {
    "greedy": dict(temperature=0, repeat_penalty=1),
    "sampled": dict(temperature=0.1, repeat_penalty=1.1, top_k=50, top_p=1, seed=42),
}


def prompts(name, row):
    if name == "mtbench":
        assert len(row["prompt"]) == 2
        return row["prompt"]
    if name in ("math500", "gsm8k"):
        problem = row["problem" if name == "math500" else "question"]
        return [problem + "\nPlease reason step by step, and put your final answer within \\boxed{}."]
    if name == "mbpp":
        tests = "\n".join(row["test_list"])
        return [f"You are an expert Python programmer, and here is your task: {row['prompt']}\n"
                f"Your code should pass these tests:\n\n{tests}\n"]
    return ["Write a solution to the following problem and make sure that it passes "
            "the tests:\n```python\n" + row["prompt"] + "\n```"]


def load(folder, prepare):
    data = {}
    for name, (repo, config, split, expected) in SETS.items():
        path = folder / (name + ".jsonl")
        if prepare and not path.exists():
            from datasets import load_dataset
            folder.mkdir(parents=True, exist_ok=True)
            rows = load_dataset(repo, config, split=split)
            tmp = path.with_suffix(".part")
            with tmp.open("w") as f:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=f)
            tmp.replace(path)
        data[name] = [prompts(name, json.loads(line)) for line in path.read_text().splitlines()]
        if len(data[name]) != expected:
            raise ValueError(f"Expected {expected} prompts for {name}")
    return data


def validate(result):
    m = result["hexrex_metrics"]
    choice = result["choices"][0]
    n = len(result["hexrex_token_ids"])
    if not (1 < n == m["completion_tokens"] == result["usage"]["completion_tokens"] <= 8192):
        raise ValueError("Incomplete token data")
    if m["ja_draft"] or m["prefix_reused"] or not math.isfinite(m["decode_tok_s"]) or m["decode_tok_s"] <= 0:
        raise ValueError("Unexpected draft, cache reuse or throughput")
    if choice["finish_reason"] not in ("length", "stop"):
        raise ValueError("Interrupted generation")
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("build/specforge"))
    parser.add_argument("--prepare", action="store_true", help="Download all five datasets and exit")
    parser.add_argument("--output", type=Path, help="JSONL, append to resume a run with the same build and weights")
    parser.add_argument("--tag", help="Unique identifier for the binaries and model files")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--mode", choices=["both", *MODES], default="both")
    parser.add_argument("--limit-per-set", type=int, help="Only the first N prompts from each set")
    args = parser.parse_args()
    if args.limit_per_set is not None and args.limit_per_set < 1:
        parser.error("Limit must be positive")
    data = load(args.data, args.prepare)
    if args.prepare:
        return
    if not args.output or not args.tag:
        parser.error("Supply --output and --tag")
    health = request(args.port, "/health")
    expected = dict(model="lfm3-1.7b-w4a8", cdsp=True, draft_cdsp=True, dflash2=True,
                    tree_nodes=33, adaptive_tree=False)
    if any(health.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Expected W4A8 and a fixed 34-row tree on CDSP. Got {health}")
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    header = dict(tag=args.tag, health=health, data=digest, modes=MODES, max_tokens=8192, cache_prompt=False)
    existing = {}
    if args.output.exists() and args.output.stat().st_size:
        with args.output.open() as f:
            if json.loads(next(f)) != header:
                raise ValueError("Different configuration or tag. Use a new output file.")
            for line in f:
                record = json.loads(line)
                existing[tuple(record["key"])] = record
    else:
        args.output.write_text(json.dumps(header) + "\n")
    label = "SUBSET" if args.limit_per_set else "FULL"
    with args.output.open("a") as out:
        for mode in MODES if args.mode == "both" else [args.mode]:
            means = []
            replies = capped = empty = empty_history = 0
            for name, samples in data.items():
                rates = []
                for index, turns in enumerate(samples[:args.limit_per_set]):
                    messages = []
                    for turn, prompt in enumerate(turns):
                        messages.append(dict(role="user", content=prompt))
                        key = mode, name, index, turn
                        if key in existing:
                            result = existing[key]["result"]
                        else:
                            body = dict(messages=messages, max_tokens=8192, cache_prompt=False, **MODES[mode])
                            result = request(args.port, "/v1/chat/completions?metrics=1", body)
                            validate(result)
                            record = dict(key=key, time=time.time(), result=result, telemetry=request(args.port, "/metrics"))
                            print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
                        m = validate(result)
                        choice = result["choices"][0]
                        content = choice["message"]["content"]
                        if turn and not messages[-2]["content"].strip():
                            empty_history += 1
                            print(*key, "WARNING: previous turn had no visible answer")
                        replies += 1
                        capped += choice["finish_reason"] == "length"
                        if not content.strip():
                            empty += 1
                            print(*key, "WARNING: no visible answer")
                        messages.append(dict(role="assistant", content=content))
                        rates.append(m["decode_tok_s"])
                        print(*key, m["completion_tokens"], choice["finish_reason"], m["decode_tok_s"],
                              "tok/s", m["dflash2_accept"], "tok/cycle", m.get("decode_cooling_s", "unknown"),
                              "s cooling", flush=True)
                means.append(statistics.mean(rates))
                print(f"{label} {mode} {name} {len(rates)} replies {means[-1]:.2f} tok/s", flush=True)
            print(f"{label} {mode} mean of 5 sets {statistics.mean(means):.2f} tok/s", flush=True)
            print(f"{label} {mode} {replies} replies, {capped} capped, {empty} empty, "
                  f"{empty_history} follow-ups to empty answers", flush=True)


if __name__ == "__main__":
    main()
