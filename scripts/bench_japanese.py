#!/usr/bin/env python3
"""Measure ordinary Japanese replies through EOS against a sequential LFM3 run."""
import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

DIALOGUES = [
    ("週末に家でできる気分転換を、3つ教えて。", "そのうちお金がかからないものを一つ選んで、やり方を教えて。"),
    ("卵とごはんとネギしかないよ。すぐ作れる朝ごはんは？", "フライパンを使わない方法もある？"),
    ("「少し遅れます」を仕事相手に送る短いメールにして。", "もう少し柔らかく、10分遅れることも入れて。"),
    ("空が青く見えるのはどうして？小学生向けに教えて。", "じゃあ、夕焼けはどうして赤いの？"),
    ("明日は雨の予報です。子どもと家で楽しめる遊びを教えて。", "紙と鉛筆だけでできるものにして。"),
    ("東京から日帰りで行ける海の近くの散歩コースを教えて。", "鎌倉なら、午前中はどう回るといい？"),
]
RATES = ("decode_tok_s", "answer_tok_s", "answer_tail32_tok_s", "answer_min32_tok_s")
TARGET_TOK_S = 300


def request(port, path, data=None):
    payload = None if data is None else json.dumps(data, ensure_ascii=False).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.load(resp)


def validate(result, reference=None):
    choice = result["choices"][0]
    stats = result["hexrex_metrics"]
    ids = result["hexrex_token_ids"]
    if choice["finish_reason"] != "stop" or not choice["message"]["content"].strip():
        raise ValueError("Incomplete or empty answer")
    if not len(ids) == stats["completion_tokens"] == result["usage"]["completion_tokens"]:
        raise ValueError("Missing generated IDs")
    if not 0 < stats["answer_tokens"] < len(ids):
        raise ValueError("Missing answer timing")
    if not all(math.isfinite(stats[k]) and stats[k] > 0 for k in RATES):
        raise ValueError("Invalid generation rate")
    if reference is not None:
        ref = reference["hexrex_token_ids"]
        if ids != ref:
            at = next((i for i, (x, y) in enumerate(zip(ids, ref)) if x != y), min(len(ref), len(ids)))
            raise ValueError(f"Greedy IDs diverged at index {at}, expected {ref[at:at+1]}, got {ids[at:at+1]}")
        if choice["message"] != reference["choices"][0]["message"]:
            raise ValueError("Decoded message differs")
    return min(stats[k] for k in RATES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--output", required=True, type=Path, help="New JSONL file under build/")
    parser.add_argument("--reference", type=Path, help="Sequential output. Omit to record a sequential run.")
    parser.add_argument("--dialogues", type=int, choices=range(1, len(DIALOGUES)+1), default=len(DIALOGUES))
    parser.add_argument("--first-turn-only", action="store_true",
                        help="Measure only opening replies through EOS for matched-temperature comparisons")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--cpu", action="store_true", help="Host functional check only")
    parser.add_argument("--require-ja", action="store_true", help="Check the Japanese draft was selected")
    args = parser.parse_args()
    if args.runs < 1 or (not args.reference and (args.runs != 1 or args.require_ja)):
        parser.error("Use one run for a sequential reference and --reference for draft comparisons")
    health = request(args.port, "/health")
    if health["arch"] != "lfm3" or health["cdsp"] == args.cpu:
        parser.error(f"Unexpected target backend {health}")
    if bool(args.reference) != health["dflash2"]:
        parser.error("Record the reference without --draft. Compare with --draft and --reference.")
    if health["dflash2"] and not args.cpu and not health["draft_cdsp"]:
        parser.error("Draft CDSP inactive")
    refs = {}
    if args.reference:
        for line in args.reference.read_text().splitlines():
            row = json.loads(line)
            other = row["health"]
            if other["dflash2"] or any(other[k] != health[k] for k in ("model", "cdsp", "arch", "max_seq", "resident_seq")):
                parser.error("Incompatible reference")
            validate(row["result"])
            refs[row["dialogue"], row["turn"]] = row
    slowest = math.inf
    if args.first_turn_only or args.dialogues < len(DIALOGUES):
        print("Subset measurement. Run all dialogues and follow-ups to evaluate sustained chat speed.")
    print("run case.turn   generated  body    full    body  last32   min32   accept  °C")
    with args.output.open("x") as out:
        for run in range(1, args.runs + 1):
            for case, questions in enumerate(DIALOGUES[:args.dialogues], 1):
                messages = []
                if args.first_turn_only:
                    questions = questions[:1]
                for turn, q in enumerate(questions, 1):
                    messages.append({"role": "user", "content": q})
                    ref = refs.get((case, turn))
                    if args.reference and (not ref or ref["messages"] != messages):
                        raise ValueError(f"Missing or different reference prompt for {case}.{turn}")
                    result = request(args.port, "/v1/chat/completions?metrics=1",
                                     {"messages": messages, "temperature": 0, "max_tokens": health["max_seq"]})
                    telemetry = request(args.port, "/metrics")
                    row = dict(run=run, dialogue=case, turn=turn, messages=messages, health=health,
                               time=time.time(), result=result, telemetry=telemetry)
                    print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                    slowest = min(slowest, validate(result, ref["result"] if ref else None))
                    m = result["hexrex_metrics"]
                    if args.require_ja and not m["ja_draft"]:
                        raise ValueError("Japanese draft inactive")
                    rates = " ".join(f"{m[k]:7.2f}" for k in RATES)
                    print(f"{run:3} {case:4}.{turn} {m['completion_tokens']:10} {m['answer_tokens']:5} "
                          f"{rates} {m['dflash2_accept']:7.2f} {telemetry['soc_temp_c']:4.1f}", flush=True)
                    messages.append({"role": "assistant", "content": result["choices"][0]["message"]["content"]})
    if args.reference:
        print("All generated IDs matched sequential LFM3 through EOS.")
        if not args.cpu and slowest < TARGET_TOK_S:
            print(f"Below {TARGET_TOK_S} tok/s. Lowest measured rate {slowest:.4f} tok/s.")
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
