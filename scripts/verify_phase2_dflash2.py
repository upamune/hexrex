#!/usr/bin/env python3
"""
Phase 2 Automated Verification Gate: DFlash2 Speculative Decoding (LiquidAI/LFM3-1.7B-DFlash2)

Verifies:
  1. Exact 100% token-for-token greedy equivalence across multiple prompts between:
       - Baseline LFM3-1.7B (HX4_V81, no drafter)
       - LFM3-1.7B + DFlash2 (HX4_V81, --tree-nodes 15)
       - LFM3-1.7B + DFlash2 (HX4_V81, --tree-nodes 33 — Fold8 Ultra Hexagon v81 default)
  2. Real measured mean acceptance length (tok/cycle > 2.0 on real prompts!),
     host CPU Prefill/Decode tok/s comparison vs Phase 1, and Peak RSS (VmHWM).
"""
import os
import re
import sys
import subprocess

CLI_BIN   = os.path.abspath("build/host/hexrex-cli")
MODEL_HXR = "/home/antigravity/models/hxr/lfm3-1.7b-hx4.hxr"
DRAFT_HXR = "/home/antigravity/models/hxr/lfm3-dflash2-hx4.hxr"
TOK_PATH  = "/home/antigravity/models/LFM3-1.7B/tokenizer.json"

PROMPTS = [
    ("factual_qa", "What is the capital of Japan? Answer in one short sentence.", 32),
    ("c_code",     "Write a C function that computes the dot product of two float arrays.", 40),
    ("reasoning",  "Compute 17 * 23 step by step.", 32),
]

def run_cli(prompt: str, max_tokens: int, draft: str | None = None, tree_nodes: int = 33):
    cmd = [
        CLI_BIN,
        "--model", MODEL_HXR,
        "--tokenizer", TOK_PATH,
        "--prompt", prompt,
        "--chat",
        "--max-tokens", str(max_tokens),
        "--threads", "4",
        "--print-ids",
        "--cpu",
    ]
    if draft:
        cmd += ["--draft", draft, "--tree-nodes", str(tree_nodes)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    toks = []
    text_lines = []
    for line in res.stdout.splitlines():
        if line.startswith("TOKENS:"):
            toks = [int(x) for x in line[len("TOKENS:"):].split(",") if x.strip()]
        else:
            text_lines.append(line)
    m_dec = re.search(r"decode=([0-9.]+) tok/s", res.stderr)
    m_pre = re.search(r"prefill=([0-9.]+) tok/s", res.stderr)
    m_acc = re.search(r"accept=([0-9.]+) tok/cycle", res.stderr)
    m_rss = re.search(r"PeakRSS=([0-9.]+) MiB", res.stderr)
    return {
        "tokens": toks,
        "text": "\n".join(text_lines).strip(),
        "prefill_tps": float(m_pre.group(1)) if m_pre else 0.0,
        "decode_tps":  float(m_dec.group(1)) if m_dec else 0.0,
        "accept":      float(m_acc.group(1)) if m_acc else 1.0,
        "peak_rss":    float(m_rss.group(1)) if m_rss else 0.0,
        "stderr":      res.stderr.strip(),
    }

def main():
    print("=========================================================================")
    print("PHASE 2 VERIFICATION GATE: LFM3-1.7B + DFlash2 Tree Speculative Decoding")
    print("=========================================================================")
    all_ok = True
    accepts_33 = []
    base_tps_list = []
    df33_tps_list = []

    for name, prompt, max_toks in PROMPTS:
        print(f"\n--- Prompt [{name}] (max_tokens={max_toks}) ---")
        base = run_cli(prompt, max_toks, draft=None)
        df15 = run_cli(prompt, max_toks, draft=DRAFT_HXR, tree_nodes=15)
        df33 = run_cli(prompt, max_toks, draft=DRAFT_HXR, tree_nodes=33)

        match15 = (base["tokens"] == df15["tokens"])
        match33 = (base["tokens"] == df33["tokens"])
        print(f"  [BASE]  {base['stderr']}")
        print(f"  [DF15]  {df15['stderr']}")
        print(f"  [DF33]  {df33['stderr']}")
        print(f"  Exact greedy match: DF15={match15} ({len(df15['tokens'])} toks) | DF33={match33} ({len(df33['tokens'])} toks)")
        print(f"  Generated preview:  {base['text'][:120]!r}")

        if not (match15 and match33):
            print(f"  [MISMATCH] base={base['tokens'][:15]} df15={df15['tokens'][:15]} df33={df33['tokens'][:15]}")
            all_ok = False
        if df33["accept"] < 2.0:
            print(f"  [WARN] Low acceptance length: {df33['accept']:.2f} tok/cycle")
            all_ok = False
        accepts_33.append(df33["accept"])
        base_tps_list.append(base["decode_tps"])
        df33_tps_list.append(df33["decode_tps"])

    avg_acc = sum(accepts_33) / len(accepts_33)
    avg_base = sum(base_tps_list) / len(base_tps_list)
    avg_df33 = sum(df33_tps_list) / len(df33_tps_list)
    print("\n=========================================================================")
    print(f"SUMMARY (Host CPU 4-thread): Base={avg_base:.2f} tok/s | DFlash2(tree=33)={avg_df33:.2f} tok/s")
    print(f"Mean acceptance length (tree=33): {avg_acc:.2f} tok/cycle (gate >= 2.0)")
    print("PHASE 2 GATE RESULT:", "PASS!" if all_ok else "FAIL!")
    print("=========================================================================")
    sys.exit(0 if all_ok else 1)

if __name__ == "__main__":
    main()
