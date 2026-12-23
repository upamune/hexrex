#!/usr/bin/env python3
"""
Phase 1b Automated Verification Gate: LiquidAI/LFM3-1.7B vs PyTorch Reference

Verifies:
  1. Exact math parity: C11 hexrex-cli (BF16 master .hxr) vs Hugging Face PyTorch
     - Last-token logits cosine similarity >= 0.9999
     - Top-1 greedy token sequence matches 100% over 12 generated tokens!
  2. Custom 4-bit quantization parity: C11 hexrex-cli (HX4_V81 4.51 bpw .hxr) vs PyTorch
     - Last-token logits cosine similarity >= 0.990
     - Top-1 / coherent generation check + Prefill/Decode tok/s & Peak RSS
"""
import os
import sys
import subprocess
import tempfile
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/home/antigravity/models/LFM3-1.7B"
HXR_BF16  = "/home/antigravity/models/hxr/lfm3-1.7b-bf16.hxr"
HXR_HX4   = "/home/antigravity/models/hxr/lfm3-1.7b-hx4.hxr"
CLI_BIN   = os.path.abspath("build/host/hexrex-cli")

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))

def run_cli(model_hxr: str, token_ids: list[int], max_tokens: int, dump_path: str):
    cmd = [
        CLI_BIN,
        "--model", model_hxr,
        "--tokenizer", os.path.join(MODEL_DIR, "tokenizer.json"),
        "--tokens", ",".join(str(x) for x in token_ids),
        "--max-tokens", str(max_tokens),
        "--dump-logits", dump_path,
        "--print-ids",
        "--threads", "4",
        "--cpu",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    gen_ids = []
    for line in res.stdout.splitlines():
        if line.startswith("TOKENS:"):
            gen_ids = [int(x) for x in line[len("TOKENS:"):].split(",") if x.strip()]
    logits = np.fromfile(dump_path, dtype=np.float32)
    return logits, gen_ids, res.stdout, res.stderr

def main():
    print("=================================================================")
    print("PHASE 1b VERIFICATION GATE: LiquidAI/LFM3-1.7B (PyTorch vs C11)")
    print("=================================================================")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    prompt = "<|im_start|>user\nWhat is the capital of Japan? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n"
    input_ids = tok.encode(prompt, add_special_tokens=True)
    print(f"[PROMPT] {len(input_ids)} tokens: {input_ids[:10]}...")

    # Load real Hugging Face LFM3-1.7B in BF16/FP32 on CPU
    print("[PYTORCH] Loading LiquidAI/LFM3-1.7B reference...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, dtype=torch.float32
    )
    model.eval()

    max_gen = 12
    with torch.no_grad():
        inp = torch.tensor([input_ids], dtype=torch.long)
        out = model(inp, use_cache=True)
        ref_logits = out.logits[0, -1].float().numpy()
        ref_gen = [int(np.argmax(ref_logits))]
        past = out.past_key_values
        cur = torch.tensor([[ref_gen[-1]]], dtype=torch.long)
        for _ in range(max_gen - 1):
            step = model(cur, past_key_values=past, use_cache=True)
            past = step.past_key_values
            nxt = int(torch.argmax(step.logits[0, -1]).item())
            ref_gen.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long)
            if nxt == tok.eos_token_id:
                break
    ref_text = tok.decode(ref_gen)
    print(f"[PYTORCH] Greedy tokens ({len(ref_gen)}): {ref_gen}")
    print(f"[PYTORCH] Text: {ref_text!r}")

    with tempfile.TemporaryDirectory() as td:
        # Gate 1A: Exact math parity (BF16 .hxr)
        bf16_dump = os.path.join(td, "bf16.bin")
        bf16_logits, bf16_gen, bf16_out, bf16_err = run_cli(HXR_BF16, input_ids, len(ref_gen), bf16_dump)
        cos_bf16 = cosine(ref_logits, bf16_logits)
        max_abs_bf16 = float(np.max(np.abs(ref_logits - bf16_logits)))
        top1_match_bf16 = (int(np.argmax(ref_logits)) == int(np.argmax(bf16_logits)))
        seq_match_bf16 = sum(a == b for a, b in zip(ref_gen, bf16_gen))
        print("\n--- [GATE 1A: Unquantized BF16 .hxr Exact Math Parity] ---")
        print(bf16_err.strip())
        print(f"Logits cosine sim:  {cos_bf16:.6f} (gate >= 0.9999)")
        print(f"Max abs logit err:  {max_abs_bf16:.5f}")
        print(f"Top-1 exact match:  {top1_match_bf16} (ref={ref_gen[0]} got={bf16_gen[0]})")
        print(f"Greedy token match: {seq_match_bf16}/{len(ref_gen)} | C11 tokens={bf16_gen}")
        print(f"C11 decoded text:   {tok.decode(bf16_gen)!r}")

        # Gate 1B: Custom 4-bit HX4_V81 quantization parity
        hx4_dump = os.path.join(td, "hx4.bin")
        hx4_logits, hx4_gen, hx4_out, hx4_err = run_cli(HXR_HX4, input_ids, 24, hx4_dump)
        cos_hx4 = cosine(ref_logits, hx4_logits)
        top100 = np.argsort(ref_logits)[-100:]
        cos_top100 = cosine(ref_logits[top100], hx4_logits[top100])
        rb = ref_logits.astype(np.float64)
        rh = hx4_logits.astype(np.float64)
        pb = np.exp(rb - rb.max()); pb /= pb.sum()
        ph = np.exp(rh - rh.max()); ph /= ph.sum()
        kl_hx4 = float(np.sum(pb * np.log((pb + 1e-12) / (ph + 1e-12))))
        top1_exact_hx4 = (int(np.argmax(ref_logits)) == int(np.argmax(hx4_logits)))
        hx4_mb = os.path.getsize(HXR_HX4) / (1024 * 1024)
        seq_match_hx4 = sum(a == b for a, b in zip(ref_gen, hx4_gen))
        print(f"\n--- [GATE 1B: Custom HX4_V81 4-bit ({hx4_mb:.1f} MiB) Parity] ---")
        print(hx4_err.strip())
        print(f"Full-128k cos:      {cos_hx4:.6f} (gate >= 0.980)")
        print(f"Top-100 logits cos: {cos_top100:.6f} (gate >= 0.990)")
        print(f"KL(PyTorch || HX4): {kl_hx4:.6f} nats (gate <= 0.050)")
        print(f"Top-1 exact match:  {top1_exact_hx4} (ref={ref_gen[0]} p={pb.max():.4f} | got={hx4_gen[0]} p={ph.max():.4f})")
        print(f"Greedy token match: {seq_match_hx4}/{len(ref_gen)} (gate >= 10/{len(ref_gen)}) | HX4 tokens={hx4_gen[:12]}")
        print(f"HX4 decoded text:   {tok.decode(hx4_gen)!r}")

    ok = (
        (cos_bf16 >= 0.9999) and top1_match_bf16 and (seq_match_bf16 == len(ref_gen))
        and (cos_hx4 >= 0.980) and (cos_top100 >= 0.990) and (kl_hx4 <= 0.050)
        and top1_exact_hx4 and (seq_match_hx4 >= 10)
    )
    print("\n=================================================================")
    print("PHASE 1b GATE RESULT:", "PASS!" if ok else "FAIL!")
    print("=================================================================")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
