#!/usr/bin/env python3
"""
Phase 4 Automated Verification Gate: On-Device HTTP/1.1 + SSE Server, UI & Coding Agent API

Verifies:
  1. GET  /             -> Embedded HTML UI served (200 OK)
  2. GET  /health       -> JSON ok + arch=lfm3 + dflash2=true
  3. GET  /v1/models    -> OpenAI model list
  4. Multi-Turn KV + ShortConv-7 Prefix Cache (Turn 1 -> Turn 2 -> Uncached Turn 2 parity -> System-prompt hit)
  5. OpenAI Sampling (temperature=0.7, top_p=0.9, seed=42 deterministic reproducibility)
  6. Live SSE Structured Streaming (stream=true -> delta.reasoning_content / delta.content + [DONE])
  7. OpenAI tools schema + GET /metrics (prefix_cache_hits > 0, prefix_tokens_reused > 0, ring_ops > 20)
  8. Qwen4-35B-A3B HTTP Server Auto-Detect Mode (arch=qwen4, /health, /v1/chat/completions JSON + SSE)
"""
import os
import sys
import json
import time
import struct
import signal
import tempfile
import subprocess
import urllib.request
import numpy as np

SRV_BIN   = os.path.abspath("build/host/hexrex-server")
MODEL_DIR = os.environ.get("HEXREX_MODEL_DIR", "/home/antigravity/models")
MODEL_HXR = os.path.join(MODEL_DIR, "hxr", "lfm3-1.7b-hx4.hxr")
DRAFT_HXR = os.path.join(MODEL_DIR, "hxr", "lfm3-dflash2-hx4.hxr")
TOK_PATH  = os.path.join(MODEL_DIR, "LFM3-1.7B", "tokenizer.json")
PORT      = 18080
PORT_Q4   = 18081
BASE      = f"http://127.0.0.1:{PORT}"
BASE_Q4   = f"http://127.0.0.1:{PORT_Q4}"

def http_get(base: str, path: str):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read().decode("utf-8")

def http_post_json(base: str, path: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read().decode("utf-8")

def wait_health(proc, base: str):
    for _ in range(80):
        if proc.poll() is not None:
            raise RuntimeError("Server exited early: " + proc.stderr.read())
        try:
            st, _, body = http_get(base, "/health")
            if st == 200:
                return st, body
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Server at {base} did not become ready")

def build_tiny_qwen4_and_tok(td: str):
    """Create a tiny valid Qwen4 .hxr + matching BPE tokenizer.json (vocab=128) for live HTTP serving test."""
    H, S, L, E, I, V = 64, 4, 2, 8, 32, 128
    gdn_kh, gdn_vh, gdn_d, ck = 1, 2, 32, 4
    ah, akvh, ad = 2, 1, 32
    kd, vd = gdn_kh * gdn_d, gdn_vh * gdn_d
    qkv = 2 * kd + vd
    rng = np.random.default_rng(77)

    tensors = []
    def add_f32(name, shape, scale=0.05):
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        tensors.append((name, 0, shape, arr.tobytes()))
    def add_ones(name, shape):
        arr = np.ones(shape, dtype=np.float32)
        tensors.append((name, 0, shape, arr.tobytes()))

    add_f32("model.embed_tokens.weight", (V, H), 0.3)
    add_f32("lm_head.weight", (V, H), 0.1)
    add_ones("model.norm.weight", (H,))
    for l in range(L):
        p = f"model.layers.{l}."
        add_f32(p + "mhc_op.pre", (S,), 0.1)
        add_f32(p + "mhc_op.post", (S,), 0.1)
        add_f32(p + "mhc_op.res", (S, S), 0.1)
        add_f32(p + "mhc_moe.pre", (S,), 0.1)
        add_f32(p + "mhc_moe.post", (S,), 0.1)
        add_f32(p + "mhc_moe.res", (S, S), 0.1)
        add_ones(p + "input_layernorm.weight", (H,))
        add_ones(p + "post_attention_layernorm.weight", (H,))
        if l == 0:
            add_f32(p + "linear_attn.in_proj_qkv.weight", (qkv, H))
            add_f32(p + "linear_attn.in_proj_z.weight", (vd, H))
            add_f32(p + "linear_attn.in_proj_ba.weight", (gdn_vh * 2, H))
            add_f32(p + "linear_attn.conv1d.weight", (qkv, ck))
            add_f32(p + "linear_attn.A_log", (gdn_vh,), 0.1)
            add_f32(p + "linear_attn.dt_bias", (gdn_vh,), 0.1)
            add_ones(p + "linear_attn.norm.weight", (gdn_d,))
            add_f32(p + "linear_attn.out_proj.weight", (H, vd))
        else:
            add_f32(p + "self_attn.q_proj.weight", (ah * ad, H))
            add_f32(p + "self_attn.k_proj.weight", (akvh * ad, H))
            add_f32(p + "self_attn.v_proj.weight", (akvh * ad, H))
            add_f32(p + "self_attn.o_proj.weight", (H, ah * ad))
            add_ones(p + "self_attn.q_norm.weight", (ad,))
            add_ones(p + "self_attn.k_norm.weight", (ad,))
        add_f32(p + "mlp.gate.weight", (E, H), 0.5)
        add_f32(p + "mlp.shared_expert.w1.weight", (I, H))
        add_f32(p + "mlp.shared_expert.w3.weight", (I, H))
        add_f32(p + "mlp.shared_expert.w2.weight", (H, I))
        add_f32(p + "mlp.shared_expert_gate.weight", (H,), 0.1)
        slabs = bytearray()
        for _ in range(E):
            slabs += (rng.standard_normal((I, H)) * 0.05).astype(np.float32).tobytes()
            slabs += (rng.standard_normal((I, H)) * 0.05).astype(np.float32).tobytes()
            slabs += (rng.standard_normal((H, I)) * 0.05).astype(np.float32).tobytes()
        tensors.append((p + "mlp.experts.slabs", 0, (E, 3), bytes(slabs)))

    hdr_size, desc_size = 348, 136
    data_off = ((hdr_size + len(tensors) * desc_size) + 4095) & ~4095
    descs, offsets = bytearray(), []
    cur = data_off
    for name, dt, shape, raw in tensors:
        sh4 = list(shape) + [0] * (4 - len(shape))
        nb = name.encode("utf-8")[:95].ljust(96, b"\x00")
        descs += struct.pack("<96s6I2Q", nb, dt, len(shape), sh4[0], sh4[1], sh4[2], sh4[3], cur, len(raw))
        offsets.append(cur)
        cur = ((cur + len(raw)) + 4095) & ~4095

    layer_types = bytes([0, 1]) + bytes(62)
    hdr = struct.pack(
        "<4I2Q11I4f16I64s128s",
        0x31525848, 1, 3, len(tensors), data_off, cur,
        V, H, I, L, ah, akvh, ad, 512, 0, ck, 0,
        1e-6, 10000000.0, 10000.0, 0.25,
        0, 0, 0, E, 2, I, S, 64,
        0, 0, 0, 0, 0, 0, 0, 0,
        layer_types, bytes(128),
    )
    hxr_path = os.path.join(td, "tiny_qwen4.hxr")
    with open(hxr_path, "wb") as f:
        f.write(hdr)
        f.write(descs)
        for (_, _, _, raw), off in zip(tensors, offsets):
            f.seek(off)
            f.write(raw)
        f.seek(cur - 1)
        f.write(b"\x00")

    # Minimal valid HuggingFace tokenizer.json covering printable ASCII (vocab <= 128)
    vocab = {"<|startoftext|>": 0, "<|im_end|>": 1, "<|im_start|>": 2}
    idx = 3
    for ch in [chr(c) for c in range(32, 127)] + ["\n", "\t"]:
        if idx < V and ch not in vocab:
            vocab[ch] = idx
            idx += 1
    tok_json = {
        "added_tokens": [
            {"id": 0, "content": "<|startoftext|>", "special": True},
            {"id": 1, "content": "<|im_end|>", "special": True},
            {"id": 2, "content": "<|im_start|>", "special": True},
        ],
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    tok_path = os.path.join(td, "tiny_tok.json")
    with open(tok_path, "w") as f:
        json.dump(tok_json, f)
    return hxr_path, tok_path

def main():
    print("=========================================================================")
    print("PHASE 4 VERIFICATION GATE: HTTP/SSE Coding-Agent API, Cache, Sampling & Qwen4")
    print("=========================================================================")
    proc = subprocess.Popen(
        [
            SRV_BIN, "--model", MODEL_HXR, "--draft", DRAFT_HXR,
            "--tokenizer", TOK_PATH, "--host", "127.0.0.1", "--port", str(PORT),
            "--tree-nodes", "33", "--threads", "4", "--cpu", "--ja-draft",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        st, body = wait_health(proc, BASE)
        hjson = json.loads(body)
        assert st == 200 and hjson["arch"] == "lfm3" and hjson["dflash2"] is True
        assert hjson["max_seq"] == 262144 and hjson["resident_seq"] == 24576 and not hjson["cdsp"]
        print(f"[1/8] GET /health -> {st} {body}")

        st, ct, html = http_get(BASE, "/")
        assert st == 200 and "HEXREX" in html and "text/html" in ct and "reasoning_content" in html
        print(f"[2/8] GET / -> {st} ({len(html)} bytes HTML UI)")

        st, _, body = http_get(BASE, "/v1/models")
        models = json.loads(body)
        assert st == 200 and models["object"] == "list" and len(models["data"]) == 1
        print(f"[3/8] GET /v1/models -> {st} {body}")

        # 4. Multi-Turn Prefix Cache + Exact Cached-vs-Uncached Parity
        sys_msg = {"role": "system", "content": "You are a concise low-level systems assistant."}
        u1 = {"role": "user", "content": "What is the capital of Japan? Answer in one short sentence."}
        st, _, b1 = http_post_json(BASE, "/v1/chat/completions", {
            "model": "lfm3-1.7b-hx4", "messages": [sys_msg, u1], "max_tokens": 24, "stream": False,
        })
        r1 = json.loads(b1)
        m1 = r1["choices"][0]["message"]
        assert st == 200 and r1["usage"]["completion_tokens"] > 0 and "hexrex_token_ids" not in r1

        # Turn 2: same prompt repeated (exact Turn-1 prefix hit) + follow-up user turn -> prefix_reused > 0
        u2_msgs = [sys_msg, u1, {"role": "assistant", "content": m1.get("content", "") or "Tokyo."},
                   {"role": "user", "content": "Name one famous landmark there."}]
        st, _, b2_cached = http_post_json(BASE, "/v1/chat/completions", {
            "model": "lfm3-1.7b-hx4", "messages": u2_msgs, "max_tokens": 16, "stream": False,
        })
        r2c = json.loads(b2_cached)
        assert st == 200 and r2c["hexrex_metrics"]["prefix_reused"] > 0

        # Compare Turn 2 with cache_prompt=false: MUST produce 100% BIT-EXACT same output!
        st, _, b2_nocache = http_post_json(BASE, "/v1/chat/completions", {
            "model": "lfm3-1.7b-hx4", "messages": u2_msgs, "max_tokens": 16, "stream": False, "cache_prompt": False,
        })
        r2n = json.loads(b2_nocache)
        assert st == 200 and r2n["hexrex_metrics"]["prefix_reused"] == 0
        assert r2c["choices"][0]["message"] == r2n["choices"][0]["message"], (
            f"Prefix cache mismatch!\nCached:   {r2c['choices'][0]['message']}\nUncached: {r2n['choices'][0]['message']}"
        )

        # Turn 3: unrelated user message sharing the SAME system prompt -> snap_sys cache hit!
        st, _, b3 = http_post_json(BASE, "/v1/chat/completions", {
            "model": "lfm3-1.7b-hx4",
            "messages": [sys_msg, {"role": "user", "content": "What is 2 + 2?"}],
            "max_tokens": 12, "stream": False,
        })
        r3 = json.loads(b3)
        assert st == 200 and r3["hexrex_metrics"]["prefix_reused"] > 0
        print(f"[4/8] Prefix Cache EXACT PARITY PASS! turn2_reused={r2c['hexrex_metrics']['prefix_reused']} tok, "
              f"sys_reused={r3['hexrex_metrics']['prefix_reused']} tok")

        # 5. OpenAI Sampling (temperature=0.7, top_p=0.9, seed=42) reproducibility
        s_req = {
            "model": "lfm3-1.7b-hx4",
            "messages": [{"role": "user", "content": "Write one C keyword."}],
            "max_tokens": 16, "stream": False, "temperature": 0.7, "top_p": 0.9, "seed": 42,
        }
        st, _, bs1 = http_post_json(BASE, "/v1/chat/completions", s_req)
        st2, _, bs2 = http_post_json(BASE, "/v1/chat/completions", s_req)
        rs1, rs2 = json.loads(bs1), json.loads(bs2)
        assert st == 200 and st2 == 200 and rs1["choices"][0]["message"] == rs2["choices"][0]["message"]
        print(f"[5/8] OpenAI Sampling (temp=0.7, top_p=0.9, seed=42) exact seeded match: "
              f"{rs1['choices'][0]['message'].get('reasoning_content', rs1['choices'][0]['message'].get('content', ''))[:60]!r}")

        # 6. Live SSE Structured Streaming (stream=true -> reasoning_content / content + [DONE])
        st, ct, sse_raw = http_post_json(BASE, "/v1/chat/completions", {
            "model": "lfm3-1.7b-hx4",
            "messages": [{"role": "user", "content": "Say hello in C."}],
            "max_tokens": 24, "stream": True,
        })
        assert st == 200 and "text/event-stream" in ct and "data: [DONE]" in sse_raw
        chunks = [json.loads(ln[6:]) for ln in sse_raw.splitlines() if ln.startswith("data: {")]
        s_reason = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
        s_content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert "<think>" not in s_content and "</think>" not in s_content
        assert len(chunks) >= 2 and (len(s_reason) > 0 or len(s_content) > 0)
        assert all("hexrex_progress" not in c and "hexrex_metrics" not in c for c in chunks)
        st, _, measured = http_post_json(BASE, "/v1/chat/completions?metrics=1", {
            "messages": [{"role": "user", "content": "Say hello in C."}],
            "max_tokens": 24, "stream": True,
        })
        frames = [json.loads(line[6:]) for line in measured.splitlines() if line.startswith("data: {")]
        stats = frames[-1]["hexrex_metrics"]
        assert st == 200 and stats["completion_tokens"] == 24 and stats["prompt_tokens"] > 0
        assert stats["decode_tok_s"] > 0 and "data: [DONE]" in measured
        assert stats["decode_cooling_s"] == 0
        assert not stats["ja_draft"]
        assert stats["answer_tokens"] <= stats["completion_tokens"] - 1
        assert stats["answer_min32_tok_s"] == stats["answer_tail32_tok_s"] == stats["answer_tok_s"]
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in frames if "choices" in c) == s_content
        assert "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in frames if "choices" in c) == s_reason
        print(f"[6/8] SSE Structured Stream -> {len(chunks)} chunks | reasoning={s_reason[:50]!r} | content={s_content[:50]!r}")

        # Switch the packed draft head on exact prefix hits. Sampling keeps the general vocabulary.
        ja = {"messages": [{"role": "user", "content": "休日の過ごし方を教えて。"}], "max_tokens": 12}
        first = None
        for temperature in (0.0, 0.7, 0.0):
            st, _, response = http_post_json(BASE, "/v1/chat/completions?metrics=1", dict(ja, temperature=temperature, seed=42))
            result = json.loads(response)
            stats = result["hexrex_metrics"]
            assert st == 200 and stats["ja_draft"] == (temperature == 0.0)
            assert stats["decode_cooling_s"] == 0
            ids = result["hexrex_token_ids"]
            assert len(ids) == stats["completion_tokens"] == result["usage"]["completion_tokens"]
            if first is not None:
                assert stats["prefix_reused"] > 0
            if temperature == 0.0:
                assert first is None or (ids, result["choices"]) == first
                first = (ids, result["choices"])

        # 7. OpenAI system + tools + multi-turn tool_calls + role=tool + stop + chunked + concurrent /health
        tools_spec = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        }]
        st, _, tbody = http_post_json(BASE, "/v1/chat/completions", {
            "model": "lfm3-1.7b-hx4",
            "messages": [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "Read Makefile using read_file."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\":\"Makefile\"}"},
                    }],
                },
                {"role": "tool", "tool_call_id": "call_0", "content": "CC=gcc\nCFLAGS=-O3\n"},
                {"role": "user", "content": "What compiler is set in Makefile?"},
            ],
            "tools": tools_spec,
            "presence_penalty": 0.1,
            "frequency_penalty": 0.1,
            "max_tokens": 24, "stream": False,
        })
        tresp = json.loads(tbody)
        assert st == 200 and tresp["usage"]["completion_tokens"] > 0

        # 7B. Stop sequence verification (non-streaming + SSE streaming)
        # First get a baseline 20-token completion so we pick a guaranteed substring as stop sequence
        st, _, base_b = http_post_json(BASE, "/v1/chat/completions", {
            "model": "lfm3-1.7b-hx4",
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
            "max_tokens": 24, "stream": False,
        })
        base_r = json.loads(base_b)
        base_txt = base_r["choices"][0]["message"].get("content", "") or base_r["choices"][0]["message"].get("reasoning_content", "")
        stop_tok = base_txt[2:5] if len(base_txt) >= 6 else " "
        st, _, st_b = http_post_json(BASE, "/v1/chat/completions", {
            "model": "lfm3-1.7b-hx4",
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
            "stop": [stop_tok, "<|END|>"],
            "max_tokens": 24, "stream": False,
        })
        st_r = json.loads(st_b)
        st_txt = (st_r["choices"][0]["message"].get("content", "") +
                  st_r["choices"][0]["message"].get("reasoning_content", ""))
        assert st == 200 and st_r["choices"][0]["finish_reason"] == "stop" and stop_tok not in st_txt, (
            f"Stop sequence failed! stop={stop_tok!r} finish={st_r['choices'][0]['finish_reason']} txt={st_txt!r}"
        )

        st, ct, st_sse = http_post_json(BASE, "/v1/chat/completions", {
            "model": "lfm3-1.7b-hx4",
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
            "stop": stop_tok,
            "max_tokens": 24, "stream": True,
        })
        sse_ch = [json.loads(ln[6:]) for ln in st_sse.splitlines() if ln.startswith("data: {")]
        sse_txt = "".join(
            c["choices"][0]["delta"].get("content", "") + c["choices"][0]["delta"].get("reasoning_content", "")
            for c in sse_ch
        )
        assert st == 200 and sse_ch[-1]["choices"][0]["finish_reason"] == "stop" and stop_tok not in sse_txt

        # 7C. Transfer-Encoding: chunked + case-insensitive headers over raw TCP socket
        import socket, threading
        ck_payload = json.dumps({
            "model": "lfm3-1.7b-hx4",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 6, "stream": False,
        }).encode("utf-8")
        half = len(ck_payload) // 2
        chunked_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"cOnTeNt-TyPe: application/json\r\n"
            b"tRaNsFeR-eNcOdInG: chunked\r\n\r\n"
            + f"{half:x}\r\n".encode() + ck_payload[:half] + b"\r\n"
            + f"{len(ck_payload)-half:x}\r\n".encode() + ck_payload[half:] + b"\r\n"
            + b"0\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", PORT), timeout=30) as sock:
            sock.sendall(chunked_req)
            raw_resp = b""
            while True:
                d = sock.recv(4096)
                if not d:
                    break
                raw_resp += d
        assert b"200 OK" in raw_resp and b"chat.completion" in raw_resp

        # 7D. Concurrent /health & /metrics responsiveness WHILE generation is running!
        gen_done = threading.Event()
        gen_err = []
        def bg_gen():
            try:
                http_post_json(BASE, "/v1/chat/completions", {
                    "model": "lfm3-1.7b-hx4",
                    "messages": [{"role": "user", "content": "Explain virtual memory briefly."}],
                    "max_tokens": 32, "stream": False, "cache_prompt": False,
                })
            except Exception as exc:
                gen_err.append(exc)
            finally:
                gen_done.set()
        t_bg = threading.Thread(target=bg_gen)
        t_bg.start()
        time.sleep(0.05)
        t_h0 = time.monotonic()
        st_h, _, _ = http_get(BASE, "/health")
        st_m, _, mbody = http_get(BASE, "/metrics")
        h_ms = (time.monotonic() - t_h0) * 1000.0
        t_bg.join(timeout=60)
        assert not gen_err and st_h == 200 and st_m == 200 and h_ms < 1000.0, f"Concurrent health slow: {h_ms:.1f} ms"

        st, _, mbody = http_get(BASE, "/metrics")
        metrics = json.loads(mbody)
        assert (st == 200 and metrics["total_requests"] >= 9 and metrics["ring_ops"] > 20
                and metrics["dflash2_enabled"] and metrics["prefix_cache_hits"] >= 2
                and metrics["prefix_tokens_reused"] > 0)
        print(f"[7/8] Coding-agent API (system+tools, multi-turn tool_calls, stop={stop_tok!r}, chunked, "
              f"concurrent /health={h_ms:.1f}ms) -> PASS!")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    # 8. Qwen4-35B-A3B Auto-Detect HTTP Server Mode (JSON + SSE + Live Ring + Multi-Turn Prefix Cache!)
    with tempfile.TemporaryDirectory() as td:
        q4_hxr, q4_tok = build_tiny_qwen4_and_tok(td)
        env_q4 = os.environ.copy()
        env_q4["HEXREX_FORCE_RING_LOOPBACK"] = "1"
        qproc = subprocess.Popen(
            [
                SRV_BIN, "--model", q4_hxr, "--tokenizer", q4_tok,
                "--host", "127.0.0.1", "--port", str(PORT_Q4),
                "--ram-budget-mb", "4", "--threads", "2",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env_q4,
        )
        try:
            st, hbody = wait_health(qproc, BASE_Q4)
            hj = json.loads(hbody)
            assert st == 200 and hj["arch"] == "qwen4" and hj["dflash2"] is False

            qsys = {"role": "system", "content": "sys"}
            st, _, qresp_b = http_post_json(BASE_Q4, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b-hx4",
                "messages": [qsys, {"role": "user", "content": "hi"}],
                "max_tokens": 6, "stream": False,
            })
            qr = json.loads(qresp_b)
            assert st == 200 and qr["usage"]["completion_tokens"] > 0

            # Turn 2 on Qwen4: same system prompt -> MUST hit Qwen4 GDN/KV prefix cache & match uncached!
            q2_msgs = [qsys, {"role": "user", "content": "ok"}]
            st, _, q2_c_b = http_post_json(BASE_Q4, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b-hx4", "messages": q2_msgs, "max_tokens": 6, "stream": False,
            })
            q2_c = json.loads(q2_c_b)
            st, _, q2_n_b = http_post_json(BASE_Q4, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b-hx4", "messages": q2_msgs, "max_tokens": 6, "stream": False,
                "cache_prompt": False,
            })
            q2_n = json.loads(q2_n_b)
            assert q2_c["hexrex_metrics"]["prefix_reused"] > 0 and q2_n["hexrex_metrics"]["prefix_reused"] == 0
            assert q2_c["choices"][0]["message"] == q2_n["choices"][0]["message"], (
                f"Qwen4 prefix cache mismatch!\nCached:   {q2_c['choices'][0]['message']}\n"
                f"Uncached: {q2_n['choices'][0]['message']}"
            )

            st, ct, qsse = http_post_json(BASE_Q4, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b-hx4",
                "messages": [qsys, {"role": "user", "content": "hi"}],
                "max_tokens": 6, "stream": True, "temperature": 0.8, "seed": 7,
            })
            assert st == 200 and "text/event-stream" in ct and "data: [DONE]" in qsse
            st, _, qmet_b = http_get(BASE_Q4, "/metrics")
            qm = json.loads(qmet_b)
            assert st == 200 and qm["arch"] == "qwen4" and qm["total_requests"] >= 4 and qm["prefix_cache_hits"] >= 1
            print(f"[8/8] Qwen4 HTTP Server Mode (Live Ring + Prefix Cache reused={q2_c['hexrex_metrics']['prefix_reused']} tok) -> PASS! "
                  f"arch={qm['arch']} reqs={qm['total_requests']} toks={qm['total_tokens']}")
        finally:
            qproc.send_signal(signal.SIGTERM)
            try:
                qproc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                qproc.kill()

    print("\n=========================================================================")
    print("PHASE 4 GATE RESULT: PASS!")
    print("=========================================================================")

if __name__ == "__main__":
    main()
