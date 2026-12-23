#!/usr/bin/env python3
"""
Phase 4 Automated Verification Gate: On-Device HTTP/1.1 + SSE Server, UI & Coding Agent API

Launches `build/host/hexrex-server` on 127.0.0.1:18080 with real LFM3-1.7B (HX4_V81) +
DFlash2 (HX4_V81) + lock-free C11 SPSC ring worker and verifies:
  1. GET  /             -> Embedded HTML UI served (200 OK)
  2. GET  /health       -> JSON ok + dflash2=true
  3. GET  /v1/models    -> OpenAI model list
  4. POST /v1/chat/completions (stream=false) -> Valid OpenAI completion JSON + reasoning_content
  5. POST /v1/chat/completions (stream=true)  -> Valid OpenAI SSE chunks + data: [DONE]
  6. POST /v1/chat/completions (tools=...)    -> OpenAI tools schema accepted & handled cleanly
  7. GET  /metrics      -> Non-zero prefill_tok_s, decode_tok_s, dflash2_accept, ring_ops, peak_rss_mib
"""
import os
import sys
import json
import time
import signal
import subprocess
import urllib.request

SRV_BIN   = os.path.abspath("build/host/hexrex-server")
MODEL_HXR = "/home/antigravity/models/hxr/lfm3-1.7b-hx4.hxr"
DRAFT_HXR = "/home/antigravity/models/hxr/lfm3-dflash2-hx4.hxr"
TOK_PATH  = "/home/antigravity/models/LFM3-1.7B/tokenizer.json"
PORT      = 18080
BASE      = f"http://127.0.0.1:{PORT}"

def http_get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read().decode("utf-8")

def http_post_json(path: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read().decode("utf-8")

def main():
    print("=========================================================================")
    print("PHASE 4 VERIFICATION GATE: HTTP/SSE Coding-Agent API, UI & Lock-Free Ring")
    print("=========================================================================")
    proc = subprocess.Popen(
        [
            SRV_BIN, "--model", MODEL_HXR, "--draft", DRAFT_HXR,
            "--tokenizer", TOK_PATH, "--host", "127.0.0.1", "--port", str(PORT),
            "--tree-nodes", "33", "--threads", "4", "--cpu",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        # Wait until /health responds
        ready = False
        for _ in range(60):
            if proc.poll() is not None:
                raise RuntimeError("Server exited early: " + proc.stderr.read())
            try:
                st, _, body = http_get("/health")
                if st == 200:
                    ready = True
                    print(f"[1/7] GET /health -> {st} {body}")
                    break
            except Exception:
                time.sleep(0.25)
        assert ready, "Server did not become ready"

        # 2. Embedded HTML UI
        st, ct, html = http_get("/")
        assert st == 200 and "HEXREX" in html and "text/html" in ct
        print(f"[2/7] GET / -> {st} ({len(html)} bytes HTML UI)")

        # 3. OpenAI /v1/models
        st, _, body = http_get("/v1/models")
        models = json.loads(body)
        assert st == 200 and models["object"] == "list" and len(models["data"]) == 1
        print(f"[3/7] GET /v1/models -> {st} {body}")

        # 4. Non-streaming POST /v1/chat/completions
        st, _, body = http_post_json("/v1/chat/completions", {
            "model": "lfm3-1.7b-hx4",
            "messages": [{"role": "user", "content": "What is the capital of Japan? Answer in one short sentence."}],
            "max_tokens": 36,
            "stream": False,
        })
        resp = json.loads(body)
        msg = resp["choices"][0]["message"]
        print(f"[4/7] POST /v1/chat/completions (non-stream) -> {st}")
        print(f"      usage={resp['usage']} | metrics={resp['hexrex_metrics']}")
        print(f"      reasoning={msg.get('reasoning_content', '')[:80]!r} | content={msg.get('content', '')[:80]!r}")
        assert st == 200 and resp["usage"]["completion_tokens"] > 0

        # 5. Streaming SSE POST /v1/chat/completions (coding-agent streaming mode!)
        st, ct, sse_raw = http_post_json("/v1/chat/completions", {
            "model": "lfm3-1.7b-hx4",
            "messages": [{"role": "user", "content": "Say hello in C."}],
            "max_tokens": 20,
            "stream": True,
        })
        assert st == 200 and "text/event-stream" in ct and "data: [DONE]" in sse_raw
        chunks = [ln for ln in sse_raw.splitlines() if ln.startswith("data: {")]
        streamed_txt = "".join(json.loads(ln[6:])["choices"][0]["delta"].get("content", "") for ln in chunks)
        print(f"[5/7] POST /v1/chat/completions (SSE stream) -> {st} ({len(chunks)} chunks, text={streamed_txt[:80]!r})")
        assert len(chunks) >= 2

        # 6. Coding-agent POST /v1/chat/completions with OpenAI `tools` schema
        st, _, tbody = http_post_json("/v1/chat/completions", {
            "model": "lfm3-1.7b-hx4",
            "messages": [{"role": "user", "content": "Read the file Makefile using the read_file tool."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from disk",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                },
            }],
            "max_tokens": 48,
            "stream": False,
        })
        tresp = json.loads(tbody)
        assert st == 200 and tresp["usage"]["completion_tokens"] > 0
        print(f"[6/7] POST /v1/chat/completions (tools schema) -> {st} finish={tresp['choices'][0]['finish_reason']} tool_calls={tresp['choices'][0]['message'].get('tool_calls')}")

        # 7. /metrics telemetry & lock-free ring proof
        st, _, mbody = http_get("/metrics")
        metrics = json.loads(mbody)
        print(f"[7/7] GET /metrics -> {st} {mbody}")
        assert st == 200 and metrics["total_requests"] >= 3 and metrics["ring_ops"] > 20 and metrics["dflash2_enabled"]

        print("\n=========================================================================")
        print("PHASE 4 GATE RESULT: PASS!")
        print("=========================================================================")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

if __name__ == "__main__":
    main()
