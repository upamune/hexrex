#!/usr/bin/env python3
"""
scripts/gen_compile_commands.py — Instant (<20ms) compile_commands.json generator
for clang-tidy / IDE LSP (clangd) with zero external dependencies (no Bear needed).
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "build", "compile_commands.json")

LINT_ARCH = os.environ.get("HEXREX_LINT_ARCH", "-march=x86-64-v4")

COMMON_HOST_FLAGS = [
    "clang", "-std=c11", "-O2", LINT_ARCH,
    "-Wall", "-Wextra", "-Wno-unused-parameter",
    "-pthread", "-Iinclude", "-DHEXREX_WITH_DFLASH2=1",
]

entries = []

for pattern in ("host/*.c", "tests/*.c", "tests/pbt/*.c"):
    for rel in sorted(glob.glob(os.path.join(ROOT, pattern))):
        rel_path = os.path.relpath(rel, ROOT)
        if rel_path.endswith("pbt_server_shim.c"):
            # Wrapper that #includes host/hexrex_server.c directly; server is linted directly
            continue
        entries.append({
            "directory": ROOT,
            "file": rel_path,
            "arguments": COMMON_HOST_FLAGS + ["-c", rel_path, "-o", f"/tmp/{os.path.basename(rel_path)}.o"],
        })

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(entries, f, indent=2)
print(f"[LINT] Generated {OUT} ({len(entries)} translation units)")
