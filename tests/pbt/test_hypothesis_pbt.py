#!/usr/bin/env python3
"""
tests/pbt/test_hypothesis_pbt.py — Python Hypothesis Property-Based Testing
driving HEXREX's real C11 implementations (compiled with ASan+UBSan!) via ctypes.

Hunts real memory-safety, parser, UTF-8, infinite-loop, and state-machine bugs in:
  1. BPE Tokenizer (host/hexrex_tokenizer.c) — round-trip & fuzz over real LFM3 vocab
  2. HTTP/JSON & LFM3 <think>/<tool_call> Parser (host/hexrex_server.c) — fuzz + JSON validity
  3. .hxr Binary Container Parser (host/hexrex_hxr.c) — arbitrary corrupt binary files
  4. Bounded-RAM UFS LRU Cache (host/hexrex_ufs.c) — Hypothesis RuleBasedStateMachine!
"""
import ctypes
import json
import math
import os
import signal
import struct
import sys
import tempfile
import traceback

from hypothesis import given, settings, HealthCheck, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, rule, initialize

LIB_PATH = os.path.abspath("build/pbt/libhexrex_pbt.so")
TOK_PATH = "/home/antigravity/models/LFM3-1.7B/tokenizer.json"

lib = ctypes.CDLL(LIB_PATH)

# ---- C function signatures ----
lib.hexrex_tok_load.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
lib.hexrex_tok_load.restype  = ctypes.c_int
lib.hexrex_tok_free.argtypes = [ctypes.c_void_p]
lib.hexrex_tok_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool,
                                  ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
lib.hexrex_tok_encode.restype  = ctypes.c_int
lib.hexrex_tok_decode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
lib.hexrex_tok_decode.restype  = ctypes.c_void_p

libc = ctypes.CDLL(None)
libc.free.argtypes = [ctypes.c_void_p]

lib.hexrex_pbt_parse_chat.argtypes = [
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
lib.hexrex_pbt_parse_chat.restype = ctypes.c_int

lib.hexrex_pbt_extract_structured.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_char_p, ctypes.c_size_t,
]
lib.hexrex_pbt_extract_structured.restype = ctypes.c_int

lib.hexrex_pbt_f32_to_bf16.argtypes = [ctypes.c_uint32]
lib.hexrex_pbt_f32_to_bf16.restype  = ctypes.c_uint16
lib.hexrex_pbt_bf16_to_f32.argtypes = [ctypes.c_uint16]
lib.hexrex_pbt_bf16_to_f32.restype  = ctypes.c_uint32
lib.hexrex_pbt_f32_to_fp16.argtypes = [ctypes.c_uint32]
lib.hexrex_pbt_f32_to_fp16.restype  = ctypes.c_uint16
lib.hexrex_pbt_fp16_to_f32.argtypes = [ctypes.c_uint16]
lib.hexrex_pbt_fp16_to_f32.restype  = ctypes.c_uint32
lib.hexrex_pbt_hxr_hdr_size.restype  = ctypes.c_uint32
lib.hexrex_pbt_hxr_desc_size.restype = ctypes.c_uint32

# HXR open/close via opaque 4KB buffer
lib.hxr_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
lib.hxr_open.restype  = ctypes.c_int
lib.hxr_close.argtypes = [ctypes.c_void_p]

# UFS LRU cache via opaque 4KB buffer
lib.hexrex_ufs_cache_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t,
                                      ctypes.c_size_t, ctypes.c_bool]
lib.hexrex_ufs_cache_init.restype  = ctypes.c_int
lib.hexrex_ufs_cache_free.argtypes = [ctypes.c_void_p]
lib.hexrex_ufs_cache_read_copy.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                           ctypes.c_uint64, ctypes.c_void_p]
lib.hexrex_ufs_cache_read_copy.restype  = ctypes.c_int

class TimeoutErr(Exception):
    pass

def _alarm_handler(signum, frame):
    raise TimeoutErr("INFINITE LOOP DETECTED (timed out in 1s!)")

signal.signal(signal.SIGALRM, _alarm_handler)

def run_pbt_1_tokenizer():
    print("\n=== [PBT-1] Hypothesis BPE Tokenizer Fuzz, Round-Trip & Duplicate-ID ASan ===")
    # 1A: Synthetic duplicate-ID tokenizer.json (previously triggered Heap-Use-After-Free!)
    dup_tok_json = {
        "added_tokens": [
            {"id": 10, "content": "<|im_end|>"},
            {"id": 11, "content": "<|special_old|>"},
        ],
        "model": {
            "vocab": {
                "a": 0, "b": 1, "ab": 2,
                "<|im_end|>": 10,        # same-ID same-string duplicate
                "<|special_new|>": 11,   # same-ID DIFFERENT-string overwrite!
            },
            "merges": [["a", "b"]],
        },
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(dup_tok_json, tf)
        dup_path = tf.name
    try:
        dtok = ctypes.c_void_p(0)
        rc = lib.hexrex_tok_load(ctypes.byref(dtok), dup_path.encode())
        assert rc == 0 and dtok.value, "dup-ID tokenizer failed to load"
        buf_d = (ctypes.c_int32 * 64)()
        n = lib.hexrex_tok_encode(dtok, b"ab<|im_end|><|special_new|>", False, buf_d, 64)
        assert n == 3 and [buf_d[0], buf_d[1], buf_d[2]] == [2, 10, 11], f"dup-ID encode mismatch: {[buf_d[i] for i in range(max(n,0))]}"
        # Regression (Bug #23): \v (0x0b) and \f (0x0c) previously caused infinite loop in encode_plain_span!
        signal.alarm(1)
        n_ctrl = lib.hexrex_tok_encode(dtok, b"a\x0bb\x0ca\x0b\x0c", False, buf_d, 64)
        signal.alarm(0)
        assert n_ctrl >= 0, f"control-whitespace encode failed: {n_ctrl}"
        lib.hexrex_tok_free(dtok)
    finally:
        signal.alarm(0)
        os.unlink(dup_path)

    # 1B: Malformed tokenizer.json (must not infinite-loop!)
    for bad in [b'{"added_tokens":[}]}', b'{"model":{"vocab":{"a":}}}', b'{"model":{"merges":[}]}}']:
        with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as tf:
            tf.write(bad)
            bpath = tf.name
        try:
            signal.alarm(1)
            btok = ctypes.c_void_p(0)
            rc = lib.hexrex_tok_load(ctypes.byref(btok), bpath.encode())
            signal.alarm(0)
            if rc == 0 and btok.value:
                lib.hexrex_tok_free(btok)
        finally:
            signal.alarm(0)
            os.unlink(bpath)

    # 1C: Full real LFM3-1.7B tokenizer round-trip + small-cap truncation fuzz
    if not os.path.exists(TOK_PATH):
        print("  [SKIP] real tokenizer.json not found")
        return True
    tok = ctypes.c_void_p(0)
    rc = lib.hexrex_tok_load(ctypes.byref(tok), TOK_PATH.encode())
    assert rc == 0 and tok.value, f"hexrex_tok_load failed rc={rc}"
    buf = (ctypes.c_int32 * 4096)()

    specials = st.sampled_from(["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>"])
    text_strat = st.one_of(
        st.text(alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"), min_size=0, max_size=120),
        st.lists(st.one_of(specials, st.text(alphabet="abc123 \n\t\v\f\"'\\<>日本語🚀", min_size=0, max_size=20)), max_size=10).map("".join),
    )

    @settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(s=text_strat, small_cap=st.sampled_from([0, 1, 2, 5, 4096]))
    def check_tok(s, small_cap):
        b = s.encode("utf-8")
        signal.alarm(2)
        try:
            n = lib.hexrex_tok_encode(tok, b, False, buf, small_cap)
        finally:
            signal.alarm(0)
        if small_cap <= 0:
            assert n == -1, f"expected -1 for max_ids={small_cap}, got {n}"
            return
        assert 0 <= n <= small_cap, f"encode OOB count n={n} > cap={small_cap}"
        if small_cap == 4096 and n > 0:
            p = lib.hexrex_tok_decode(tok, buf, n)
            assert p, "decode returned NULL"
            dec = ctypes.string_at(p).decode("utf-8", errors="strict")
            libc.free(p)
            assert dec == s, f"roundtrip mismatch: {s!r} != {dec!r}"

    check_tok()
    lib.hexrex_tok_free(tok)
    print("  [PASS] Duplicate-ID ASan + malformed JSON + 250 Hypothesis BPE round-trip tests passed!")
    return True

def run_pbt_2_server_parsers():
    print("\n=== [PBT-2] Hypothesis Server JSON + <think>/<tool_call> Fuzzing ===")
    out_p = ctypes.create_string_buffer(65536)
    out_r = ctypes.create_string_buffer(16384)
    out_c = ctypes.create_string_buffer(16384)
    out_t = ctypes.create_string_buffer(32768)
    mt = ctypes.c_int(0)
    st_flag = ctypes.c_int(0)

    malformed_seeds = st.sampled_from([
        "{}",
        '{"messages":[]}',
        '{"messages":[}]}',
        '{"messages":["unterminated}',
        '{"messages":[{"role":"user","content":"hello\\u003cworld\\u3042\\uD83D\\uDE80"}]}',
        '{"messages":[{"role":"user","content":[{"type":"text","text":"hi "},{"type":"text","text":"there"}]}]}',
        '{"messages":[{"role":"user","content":"a\\"b\\\\c\\nd\\/e\\bf\\fg"}]}',
        '{"messages":[123, null, true, {"role":"user","content":"ok"}]}',
        '{"max_tokens": -5, "stream": true, "messages":[{"role":"user","content":"x"}]}',
        '{"max_tokens": 999999999, "messages":[{"role":"user","content":"x"}]}',
        '{"tools": [{"type":"function"}], "messages":[{"role":"user","content":"x"}]}',
        '{"a":"',
        '[[[{{{',
        '',
    ])
    json_strat = st.one_of(
        malformed_seeds,
        st.text(alphabet='{}[]":, \\ntrufalse0123456789-messagesrolecntx', min_size=0, max_size=120),
        st.dictionaries(
            st.sampled_from(["messages", "max_tokens", "stream", "tools", "model", "extra"]),
            st.one_of(
                st.integers(-10, 5000),
                st.booleans(),
                st.text(max_size=30),
                st.lists(st.dictionaries(st.sampled_from(["role", "content"]), st.text(max_size=40), max_size=3), max_size=4),
            ),
            max_size=5,
        ).map(json.dumps),
    )

    @settings(max_examples=500, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(body=json_strat)
    def check_parse_chat(body):
        b = body.replace("\x00", "").encode("utf-8")
        rc = lib.hexrex_pbt_parse_chat(b, out_p, len(out_p), ctypes.byref(mt), ctypes.byref(st_flag))
        assert rc != -99, f"INFINITE LOOP in parse_chat_request on input: {body!r}"
        if rc == 0:
            assert 1 <= mt.value <= 2048, f"invalid max_tokens={mt.value}"

    check_parse_chat()

    # Exact regression assertions for BUG #2, #3, #4
    for bad in [b"{}", b'{"messages":[]}', b'{"messages":[}]}', b'{"messages":["unterminated}']:
        rc = lib.hexrex_pbt_parse_chat(bad, out_p, len(out_p), ctypes.byref(mt), ctypes.byref(st_flag))
        assert rc == -1, f"Expected -1 on malformed/empty input {bad!r}, got rc={rc}"

    u_body = b'{"messages":[{"role":"user","content":"A\\u003cB\\u3042\\uD83D\\uDE80\\/"}]}'
    rc = lib.hexrex_pbt_parse_chat(u_body, out_p, len(out_p), ctypes.byref(mt), ctypes.byref(st_flag))
    got_p = out_p.value.decode("utf-8", errors="strict")
    assert rc == 0 and "A<Bあ🚀/" in got_p, f"Unicode/surrogate decode failed! got={got_p!r}"

    mp_body = b'{"messages":[{"role":"user","content":[{"type":"text","text":"Hello "},{"type":"text","text":"Fold8!"}]}]}'
    rc = lib.hexrex_pbt_parse_chat(mp_body, out_p, len(out_p), ctypes.byref(mt), ctypes.byref(st_flag))
    got_mp = out_p.value.decode("utf-8", errors="strict")
    assert rc == 0 and "Hello Fold8!" in got_mp, f"Multi-part content parse failed! got={got_mp!r}"

    # Regression: system + tools MUST inject tools inside existing system prompt, plus multi-turn tool_calls & role=tool!
    st_body = json.dumps({
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "stop": ["END", "STOP"],
        "presence_penalty": 0.2,
        "frequency_penalty": 0.3,
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Read foo.c"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"foo.c\",\"line\":10}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_0", "content": "int main(){}"},
        ],
    }).encode("utf-8")
    rc = lib.hexrex_pbt_parse_chat(st_body, out_p, len(out_p), ctypes.byref(mt), ctypes.byref(st_flag))
    got_st = out_p.value.decode("utf-8", errors="strict")
    assert rc == 0, f"system+tools+tool_calls failed rc={rc}"
    assert got_st.count("<|im_start|>system\n") == 1, f"Expected single merged system block: {got_st!r}"
    assert "Be terse." in got_st and "Available tools" in got_st and "read_file" in got_st
    assert "<tool_call><function=read_file><parameter=path>foo.c</parameter><parameter=line>10</parameter></function></tool_call>" in got_st
    assert "<tool_response>\nint main(){}\n</tool_response>" in got_st

    # 2B: Structured <think> + <tool_call> parser MUST ALWAYS emit valid JSON!
    tag_pieces = st.sampled_from([
        "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<function=run_cmd>", "<function=a\"b\\c>", "</function>",
        "<parameter=cmd>", "<parameter=k\nx>", "</parameter>",
        "hello", "\"quotes\"", "\\backslash\\", "\n", "\x01\x07", "日本語",
    ])
    struct_strat = st.lists(tag_pieces, min_size=0, max_size=25).map("".join)

    @settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(raw=struct_strat)
    def check_structured(raw):
        signal.alarm(1)
        try:
            n_tc = lib.hexrex_pbt_extract_structured(
                raw.encode("utf-8"),
                out_r, len(out_r), out_c, len(out_c), out_t, len(out_t)
            )
        finally:
            signal.alarm(0)
        assert n_tc >= 0
        if n_tc > 0:
            parsed = json.loads(out_t.value.decode("utf-8"))
            assert isinstance(parsed, list) and len(parsed) == n_tc
            for item in parsed:
                json.loads(item["function"]["arguments"])

    check_structured()
    print("  [PASS] 800 Hypothesis server JSON, Unicode surrogate, multi-part & <tool_call> tests passed!")
    return True

def run_pbt_3_hxr_corrupt():
    print("\n=== [PBT-3] Hypothesis Corrupt .hxr Binary Container Fuzzing (Real HXR1 Header Attacks) ===")
    hxr_buf = ctypes.create_string_buffer(4096)
    hdr_sz = lib.hexrex_pbt_hxr_hdr_size()
    desc_sz = lib.hexrex_pbt_hxr_desc_size()

    def make_hxr(num_tensors, desc_offset, desc_nbytes, payload_len=64):
        hdr = bytearray(hdr_sz)
        struct.pack_into("<IIII", hdr, 0, 0x31525848, 1, 1, num_tensors)
        desc = bytearray(desc_sz)
        desc[0:6] = b"weight"
        # offset is at desc_sz - 16, nbytes is at desc_sz - 8 (packed hxr_tensor_desc_t)
        struct.pack_into("<QQ", desc, desc_sz - 16, desc_offset, desc_nbytes)
        return bytes(hdr) + bytes(desc) + bytes(payload_len)

    # Targeted exploit payloads that previously passed hxr_open with OOB mmap pointers!
    malicious_cases = [
        ("num_tensors=0",           make_hxr(0, hdr_sz + desc_sz, 16)),
        ("num_tensors=0x10000000",  make_hxr(0x10000000, hdr_sz + desc_sz, 16)),
        ("OOB offset=0x7FFFFFFF",   make_hxr(1, 0x7FFFFFFF, 64)),
        ("OOB nbytes=0x7FFFFFFF",   make_hxr(1, hdr_sz + desc_sz, 0x7FFFFFFF)),
        ("64-bit wraparound",       make_hxr(1, 0xFFFFFFFFFFFFFFF0, 64)),
        ("overlap header/descs",    make_hxr(1, 0, 64)),
    ]
    for label, blob in malicious_cases:
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(blob)
            path = tf.name
        try:
            rc = lib.hxr_open(hxr_buf, path.encode(), True)
            assert rc != 0, f"SECURITY BUG: hxr_open accepted malicious .hxr ({label})!"
        finally:
            os.unlink(path)

    # Valid minimal HXR1 MUST still open cleanly!
    valid_blob = make_hxr(1, hdr_sz + desc_sz, 64, payload_len=64)
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(valid_blob)
        path = tf.name
    try:
        rc = lib.hxr_open(hxr_buf, path.encode(), True)
        assert rc == 0, f"Valid minimal HXR1 rejected with rc={rc}"
        lib.hxr_close(hxr_buf)
    finally:
        os.unlink(path)

    @settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(data=st.one_of(
        st.binary(min_size=0, max_size=512),
        st.binary(min_size=0, max_size=512).map(lambda b: b"HXR1\x01\x00\x00\x00" + b),
        st.tuples(
            st.integers(0, 100000),
            st.integers(0, (1 << 64) - 1),
            st.integers(0, (1 << 64) - 1),
        ).map(lambda t: make_hxr(t[0], t[1], t[2], 32)),
    ))
    def check_hxr(data):
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(data)
            path = tf.name
        try:
            rc = lib.hxr_open(hxr_buf, path.encode(), True)
            if rc == 0:
                lib.hxr_close(hxr_buf)
        finally:
            os.unlink(path)

    check_hxr()
    print("  [PASS] All 6 OOB/overflow HXR1 exploits rejected + 250 fuzz tests passed!")
    return True

def run_pbt_4_ufs_stateful():
    print("\n=== [PBT-4] Hypothesis Stateful RuleBasedStateMachine on UFS LRU Cache ===")
    SLAB = 256
    N_EXPERTS = 10

    class UfsCacheMachine(RuleBasedStateMachine):
        def __init__(self):
            super().__init__()
            self.tf = tempfile.NamedTemporaryFile(delete=False)
            self.ground_truth = {}
            for exp in range(N_EXPERTS):
                blob = bytes(((exp * 41 + i * 7) & 0xFF) for i in range(SLAB))
                self.tf.write(blob)
                self.ground_truth[exp] = blob
            self.tf.flush()
            self.fd = os.open(self.tf.name, os.O_RDONLY)
            self.cache_buf = ctypes.create_string_buffer(4096)
            self.out_buf = ctypes.create_string_buffer(SLAB)
            self.inited = False

        @initialize(num_slots=st.integers(min_value=1, max_value=6))
        def init_cache(self, num_slots):
            rc = lib.hexrex_ufs_cache_init(self.cache_buf, self.fd, SLAB, num_slots * SLAB, True)
            assert rc == 0
            self.inited = True

        @rule(exp=st.integers(min_value=0, max_value=N_EXPERTS - 1))
        def read_valid(self, exp):
            rc = lib.hexrex_ufs_cache_read_copy(self.cache_buf, 0, exp, exp * SLAB, self.out_buf)
            assert rc == 0
            assert self.out_buf.raw == self.ground_truth[exp], f"Corrupt slab returned for exp={exp}!"

        @rule(bad_exp=st.integers(min_value=N_EXPERTS + 1, max_value=N_EXPERTS + 5))
        def read_io_error(self, bad_exp):
            rc = lib.hexrex_ufs_cache_read_copy(self.cache_buf, 1, bad_exp, bad_exp * SLAB, self.out_buf)
            assert rc != 0

        def teardown(self):
            if self.inited:
                lib.hexrex_ufs_cache_free(self.cache_buf)
            os.close(self.fd)
            self.tf.close()
            os.unlink(self.tf.name)

    UfsCacheMachine.TestCase.settings = settings(max_examples=80, stateful_step_count=30, deadline=None)
    t = UfsCacheMachine.TestCase()
    t.runTest()
    print("  [PASS] 80 stateful UFS LRU cache runs (2,400 ops incl. I/O faults) passed!")
    return True

def run_pbt_5_ieee754_bf16_fp16():
    print("\n=== [PBT-5] Hypothesis Bit-Level IEEE-754 BF16 & FP16 Edge-Case Verification ===")
    # Explicit regression for BUG #9: 0x7FFFFFFF / 0xFFFFFFFF NaN must stay NaN (not wrap to -0.0!)
    for nan_bits in [0x7FC00000, 0x7FFFFFFF, 0x7F800001, 0xFFC00000, 0xFFFFFFFF]:
        bf = lib.hexrex_pbt_f32_to_bf16(nan_bits)
        assert (bf & 0x7F80) == 0x7F80 and (bf & 0x007F) != 0, f"BF16 lost NaN for 0x{nan_bits:08x}: got 0x{bf:04x}"
        fp = lib.hexrex_pbt_f32_to_fp16(nan_bits)
        assert (fp & 0x7C00) == 0x7C00 and (fp & 0x03FF) != 0, f"FP16 lost NaN for 0x{nan_bits:08x}: got 0x{fp:04x}"

    # Preserve +/-Inf and +/-0.0 in BF16
    assert lib.hexrex_pbt_f32_to_bf16(0x7F800000) == 0x7F80
    assert lib.hexrex_pbt_f32_to_bf16(0xFF800000) == 0xFF80
    assert lib.hexrex_pbt_f32_to_bf16(0x00000000) == 0x0000
    assert lib.hexrex_pbt_f32_to_bf16(0x80000000) == 0x8000

    # Exhaustive check of all 65,536 FP16 -> FP32 -> FP16 round-trips (finite non-NaN)
    for h in range(65536):
        f_bits = lib.hexrex_pbt_fp16_to_f32(h)
        exp = (h >> 10) & 0x1F
        mant = h & 0x3FF
        if exp < 31:
            h2 = lib.hexrex_pbt_f32_to_fp16(f_bits)
            assert h2 == h, f"FP16 roundtrip mismatch: 0x{h:04x} -> 0x{f_bits:08x} -> 0x{h2:04x}"
        elif mant != 0:
            h2 = lib.hexrex_pbt_f32_to_fp16(f_bits)
            assert (h2 & 0x7C00) == 0x7C00 and (h2 & 0x03FF) != 0

    # Exhaustive check of all 65,536 BF16 -> FP32 -> BF16 round-trips
    for b in range(65536):
        f_bits = lib.hexrex_pbt_bf16_to_f32(b)
        b2 = lib.hexrex_pbt_f32_to_bf16(f_bits)
        if (b & 0x7F80) == 0x7F80 and (b & 0x007F) != 0:
            assert (b2 & 0x7F80) == 0x7F80 and (b2 & 0x007F) != 0
        else:
            assert b2 == b, f"BF16 roundtrip mismatch: 0x{b:04x} -> 0x{f_bits:08x} -> 0x{b2:04x}"

    # Hypothesis random 32-bit float bit-patterns
    @settings(max_examples=1000, deadline=None)
    @given(u=st.integers(0, 0xFFFFFFFF))
    def check_u32(u):
        bf = lib.hexrex_pbt_f32_to_bf16(u)
        fp = lib.hexrex_pbt_f32_to_fp16(u)
        is_nan = (u & 0x7FFFFFFF) > 0x7F800000
        if is_nan:
            assert (bf & 0x7F80) == 0x7F80 and (bf & 0x007F) != 0
            assert (fp & 0x7C00) == 0x7C00 and (fp & 0x03FF) != 0
        else:
            # Sign bit preserved on all non-NaN inputs
            assert ((bf >> 15) & 1) == ((u >> 31) & 1)
            assert ((fp >> 15) & 1) == ((u >> 31) & 1)
            # FP16 never produces Inf (clamps finite to 65504 for HMX safety)
            assert (fp & 0x7FFF) <= 0x7BFF

    check_u32()
    print("  [PASS] All 65,536 FP16 + 65,536 BF16 exhaustive round-trips + 1,000 random f32 bit patterns passed!")
    return True

def main():
    print("=========================================================================")
    print("HEXREX Hypothesis Property-Based Testing Suite (ASan + UBSan C11 Library)")
    print("=========================================================================")
    failed = []
    for name, fn in [
        ("PBT-1 Tokenizer",       run_pbt_1_tokenizer),
        ("PBT-2 Server Parser",   run_pbt_2_server_parsers),
        ("PBT-3 HXR Corrupt",     run_pbt_3_hxr_corrupt),
        ("PBT-4 UFS Stateful",    run_pbt_4_ufs_stateful),
        ("PBT-5 IEEE754 BF16/16", run_pbt_5_ieee754_bf16_fp16),
    ]:
        try:
            fn()
        except Exception as e:
            print(f"  [BUG FOUND in {name}]: {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)
            failed.append(name)
    print("\n=========================================================================")
    if failed:
        print(f"BUGS FOUND IN: {', '.join(failed)}")
        sys.exit(1)
    else:
        print("ALL HYPOTHESIS + ASAN/UBSAN PBT SUITES PASSED WITH ZERO BUGS!")
        sys.exit(0)

if __name__ == "__main__":
    main()
