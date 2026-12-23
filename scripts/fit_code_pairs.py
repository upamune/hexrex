#!/usr/bin/env python3
"""Regenerate the Fold8 C draft prior on a provisioned device.

Deploy both HX4 models and the tokenizer with ./fold8.sh --fast --download --bench-only.
Run from the repo root with a single device selected by adb.
python3 scripts/fit_code_pairs.py > build/pairs.h && mv build/pairs.h include/hexrex_code_pairs.h
"""

import math
import shlex
import subprocess
import sys
import time
from collections import Counter, defaultdict

PROMPTS = [
    "Write a fast C matrix addition function.",
    "Write a fast C square root function.",
    "Write a fast C absolute sum function.",
    "Write a fast C vector subtraction function.",
    "Write a fast C standard deviation function.",
    "Write a fast C array comparison function.",
    "Write a fast C scalar multiplication function.",
    "Write a fast C vector normalization function.",
    "Write a fast C Euclidean distance function.",
    "Write a fast C minimum function.",
    "Write a fast C prefix sum function.",
    "Write a fast C polynomial evaluation function.",
    "Write a fast C moving average function.",
    "Write a fast C matrix transpose function.",
    "Write a fast C integer division function.",
    "Write a fast C vector cross product function.",
    "Write a fast C variance function.",
    "Write a fast C saturating addition function.",
    "Write a fast C linear interpolation function.",
    "Write a fast C magnitude function.",
    "Write a fast C elementwise multiplication function.",
    "Write a fast C harmonic mean function.",
    "Write a fast C weighted sum function.",
    "Write a fast C matrix inversion function.",
    "Write a C routine to reverse a linked list.",
    "How can I parse an IPv4 address in standard C?",
    "Implement a function that converts a decimal number to hexadecimal in C.",
    "Write an efficient C implementation of string length.",
    "Create a C function to remove consecutive duplicates from a sorted array.",
    "Give a C example that finds the most frequent byte in a file.",
    "Implement insertion sort in C for integers.",
    "Write a function in C for splitting a string at commas.",
    "How do you transpose a rectangular matrix in C?",
    "Write a C function to perform a binary search.",
    "Implement a circular buffer in portable C.",
    "Write an efficient routine to count the set bits of an unsigned integer in C.",
    "Write a C function to rotate an image 90 degrees.",
    "Write an example in C of finding the maximum element of a list.",
    "Implement a dynamic stack in C.",
    "Write a C function to test if a string is a palindrome.",
]


# Additional C function requests for the short phrase tables only.
FUNCTIONS = [
    "vector addition", "matrix multiplication", "array intersection", "Manhattan distance",
    "convolution", "vector scaling", "outer product", "array reversal",
    "maximum", "sine", "squared distance", "matrix subtraction",
    "mean absolute error", "array merge", "elementwise division", "vector length",
    "sum of absolute differences", "array concatenation", "median", "correlation",
    "matrix scaling", "geometric mean", "array equality", "pairwise maximum",
    "root mean square", "vector projection", "max pooling", "array copy",
    "linear convolution", "matrix determinant", "norm", "complex multiplication",
    "matrix vector multiplication", "mean squared error", "pairwise minimum", "array subtraction",
    "Chebyshev distance", "vector rotation", "prefix maximum", "array addition",
    "sum of squared differences", "tensor transpose", "reciprocal", "array multiplication",
    "autocorrelation", "linear search", "matrix norm", "array union",
    "vector division", "sum", "scalar addition", "elementwise subtraction",
    "square", "matrix comparison", "array interleave", "array minimum",
    "transpose multiplication", "bilinear interpolation", "vector comparison", "array scaling",
    "covariance", "matrix diagonal extraction", "cross correlation", "mean",
]


def device_output(prompt):
    root = "/data/local/tmp/hexrex"
    command = [
        "./hexrex-cli", "--require-dsp", "--model", "lfm3-1.7b-hx4-full.hxr",
        "--draft", "lfm3-dflash2-hx4.hxr", "--adaptive-tree", "--tree-nodes", "31",
        "--tokenizer", "tokenizer.json", "--chat", "--prompt", prompt,
        "--print-ids", "--max-tokens", "160",
    ]
    env = (
        f'cd {root} && export LD_LIBRARY_PATH="{root}/lib:/system/lib64:/vendor/lib64" '
        f'ADSP_LIBRARY_PATH="{root}/lib;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp" && '
    )
    result = subprocess.check_output(
        ["adb", "shell", env + shlex.join(command)], text=True, stderr=subprocess.STDOUT
    )
    ids, = [line[7:] for line in result.splitlines() if line.startswith("TOKENS:")]
    tokens = list(map(int, ids.split(",")))
    if len(tokens) != 160 or not all(0 <= tok < 128000 for tok in tokens):
        raise ValueError(f"Unexpected generation for {prompt!r}")
    return tokens


def collect():
    prompts = PROMPTS + [f"Write a fast C {name} function." for name in FUNCTIONS]
    for i, prompt in enumerate(prompts):
        if i:
            time.sleep(7)
        while True:
            status = subprocess.check_output(["adb", "shell", "dumpsys thermalservice"], text=True)
            level, = [int(s.split(":")[-1]) for s in status.splitlines() if s.strip().startswith("Thermal Status:")]
            if level <= 1:
                break
            time.sleep(10)
        print(i + 1, prompt, file=sys.stderr)
        yield device_output(prompt)


def phrase_tables(rows):
    """Train short continuations without changing the original 40-prompt prior."""
    frequency = Counter()
    followers = defaultdict(Counter)
    triples = defaultdict(Counter)
    for row in rows:
        frequency.update(row)
        for i in range(1, len(row)):
            for width in range(1, min(i, 5) + 1):
                followers[tuple(row[i - width:i])][row[i]] += 1
            if i >= 2 and i + 3 <= len(row):
                triples[tuple(row[i - 2:i])][tuple(row[i:i + 3])] += 1

    # Rare pairs must be reasonably frequent in both directions. Flag
    # which punctuation tokens can still follow an inserted word.
    terms = []
    phrases = []
    for key, choices in followers.items():
        if len(key) == 1 and frequency[key[0]] <= 64:
            for token, count in choices.items():
                if count < 2 or 16 * count < frequency[key[0]]:
                    continue
                if frequency[token] > 32 or 8 * count < frequency[token]:
                    continue
                after = followers.get((token,), {})
                mask = sum(1 << bit for bit, p in enumerate((20, 22, 39)) if after.get(p, 0) >= 2)
                terms.append((key[0], token, mask))

        if len(key) != 3:
            continue
        best = min(choices, key=lambda t: (-choices[t], t))
        count = choices[best]
        if count < 4 or (2 * count < sum(choices.values()) and count < 16):
            continue
        # Unroll up to four more majority predictions at calibration time.
        path = [best]
        while len(path) < 5:
            history = key + tuple(path)
            for width in range(min(len(history), 5), 2, -1):
                votes = followers.get(history[-width:])
                if not votes:
                    continue
                token = min(votes, key=lambda t: (-votes[t], t))
                if votes[token] >= 2 and 2 * votes[token] >= sum(votes.values()):
                    path.append(token)
                    break
            else:
                break
        phrases.append((*reversed(key), *path, *([-1] * (5 - len(path)))))

    # When only two draft tokens are available, require a repeated
    # three-token continuation with consistent second and third tokens.
    for key, paths in triples.items():
        choices = followers[key]
        for path in sorted(paths, key=lambda seq: (-paths[seq], seq))[:3]:
            count = paths[path]
            first = choices[path[0]]
            consistent = count == first and 3 * count >= sum(choices.values())
            if count >= 2 and (consistent or (count >= 5 and 3 * count >= first)):
                phrases.append((*reversed(key), -1, *path, -1, -1))
    return sorted(terms), sorted(phrases, key=lambda entry: entry[:3])


def print_phrases(rows):
    terms, phrases = phrase_tables(rows)
    print("""
/* Candidate terms with a mask for trailing comma, period and question mark. */
static const struct {
    int32_t prev, next;
    uint32_t punctuation;
} df2_code_terms[] = {
    // clang-format off""")
    for i in range(0, len(terms), 5):
        print("    " + " ".join(f"{{{a}, {b}, {mask}}}," for a, b, mask in terms[i:i + 5]))
    print("""    // clang-format on
};

/* Three tokens (newest first), then up to five proposals. -1 pads both fields. */
static const int32_t df2_code_phrases[][8] = {
    // clang-format off""")
    for entry in phrases:
        print("    {" + ", ".join(map(str, entry)) + "},")
    print("""    // clang-format on
};""")


def header(sequences):
    sequences = list(sequences)
    if len(sequences) != len(PROMPTS) + len(FUNCTIONS):
        raise ValueError("Incomplete calibration corpus")
    counts = Counter()
    pairs = Counter()
    suffixes = defaultdict(Counter)
    for row in sequences[:len(PROMPTS)]:
        for width in (4, 5):
            for i in range(width, len(row)):
                key = tuple(reversed(row[i - width:i]))
                suffixes[key][row[i]] += 1
        counts.update(row[:-1])
        pairs.update(zip(row, row[1:]))
    entries = []
    for (prev, tok), count in sorted(pairs.items()):
        if count >= 2:
            bonus = 1.75 * math.sqrt(count / (counts[prev] + 2))
            entries.append(f"{{{prev}, {tok}, {bonus:.10f}f}},")
    print("""/* Generated by scripts/fit_code_pairs.py. Sorted by predecessor, then successor. */
#ifndef HEXREX_CODE_PAIRS_H
#define HEXREX_CODE_PAIRS_H

#include <stdint.h>

static const struct {
    int32_t prev, next;
    float bonus;
} df2_code_pairs[] = {
    // clang-format off""")
    for i in range(0, len(entries), 3):
        print("    " + " ".join(entries[i:i + 3]))
    print("""    // clang-format on
};

/* Five draft tokens, newest first (-1 pads four-token keys).
 * Column 6 is the majority vote, columns 7 and 8 are phrase candidates.
 * Negative IDs indicate empty slots. */
static const int32_t df2_code_suffixes[][8] = {
    // clang-format off""")
    entries = []
    for key, choices in suffixes.items():
        total = sum(choices.values())
        if total < 2:
            continue
        top = sorted(choices, key=lambda t: (-choices[t], t))[:2]
        majority = top[0] if len(key) == 5 and 2 * choices[top[0]] >= total else -1
        # Shorter matches need stronger evidence. Add eight to the
        # denominator to penalize rarely observed continuations.
        factor = 7 if len(key) == 5 else 4
        phrase = [t for t in top if total >= 4 and factor * choices[t] >= total + 8]
        if majority < 0 and not phrase:
            continue
        padded = key if len(key) == 5 else (*key, -1)
        entries.append((*padded, majority, *phrase, *([-1] * (2 - len(phrase)))))
    for entry in sorted(entries):
        print("    {" + ", ".join(map(str, entry)) + "},")
    print("""    // clang-format on
};""")
    print_phrases(sequences)
    print("\n#endif")


if __name__ == "__main__":
    header(collect())
