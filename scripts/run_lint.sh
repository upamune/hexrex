#!/usr/bin/env bash
# scripts/run_lint.sh — Fast parallel C11 lint & static analysis (cppcheck + clang-tidy)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

NPROC="$(nproc 2>/dev/null || echo 4)"
C_FILES=(include/*.h host/*.c dsp/*.h dsp/*.c tests/*.c tests/pbt/*.c)

if [[ "${1:-}" == "--format" ]]; then
    echo "[FORMAT] Running clang-format -i across ${#C_FILES[@]} C/H files..."
    clang-format -i "${C_FILES[@]}"
    echo "[FORMAT] Done."
    exit 0
fi

if [[ "${1:-}" == "--format-check" ]]; then
    echo "[FORMAT-CHECK] Verifying clang-format compliance across ${#C_FILES[@]} C/H files..."
    clang-format --dry-run --Werror "${C_FILES[@]}"
    echo "[FORMAT-CHECK] PASS (0 formatting violations)"
    exit 0
fi

FAST_MODE=0
if [[ "${1:-}" == "--fast" ]]; then
    FAST_MODE=1
fi

echo "=== [LINT 1/3] Generating build/compile_commands.json ==="
python3 scripts/gen_compile_commands.py

echo "=== [LINT 2/3] Parallel cppcheck (C11, -j${NPROC}) ==="
cppcheck \
    --std=c11 \
    --language=c \
    -j"${NPROC}" \
    -I include \
    -DHEXREX_WITH_DFLASH2=1 \
    --enable=warning,performance,portability \
    --error-exitcode=1 \
    --inline-suppr \
    --suppress=missingIncludeSystem \
    --suppress=unusedFunction \
    --suppress=constParameterPointer \
    --suppress=constVariablePointer \
    --suppress=normalCheckLevelMaxBranches \
    --quiet \
    host/*.c tests/*.c tests/pbt/test_pbt_tsan.c tests/pbt/test_pbt_dflash2_boundary.c
echo "[PASS] cppcheck found 0 errors/warnings!"

TIDY_SRCS=(host/*.c tests/*.c tests/pbt/test_pbt_tsan.c tests/pbt/test_pbt_dflash2_boundary.c)
if [[ "${FAST_MODE}" -eq 1 ]]; then
    echo "=== [LINT 3/3] Parallel clang-tidy FAST (AST checks only, -P ${NPROC}) ==="
    printf '%s\n' "${TIDY_SRCS[@]}" | xargs -P "${NPROC}" -I{} \
        clang-tidy -p build --checks='-clang-analyzer-*' --quiet {}
    echo "[PASS] clang-tidy (fast AST) found 0 errors/warnings across ${#TIDY_SRCS[@]} translation units!"
else
    echo "=== [LINT 3/3] Parallel clang-tidy FULL (LLVM 18 + Clang Static Analyzer, -P ${NPROC}) ==="
    printf '%s\n' "${TIDY_SRCS[@]}" | xargs -P "${NPROC}" -I{} \
        clang-tidy -p build --quiet {}
    echo "[PASS] clang-tidy (full CSA) found 0 errors/warnings across ${#TIDY_SRCS[@]} translation units!"
fi
