#!/usr/bin/env bash
# scripts/run_lint.sh — Blazing-fast parallel C11 formatter & cached static analysis
#   --format       : auto-format all C/H files with clang-format
#   --format-check : zero-diff formatting gate
#   --fast         : cppcheck + AST-only clang-tidy (skip symbolic CSA)
#   --no-cache     : disable .cache/lint incremental caching
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

NPROC="$(nproc 2>/dev/null || echo 4)"
C_FILES=(include/*.h host/*.c dsp/*.h dsp/*.c tests/*.c tests/pbt/*.c)
LINT_CACHE_DIR="${LINT_CACHE_DIR:-.cache/lint}"

FAST_MODE=0
USE_CACHE=1
ACTION="lint"

for arg in "$@"; do
    case "$arg" in
        --format)       ACTION="format" ;;
        --format-check) ACTION="format-check" ;;
        --fast)         FAST_MODE=1 ;;
        --no-cache)     USE_CACHE=0 ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

if [[ "$ACTION" == "format" ]]; then
    echo "[FORMAT] Running clang-format -i across ${#C_FILES[@]} C/H files..."
    printf '%s\n' "${C_FILES[@]}" | xargs -P "${NPROC}" -n 8 clang-format -i
    echo "[FORMAT] Done."
    exit 0
fi

if [[ "$ACTION" == "format-check" ]]; then
    echo "[FORMAT-CHECK] Verifying clang-format compliance across ${#C_FILES[@]} C/H files..."
    printf '%s\n' "${C_FILES[@]}" | xargs -P "${NPROC}" -n 8 clang-format --dry-run --Werror
    echo "[FORMAT-CHECK] PASS (0 formatting violations)"
    exit 0
fi

echo "=== [LINT 1/3] Generating build/compile_commands.json ==="
python3 scripts/gen_compile_commands.py

CPPCHECK_ARGS=(
    --std=c11
    --language=c
    -j"${NPROC}"
    -I include
    -DHEXREX_WITH_DFLASH2=1
    -U__ARM_NEON
    -UHEXREX_ENABLE_FASTRPC
    -U__HEXAGON_ARCH__
    --max-configs=2
    --enable=warning,performance,portability
    --error-exitcode=1
    --inline-suppr
    --suppress=missingIncludeSystem
    --suppress=unusedFunction
    --suppress=constParameterPointer
    --suppress=constVariablePointer
    --suppress=normalCheckLevelMaxBranches
    --quiet
)

if [[ "$USE_CACHE" -eq 1 ]]; then
    mkdir -p "${LINT_CACHE_DIR}/cppcheck"
    CPPCHECK_ARGS+=(--cppcheck-build-dir="${LINT_CACHE_DIR}/cppcheck")
fi

echo "=== [LINT 2/3] Parallel cppcheck (C11, -j${NPROC}, cache=${USE_CACHE}) ==="
cppcheck "${CPPCHECK_ARGS[@]}" \
    host/*.c tests/*.c tests/pbt/test_pbt_tsan.c tests/pbt/test_pbt_dflash2_boundary.c
echo "[PASS] cppcheck found 0 errors/warnings!"

TIDY_SRCS=(host/*.c tests/*.c tests/pbt/test_pbt_tsan.c tests/pbt/test_pbt_dflash2_boundary.c)
TIDY_MODE="full"
TIDY_EXTRA_ARGS=()
if [[ "${FAST_MODE}" -eq 1 ]]; then
    TIDY_MODE="fast"
    TIDY_EXTRA_ARGS=(--checks='-clang-analyzer-*')
fi

TIDY_CACHE_DIR="${LINT_CACHE_DIR}/clang-tidy"
if [[ "$USE_CACHE" -eq 1 ]]; then
    mkdir -p "${TIDY_CACHE_DIR}"
fi

# Sound per-TU content-hash runner: hashes clang-tidy version + .clang-tidy + raw source +
# full preprocessed translation unit (all transitive headers + macros). Any edit to a .c/.h
# or .clang-tidy automatically invalidates affected TUs.
LINT_ARCH="${HEXREX_LINT_ARCH:--march=x86-64-v4}"
export TIDY_MODE TIDY_CACHE_DIR USE_CACHE LINT_ARCH
export TIDY_META_HASH
TIDY_META_HASH="$({ clang-tidy --version; cat .clang-tidy; echo "$TIDY_MODE $LINT_ARCH"; } | sha256sum | awk '{print $1}')"

run_one_tidy() {
    local src="$1"
    local stamp=""
    if [[ "$USE_CACHE" -eq 1 ]]; then
        local tu_hash
        tu_hash="$({
            echo "$TIDY_META_HASH"
            cat "$src"
            clang -E -std=c11 -O2 "$LINT_ARCH" -pthread -Iinclude -DHEXREX_WITH_DFLASH2=1 "$src" 2>/dev/null
        } | sha256sum | awk '{print $1}')"
        stamp="${TIDY_CACHE_DIR}/${TIDY_MODE}_${tu_hash}.ok"
        if [[ -f "$stamp" ]]; then
            return 0
        fi
    fi

    if [[ "$TIDY_MODE" == "fast" ]]; then
        clang-tidy -p build --checks='-clang-analyzer-*' --quiet "$src" || return 1
    else
        clang-tidy -p build --quiet "$src" || return 1
    fi

    if [[ -n "$stamp" ]]; then
        : > "$stamp"
    fi
}
export -f run_one_tidy

echo "=== [LINT 3/3] Parallel clang-tidy (${TIDY_MODE}, -P ${NPROC}, cache=${USE_CACHE}, LPT-scheduled) ==="
ls -S "${TIDY_SRCS[@]}" | xargs -P "${NPROC}" -I{} bash -euo pipefail -c 'run_one_tidy "$@"' _ {}
echo "[PASS] clang-tidy (${TIDY_MODE}) found 0 errors/warnings across ${#TIDY_SRCS[@]} translation units!"
