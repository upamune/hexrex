#!/usr/bin/env bash
# scripts/fold8_loop.sh — One-Command Galaxy Z Fold8 Ultra (Hexagon v81) Runner
#
# Usage:
#   ./fold8.sh                     # Full auto pipeline: Build -> Push -> Probe -> Bench -> API Server
#   ./fold8.sh --bench-only        # Build -> Push -> Probe -> Bench + Soak (exit after report)
#   ./fold8.sh --download          # Also auto-download & HX4-quantize LFM3-1.7B + DFlash2 if missing
#   ./fold8.sh --connect IP:PORT   # Auto Wireless ADB connect before running
#   ./fold8.sh probe               # Phase 0 hardware probe only
#   ./fold8.sh cli [args...]       # Run hexrex-cli directly on Fold8 Ultra
#   ./fold8.sh qwen4 [args...]     # Run hexrex-qwen4 directly on Fold8 Ultra
#   ./fold8.sh server [args...]    # Start hexrex-server directly on Fold8 Ultra
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_DIR="/data/local/tmp/hexrex"
PORT="${HEXREX_PORT:-8080}"
TREE_NODES="${HEXREX_TREE_NODES:-}"
ADAPTIVE=""
JA_DRAFT=""
LFM3_NAME=lfm3-1.7b-hx4.hxr
QUANT_EMBED=""
SOAK_RUNS="${HEXREX_SOAK:-3}"
AUTO_DOWNLOAD="${HEXREX_AUTO_DOWNLOAD:-0}"
BENCH_ONLY=0
SERVE_ONLY=0
W4A8=0
SKIP_BUILD=0
ADB_TARGET="${ADB_CONNECT:-}"
MODE="auto"
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
HEXREX — Galaxy Z Fold8 Ultra (Hexagon v81 NPU) One-Command Runner

Usage:
  ./fold8.sh [options]                 Run EVERYTHING (Build -> Push -> Probe -> Bench -> API Server)
  ./fold8.sh --bench-only              Build -> Push -> Probe -> Benchmarks/Soak, then exit
  ./fold8.sh --download                Auto-download & quantize LFM3-1.7B + DFlash2 if missing
  ./fold8.sh --fast --download         Separate fully quantized HX4 target, tree=15 (can change output)
  ./fold8.sh --w4a8 --download         Calibrated W4A8 target, HX4 head and draft, tree=33
  ./fold8.sh --serve-only              Deploy and start the server without benchmark warm-up
  ./fold8.sh --connect <IP>:<PORT>     Connect over Wireless ADB first
  ./fold8.sh --no-build                Reuse existing build/hexagon + build/android binaries
  ./fold8.sh --port <PORT>             Local/device HTTP server port (default: 8080)
  ./fold8.sh --tree-nodes <N>          DFlash2 speculative tree size (default: 33)
  ./fold8.sh --fast --adaptive-tree --ja-draft  Try Japanese greedy draft selection
  ./fold8.sh --fast --adaptive-tree    Choose the node count each cycle (cap: 31)
  ./fold8.sh --soak <N>                Thermal soak iterations for benchmark (default: 3)

Direct subcommands (still auto-builds & pushes binaries):
  ./fold8.sh probe                     Phase 0 CDSP/HMX/VTCM hardware probe (--soak 50)
  ./fold8.sh cli [args...]             Run hexrex-cli on Fold8 Ultra
  ./fold8.sh qwen4 [args...]           Run hexrex-qwen4 on Fold8 Ultra
  ./fold8.sh server [args...]          Start hexrex-server on Fold8 Ultra (forwards :8080)

Environment overrides:
  HEXREX_MODEL_DIR   Directory containing *.hxr / tokenizer.json (auto-searched if unset)
  ADB_CONNECT        Wireless ADB endpoint (<IP>:<PORT>)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --bench-only|--no-server|bench)
            BENCH_ONLY=1
            MODE="auto"
            shift
            ;;
        --serve-only)
            SERVE_ONLY=1
            shift
            ;;
        --w4a8)
            W4A8=1
            LFM3_NAME=lfm3-1.7b-w4a8.hxr
            shift
            ;;
        --fast)
            QUANT_EMBED=--quant-embed
            LFM3_NAME=lfm3-1.7b-hx4-full.hxr
            shift
            ;;
        --download)
            AUTO_DOWNLOAD=1
            shift
            ;;
        --no-build)
            SKIP_BUILD=1
            shift
            ;;
        --connect)
            ADB_TARGET="${2:-}"
            shift 2
            ;;
        --port)
            PORT="${2:-8080}"
            shift 2
            ;;
        --tree-nodes)
            TREE_NODES="${2:-33}"
            shift 2
            ;;
        --ja-draft)
            JA_DRAFT=--ja-draft
            shift
            ;;
        --adaptive-tree)
            ADAPTIVE=--adaptive-tree
            shift
            ;;
        --soak)
            SOAK_RUNS="${2:-3}"
            shift 2
            ;;
        auto|all)
            MODE="auto"
            shift
            ;;
        probe|cli|qwen4|server)
            MODE="$1"
            shift
            EXTRA_ARGS=("$@")
            break
            ;;
        *)
            echo "[ERROR] Unknown option: $1 (run with --help)" >&2
            exit 1
            ;;
    esac
done

if [[ "$W4A8" == 1 && -n "$QUANT_EMBED" ]] || [[ "$SERVE_ONLY" == 1 && ( "$BENCH_ONLY" == 1 || "$MODE" != auto ) ]]; then
    echo "[ERROR] Select one target (--fast or --w4a8) and one run mode." >&2
    exit 1
fi

if [[ -n "$ADAPTIVE" ]]; then
    TREE_NODES="${TREE_NODES:-31}"
    if [[ ! "$TREE_NODES" =~ ^([1-9]|[12][0-9]|3[01])$ ]]; then
        echo "[ERROR] --adaptive-tree accepts a --tree-nodes cap of 1 through 31." >&2
        exit 1
    fi
elif [[ -z "$TREE_NODES" ]]; then
    if [[ -n "$QUANT_EMBED" ]]; then TREE_NODES=15; else TREE_NODES=33; fi
fi

# Portable helpers (Linux & macOS Bash 3.2+ safe)
file_size() {
    if stat -c%s "$1" >/dev/null 2>&1; then
        stat -c%s "$1"
    else
        stat -f%z "$1"
    fi
}

host_cpus() {
    nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4
}

find_local_file() {
    local name="$1"
    shift
    local dir
    for dir in "$@"; do
        if [[ -n "$dir" && -f "$dir/$name" ]]; then
            echo "$dir/$name"
            return 0
        fi
    done
    return 1
}

find_local_glob() {
    local pattern="$1"
    shift
    local dir match
    for dir in "$@"; do
        if [[ -n "$dir" && -d "$dir" ]]; then
            match="$(find "$dir" -maxdepth 1 -type f -name "$pattern" 2>/dev/null | head -n 1 || true)"
            if [[ -n "$match" ]]; then
                echo "$match"
                return 0
            fi
        fi
    done
    return 1
}

remote_file_size() {
    local dev="$1"
    local rpath="$2"
    adb -s "$dev" shell "if [ -f '$rpath' ]; then stat -c %s '$rpath' 2>/dev/null || wc -c < '$rpath' 2>/dev/null || echo 0; else echo 0; fi" 2>/dev/null | tr -d '\r\n '
}

smart_push() {
    local dev="$1"
    local src="$2"
    local dst="$3"
    local lsz rsz
    lsz="$(file_size "$src")"
    rsz="$(remote_file_size "$dev" "$dst")"
    # Distinct calibration files produce equal-sized targets.
    if [[ "$rsz" == "$lsz" && "$W4A8" == 1 && "$dst" == "$REMOTE_DIR/$LFM3_NAME" ]]; then
        local local_hash remote_hash
        local_hash="$(shasum -a 256 "$src" | awk '{print $1}')"
        remote_hash="$(adb -s "$dev" shell "sha256sum '$dst'" | awk '{print $1}')"
        if [[ "$local_hash" != "$remote_hash" ]]; then rsz=0; fi
    fi
    if [[ "$rsz" == "$lsz" && "$lsz" != "0" ]]; then
        echo "  [SKIP] $(basename "$src") already on Fold8 Ultra ($((lsz / 1048576)) MiB, exact size match)"
    else
        echo "  [PUSH] $(basename "$src") ($((lsz / 1048576)) MiB) -> $dst"
        adb -s "$dev" push "$src" "$dst"
    fi
}

dump_cdsp_diagnostics() {
    local dev="$1"
    echo ""
    echo "================ CDSP / FastRPC Diagnostics (logcat) ================"
    adb -s "$dev" logcat -d -t 400 2>/dev/null | grep -iE "fastrpc|adsprpc|cdsp|hexrex|rpcmem|avc:.*dsp|qurt|skel" | tail -n 80 || true
    echo "====================================================================="
}

# Prepare report log (every line tee'd so one file captures the whole device session)
mkdir -p "$ROOT/build"
REPORT_TS="$(date +%Y%m%d_%H%M%S)"
REPORT_LOG="$ROOT/build/fold8_report_${REPORT_TS}.log"
if [[ -e "$REPORT_LOG" ]]; then REPORT_LOG="$ROOT/build/fold8_report_${REPORT_TS}_$$.log"; fi
ln -sf "$(basename "$REPORT_LOG")" "$ROOT/build/fold8_latest.log"
exec > >(tee -a "$REPORT_LOG") 2>&1

echo "========================================================================="
echo "HEXREX — Samsung Galaxy Z Fold8 Ultra (Hexagon v81 NPU) One-Shot Runner"
echo "Mode: $MODE | Report log: $REPORT_LOG"
echo "Target: $LFM3_NAME | DFlash2 tree: ${ADAPTIVE:+adaptive max }$TREE_NODES"
echo "========================================================================="

# ----------------------------------------------------------------------------
# Step 1: Cross-compile Hexagon v81 skel + Android ARM64 binaries (or reuse)
# ----------------------------------------------------------------------------
HEX_SKEL="$ROOT/build/hexagon/libhexrex_dsp_skel.so"
AND_PROBE="$ROOT/build/android/hexrex-probe"
SDK_ROOT="${HEXAGON_SDK_ROOT:-/home/antigravity/toolchains/6.7.0.0}"
NDK_ROOT="${ANDROID_NDK_HOME:-/opt/android-sdk/ndk/28.2.13676358}"

PREBUILT_TGZ="$ROOT/prebuilt/fold8-v81/hexrex-fold8-v81-prebuilt.tar.gz"
if [[ "$SKIP_BUILD" -eq 0 ]]; then
    if [[ -d "$SDK_ROOT" && -d "$NDK_ROOT" ]]; then
        echo "[1/6] Building Hexagon v81 skel + Android ARM64 binaries (-j$(host_cpus))..."
        make -C "$ROOT" -j"$(host_cpus)" android-all
    elif [[ -f "$PREBUILT_TGZ" && ( ! -f "$HEX_SKEL" || ! -f "$AND_PROBE" || "$PREBUILT_TGZ" -nt "$HEX_SKEL" || "$PREBUILT_TGZ" -nt "$AND_PROBE" ) ]]; then
        echo "[1/6] Hexagon SDK/NDK not found locally; extracting bundled Fold8 v81 binaries ($PREBUILT_TGZ)..."
        tar -xzf "$PREBUILT_TGZ" -C "$ROOT"
        touch "$HEX_SKEL" "$AND_PROBE"
        echo "  Extracted prebuilt build/hexagon/libhexrex_dsp_skel.so + build/android/hexrex-* OK."
    elif [[ -f "$HEX_SKEL" && -f "$AND_PROBE" ]]; then
        echo "[1/6] Hexagon SDK/NDK not found locally; reusing up-to-date prebuilt binaries in build/."
    else
        echo "[ERROR] Hexagon SDK ($SDK_ROOT) / Android NDK ($NDK_ROOT) not found and no prebuilt binaries found."
        echo "        Set HEXAGON_SDK_ROOT & ANDROID_NDK_HOME or run git pull to fetch prebuilt/fold8-v81/."
        exit 1
    fi
else
    echo "[1/6] Skipping build (--no-build); checking prebuilt binaries..."
    if [[ ! -f "$HEX_SKEL" || ! -f "$AND_PROBE" ]]; then
        if [[ -f "$PREBUILT_TGZ" ]]; then
            echo "  Extracting bundled Fold8 v81 binaries from $PREBUILT_TGZ..."
            tar -xzf "$PREBUILT_TGZ" -C "$ROOT"
            touch "$HEX_SKEL" "$AND_PROBE"
        else
            echo "[ERROR] Missing prebuilt $HEX_SKEL or $AND_PROBE."
            exit 1
        fi
    fi
fi

# ----------------------------------------------------------------------------
# Step 2: Check ADB & Device Connection
# ----------------------------------------------------------------------------
echo "[2/6] Checking ADB connection to Galaxy Z Fold8 Ultra..."
if ! command -v adb >/dev/null 2>&1 && [[ -x "$HOME/Library/Android/sdk/platform-tools/adb" ]]; then
    export PATH="$HOME/Library/Android/sdk/platform-tools:$PATH"
fi
if ! command -v adb >/dev/null 2>&1; then
    echo "[ERROR] 'adb' is not installed or not on PATH."
    echo "        Install Android platform-tools (e.g. 'sudo apt-get install adb' or 'brew install android-platform-tools')."
    exit 2
fi

if [[ -n "$ADB_TARGET" ]]; then
    echo "  Connecting Wireless ADB -> $ADB_TARGET"
    adb connect "$ADB_TARGET" || true
fi

ADB_RAW="$(adb devices | awk 'NR>1 && NF>=2 {print $1, $2}')"
ADB_DEVS="$(echo "$ADB_RAW" | awk '$2=="device" {print $1}')"
ADB_UNAUTH="$(echo "$ADB_RAW" | awk '$2=="unauthorized" {print $1}')"

if [[ -z "$ADB_DEVS" ]]; then
    echo "--------------------------------------------------------------------"
    if [[ -n "$ADB_UNAUTH" ]]; then
        echo "[ACTION REQUIRED] Device detected ($ADB_UNAUTH) but UNAUTHORIZED!"
        echo "  Unlock your Galaxy Z Fold8 Ultra and tap 'Allow USB debugging'."
    else
        echo "[BLOCKER] No physical Samsung Galaxy Z Fold8 Ultra attached via ADB."
        echo "Binaries are compiled and ready to deploy:"
        ls -lh "$ROOT/build/hexagon/libhexrex_dsp_skel.so" "$ROOT/build/android/hexrex-"* 2>/dev/null || true
        echo ""
        echo "Connect your Fold8 Ultra via USB (or Wireless ADB) and run ONE command:"
        echo "  ./fold8.sh"
        echo "  # or Wireless ADB: ./fold8.sh --connect <IP>:<PORT>"
    fi
    echo "--------------------------------------------------------------------"
    exit 2
fi

DEV="$(echo "$ADB_DEVS" | head -n 1)"
echo "  Connected device: $DEV"
adb -s "$DEV" shell '
    echo "  Model:   $(getprop ro.product.model) ($(getprop ro.product.device))"
    echo "  SoC:     $(getprop ro.soc.model) / $(getprop ro.board.platform) / $(uname -m)"
    echo "  Android: $(getprop ro.build.version.release) (API $(getprop ro.build.version.sdk))"
    echo "  RAM:     $(awk "/MemTotal|MemAvailable/ {printf \"%s %s %s  \", \$1, \$2, \$3}" /proc/meminfo)"
    echo "  Storage: $(df -h /data/local/tmp | awk "NR==2 {print \$4 \" free of \" \$2}")"
'

# ----------------------------------------------------------------------------
# Step 3: Push Hexagon v81 skel + ARM64 binaries
# ----------------------------------------------------------------------------
echo "[3/6] Deploying Hexagon v81 skel + ARM64 binaries -> $REMOTE_DIR..."
adb -s "$DEV" shell "mkdir -p $REMOTE_DIR/lib && rm -f $REMOTE_DIR/lib/libhexrex_skel.so"
adb -s "$DEV" push "$HEX_SKEL" "$REMOTE_DIR/lib/" >/dev/null
for bin in hexrex-probe hexrex-cli hexrex-server hexrex-quant hexrex-qwen4; do
    if [[ -f "$ROOT/build/android/$bin" ]]; then
        adb -s "$DEV" push "$ROOT/build/android/$bin" "$REMOTE_DIR/" >/dev/null
    fi
done
adb -s "$DEV" shell "chmod +x $REMOTE_DIR/hexrex-*"
# The ring worker is one long-running RPC. The stock 10 s watchdog
# terminates it mid-soak. Scope the override to these binaries only.
# The five-set test hit the old 15-minute limit during MT-Bench.
# Upgrade only our previous default and keep custom configurations intact.
adb -s "$DEV" shell "cd $REMOTE_DIR/lib || exit 1
    if [ ! -e hexrex-cli.debugconfig ]; then
        echo rpctimeout=900000 > hexrex-cli.debugconfig || exit 1
    fi
    if [ ! -e hexrex-server.debugconfig ] || [ \"\$(cat hexrex-server.debugconfig)\" = rpctimeout=900000 ]; then
        echo rpctimeout=3600000 > hexrex-server.debugconfig || exit 1
    fi"
echo "  Deployed libhexrex_dsp_skel.so + ARM64 binaries OK."

# /system/lib64 MUST precede /vendor/lib64 on Android 15-17 so system liblog.so resolves system libc++.so
DSP_ENV="ADSP_LIBRARY_PATH=\"$REMOTE_DIR/lib;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp\" LD_LIBRARY_PATH=\"$REMOTE_DIR/lib:/system/lib64:/vendor/lib64\""

# Handle direct subcommands cleanly (backwards compatible)
case "$MODE" in
    probe)
        echo "[4/6] Running Phase 0 Hardware Probe on Hexagon v81 CDSP..."
        set +e
        adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-probe --require-dsp --soak 50"
        rc=$?
        set -e
        if [[ $rc -ne 0 ]]; then
            echo "[FAIL] Phase 0 hexrex-probe failed (rc=$rc)."
            dump_cdsp_diagnostics "$DEV"
            exit $rc
        fi
        exit 0
        ;;
    cli)
        adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-cli ${EXTRA_ARGS[*]:-}"
        exit $?
        ;;
    qwen4)
        adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-qwen4 ${EXTRA_ARGS[*]:-}"
        exit $?
        ;;
    server)
        adb -s "$DEV" forward "tcp:$PORT" "tcp:$PORT"
        trap 'adb -s "$DEV" shell "pkill -f hexrex-server" >/dev/null 2>&1 || true' INT TERM EXIT
        adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-server --host 127.0.0.1 --port $PORT ${EXTRA_ARGS[*]:-}"
        exit $?
        ;;
esac

# ----------------------------------------------------------------------------
# Step 4: Phase 0 Hardware Probe (Unsigned PD, 8 MiB VTCM, HMX, Thermal Soak)
# ----------------------------------------------------------------------------
echo ""
echo "[4/6] Phase 0: Verifying Hexagon v81 CDSP (Unsigned PD, 8 MiB VTCM, HMX, Soak)..."
set +e
PROBE_OUT="$(adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-probe --require-dsp --soak 50" 2>&1)"
PROBE_RC=$?
set -e
echo "$PROBE_OUT"

if [[ $PROBE_RC -ne 0 ]] || echo "$PROBE_OUT" | grep -q "Host Loopback"; then
    echo "[FAIL] Phase 0 hexrex-probe did not pass on Hexagon v81 CDSP (rc=$PROBE_RC)."
    dump_cdsp_diagnostics "$DEV"
    echo "[LOG] Full report saved to: $REPORT_LOG"
    exit "$((PROBE_RC == 0 ? 2 : PROBE_RC))"
fi

# ----------------------------------------------------------------------------
# Step 5: Auto-Discover / Auto-Quantize / Smart-Push Models (Skip if already on device)
# ----------------------------------------------------------------------------
echo ""
echo "[5/6] Preparing models on Fold8 Ultra (auto-discover + skip if unchanged)..."
SEARCH_DIRS=(
    "${HEXREX_MODEL_DIR:-}"
    "${HEXREX_MODEL_DIR:+$HEXREX_MODEL_DIR/hxr}"
    "$ROOT/models/hxr"
    "$ROOT/models"
    "$HOME/models/hxr"
    "$HOME/models"
    "/home/antigravity/models/hxr"
    "/home/antigravity/models"
)
TOK_SEARCH_DIRS=(
    "${HEXREX_MODEL_DIR:+$HEXREX_MODEL_DIR/LFM3-1.7B}"
    "${HEXREX_MODEL_DIR:-}"
    "${HEXREX_MODEL_DIR:+$HEXREX_MODEL_DIR/hxr}"
    "$ROOT/models/hxr"
    "$ROOT/models/LFM3-1.7B"
    "$ROOT/models"
    "$HOME/models/LFM3-1.7B"
    "$HOME/models/hxr"
    "$HOME/models"
    "/home/antigravity/models/LFM3-1.7B"
    "/home/antigravity/models/hxr"
)

LFM3_LOCAL="$(find_local_file "$LFM3_NAME" "${SEARCH_DIRS[@]}" || true)"
DRAFT_LOCAL="$(find_local_file "lfm3-dflash2-hx4.hxr" "${SEARCH_DIRS[@]}" || true)"
TOK_LOCAL="$(find_local_file "tokenizer.json" "${TOK_SEARCH_DIRS[@]}" || true)"

# Optional auto-download & HX4 quantization when requested (--download) and not already on device
REMOTE_LFM3_SZ="$(remote_file_size "$DEV" "$REMOTE_DIR/$LFM3_NAME")"
if [[ "$AUTO_DOWNLOAD" -eq 1 && -z "$LFM3_LOCAL" && "$REMOTE_LFM3_SZ" == "0" ]]; then
    echo "  [--download] Preparing LiquidAI/LFM3-1.7B & LFM3-1.7B-DFlash2 for $LFM3_NAME..."
    DL_ROOT="${HEXREX_MODEL_DIR:-$ROOT/models}"
    mkdir -p "$DL_ROOT/hxr"
    if [[ ! -f "$DL_ROOT/LFM3-1.7B/tokenizer.json" || ! -f "$DL_ROOT/LFM3-1.7B/model.safetensors" ||
          ! -f "$DL_ROOT/LFM3-1.7B-DFlash2/model.safetensors" ]]; then
        python3 - "$DL_ROOT" <<'PYEOF'
import os, sys
from huggingface_hub import snapshot_download
root = sys.argv[1]
snapshot_download("LiquidAI/LFM3-1.7B", local_dir=os.path.join(root, "LFM3-1.7B"))
snapshot_download("LiquidAI/LFM3-1.7B-DFlash2", local_dir=os.path.join(root, "LFM3-1.7B-DFlash2"))
PYEOF
    fi
    if [[ "$(uname -s)" == "Darwin" ]]; then
        make -C "$ROOT" -j"$(host_cpus)" HOST_CC=cc build/host/hexrex-quant
    else
        make -C "$ROOT" -j"$(host_cpus)" build/host/hexrex-quant
    fi
    if [[ "$W4A8" == 1 ]]; then
        "$ROOT/scripts/quantize_w4a8.sh" "$DL_ROOT/LFM3-1.7B" "$DL_ROOT/hxr/$LFM3_NAME" "$(host_cpus)"
    else
        "$ROOT/build/host/hexrex-quant" --input "$DL_ROOT/LFM3-1.7B" --output "$DL_ROOT/hxr/$LFM3_NAME" --arch auto --mode hx4 $QUANT_EMBED --threads "$(host_cpus)"
    fi
    if [[ ! -f "$DL_ROOT/hxr/lfm3-dflash2-hx4.hxr" ]]; then
        "$ROOT/build/host/hexrex-quant" --input "$DL_ROOT/LFM3-1.7B-DFlash2" --output "$DL_ROOT/hxr/lfm3-dflash2-hx4.hxr" --arch auto --mode hx4 --threads "$(host_cpus)"
    fi
    LFM3_LOCAL="$DL_ROOT/hxr/$LFM3_NAME"
    DRAFT_LOCAL="$DL_ROOT/hxr/lfm3-dflash2-hx4.hxr"
    TOK_LOCAL="$DL_ROOT/LFM3-1.7B/tokenizer.json"
fi

if [[ ( -n "$QUANT_EMBED" || "$W4A8" == 1 ) && -z "$LFM3_LOCAL" && "$REMOTE_LFM3_SZ" == "0" ]]; then
    echo "[ERROR] Missing $LFM3_NAME. Re-run with --download."
    exit 1
fi
if [[ -n "$LFM3_LOCAL" ]]; then
    smart_push "$DEV" "$LFM3_LOCAL" "$REMOTE_DIR/$LFM3_NAME"
fi
if [[ -n "$DRAFT_LOCAL" ]]; then
    smart_push "$DEV" "$DRAFT_LOCAL" "$REMOTE_DIR/lfm3-dflash2-hx4.hxr"
fi
if [[ -n "$TOK_LOCAL" ]]; then
    smart_push "$DEV" "$TOK_LOCAL" "$REMOTE_DIR/tokenizer.json"
fi

# Optional Qwen4 + Engram auto-detect
QWEN4_LOCAL="$(find_local_glob "qwen4*.hxr" "${SEARCH_DIRS[@]}" || true)"
ENGRAM_LOCAL="$(find_local_glob "*.hxen" "${SEARCH_DIRS[@]}" || true)"
if [[ -n "$QWEN4_LOCAL" ]]; then
    smart_push "$DEV" "$QWEN4_LOCAL" "$REMOTE_DIR/$(basename "$QWEN4_LOCAL")"
fi
if [[ -n "$ENGRAM_LOCAL" ]]; then
    smart_push "$DEV" "$ENGRAM_LOCAL" "$REMOTE_DIR/$(basename "$ENGRAM_LOCAL")"
fi

HAS_REMOTE_LFM3="$(remote_file_size "$DEV" "$REMOTE_DIR/$LFM3_NAME")"
HAS_REMOTE_DRAFT="$(remote_file_size "$DEV" "$REMOTE_DIR/lfm3-dflash2-hx4.hxr")"
HAS_REMOTE_TOK="$(remote_file_size "$DEV" "$REMOTE_DIR/tokenizer.json")"
REMOTE_QWEN4="$(adb -s "$DEV" shell "ls $REMOTE_DIR/qwen4*.hxr 2>/dev/null | head -n 1" | tr -d '\r\n')"
REMOTE_ENGRAM="$(adb -s "$DEV" shell "ls $REMOTE_DIR/*.hxen 2>/dev/null | head -n 1" | tr -d '\r\n')"

# ----------------------------------------------------------------------------
# Step 6: Run Real-Weight Benchmarks (Phase 1, 2, 3) & Start Phase 4 Server
# ----------------------------------------------------------------------------
echo ""
echo "[6/6] Running on-device inference..."

# Observe Android's own thermal state between processes. Keep all three
# iterations in one CLI invocation so soak measurements stay continuous.
thermal_status() {
    adb -s "$DEV" shell dumpsys thermalservice | awk '
        /^Thermal Status:/ {status=$3; seen=1}
        /mValue=.*mName=SKIN,/ {skin=$0}
        END {if (seen) print status; if (skin) print skin}'
}

before_benchmark() {
    local reading status
    while true; do
        reading="$(thermal_status)"
        status="${reading%%$'\n'*}"
        echo "[THERMAL] Android status ${reading:-unavailable}"
        case "$status" in
            3|4|5|6) echo "[THERMAL] Cooling before next phase..."; sleep 15 ;;
            *) break ;;
        esac
    done
}

# Use the same prompt for both paths. Comparing token IDs catches stale
# embeddings even if every matrix microbenchmark in Phase 0 succeeds.
run_greedy() {
    local output
    output="$(adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-cli --require-dsp \
        --model $REMOTE_DIR/$LFM3_NAME --tokenizer $REMOTE_DIR/tokenizer.json \
        --print-ids --chat --prompt 'Write a fast C dot product function.' $1")" || {
        printf '%s\n' "$output"
        return 1
    }
    printf '%s\n' "$output"
    GREEDY_IDS="$(awk '/^TOKENS:[0-9,]+\r?$/ {sub(/^TOKENS:/, ""); sub(/\r$/, ""); print; exit}' <<<"$output")"
    if [[ -z "$GREEDY_IDS" ]]; then
        echo "[ERROR] Missing greedy token IDs"
        return 1
    fi
}

if [[ "$SERVE_ONLY" == 1 ]]; then
    if [[ "$HAS_REMOTE_LFM3" == 0 || "$HAS_REMOTE_TOK" == 0 ]]; then
        echo "[ERROR] Missing target or tokenizer. Re-run with --download." >&2
        exit 1
    fi
elif [[ "$HAS_REMOTE_LFM3" != "0" && "$HAS_REMOTE_TOK" != "0" ]]; then
    echo ""
    before_benchmark
    echo "--- [Phase 1] LFM3-1.7B Baseline ($LFM3_NAME, no drafter, 64 tok) ---"
    run_greedy "--max-tokens 64"
    BASELINE_IDS="$GREEDY_IDS"

    if [[ "$HAS_REMOTE_DRAFT" != "0" ]]; then
        echo ""
        before_benchmark
        echo "--- [Phase 2] LFM3-1.7B + DFlash2 (${ADAPTIVE:+adaptive max }tree=$TREE_NODES, greedy, 128 tok x $SOAK_RUNS soak runs) ---"
        run_greedy "--draft $REMOTE_DIR/lfm3-dflash2-hx4.hxr $ADAPTIVE $JA_DRAFT --tree-nodes $TREE_NODES --max-tokens 128 --soak $SOAK_RUNS"
        if [[ "$GREEDY_IDS," != "$BASELINE_IDS,"* ]]; then
            echo "[ERROR] DFlash2 greedy run 0 diverged from standalone token IDs"
            exit 1
        fi
        echo "[CHECK] Standalone vs DFlash2 greedy run 0: $(awk -F, '{print NF}' <<<"$BASELINE_IDS") token IDs match"

        echo ""
        before_benchmark
        echo "--- [Phase 2 Sampled] LFM3-1.7B + DFlash2 Zero-DRAM Top-64 (temp=0.7, top_k=40, top_p=0.9) ---"
        adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-cli --require-dsp \
            --model $REMOTE_DIR/$LFM3_NAME \
            --draft $REMOTE_DIR/lfm3-dflash2-hx4.hxr \
            --tokenizer $REMOTE_DIR/tokenizer.json \
            $ADAPTIVE --tree-nodes $TREE_NODES --temperature 0.7 --top-k 40 --top-p 0.9 --seed 42 --chat \
            --prompt 'Explain how Hexagon HMX systolic arrays work in two sentences.' \
            --max-tokens 64"
    else
        echo "  [INFO] lfm3-dflash2-hx4.hxr not found; skipping Phase 2 DFlash2 benchmark."
    fi
else
    echo "  [INFO] LFM3-1.7B .hxr / tokenizer.json not found locally or on device."
    echo "         Re-run with: ./fold8.sh --download   (or set HEXREX_MODEL_DIR=/path/to/hxr)"
fi

if [[ "$SERVE_ONLY" == 0 && -n "$REMOTE_QWEN4" ]]; then
    echo ""
    before_benchmark
    echo "--- [Phase 3] Qwen4-35B-A3B MoE (+ UFS Streaming, <= 6 GiB RAM ceiling) ---"
    ENGRAM_ARG=""
    if [[ -n "$REMOTE_ENGRAM" ]]; then
        ENGRAM_ARG="--engram $REMOTE_ENGRAM"
    fi
    adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-qwen4 \
        --model $REMOTE_QWEN4 $ENGRAM_ARG --max-tokens 32 --ram-budget-mb 2048"
fi

echo ""
echo "========================================================================="
echo "[THERMAL] Final Android status $(thermal_status)"
echo "Benchmark Report Saved: $REPORT_LOG"
echo "Latest Symlink:         $ROOT/build/fold8_latest.log"
echo "========================================================================="

if [[ "$BENCH_ONLY" -eq 0 && "$HAS_REMOTE_LFM3" != "0" && "$HAS_REMOTE_TOK" != "0" ]]; then
    before_benchmark
    DRAFT_ARG=""
    if [[ "$HAS_REMOTE_DRAFT" != "0" ]]; then
        DRAFT_ARG="--draft $REMOTE_DIR/lfm3-dflash2-hx4.hxr $ADAPTIVE $JA_DRAFT --tree-nodes $TREE_NODES"
    fi
    adb -s "$DEV" forward "tcp:$PORT" "tcp:$PORT"
    echo ""
    echo "[Phase 4] Starting on-device OpenAI API Server + Web UI on Fold8 Ultra..."
    echo "  Web UI:     http://127.0.0.1:$PORT"
    echo "  OpenAI API: http://127.0.0.1:$PORT/v1/chat/completions"
    echo "  Health:     http://127.0.0.1:$PORT/health"
    echo "  Press Ctrl+C to stop the server cleanly."
    echo ""
    trap 'echo ""; echo "[STOP] Stopping remote hexrex-server..."; adb -s "$DEV" shell "pkill -f hexrex-server" >/dev/null 2>&1 || true' INT TERM EXIT
    adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-server \
        --host 127.0.0.1 --port $PORT \
        --model $REMOTE_DIR/$LFM3_NAME $DRAFT_ARG \
        --tokenizer $REMOTE_DIR/tokenizer.json"
fi
