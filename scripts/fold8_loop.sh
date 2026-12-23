#!/usr/bin/env bash
# scripts/fold8_loop.sh — Phase 0..4 Galaxy Z Fold8 Ultra (Hexagon v81)
# Automated Build -> Transfer -> Execute -> Measure (tok/s, Peak RSS, Thermal) Loop
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_DIR="/data/local/tmp/hexrex"
MODE="${1:-probe}"

echo "[FOLD8 LOOP] Mode: $MODE"
echo "[FOLD8 LOOP] Step 1: Cross-compiling Hexagon v81 skel + Android ARM64 binaries..."
make -C "$ROOT" android-all

echo "[FOLD8 LOOP] Step 2: Checking ADB device connection..."
ADB_DEVS="$(adb devices | awk 'NR>1 && $2=="device" {print $1}')"
if [[ -z "$ADB_DEVS" ]]; then
    echo "--------------------------------------------------------------------"
    echo "[BLOCKER] No physical Samsung Galaxy Z Fold8 Ultra attached via ADB."
    echo "Binaries are compiled and ready to deploy:"
    ls -lh "$ROOT/build/hexagon/libhexrex_skel.so" "$ROOT/build/android/hexrex-"* 2>/dev/null || true
    echo ""
    echo "To execute on your Fold8 Ultra:"
    echo "  1. Enable USB Debugging (or Wireless ADB: adb connect <IP>:<PORT>)"
    echo "  2. Re-run: ./scripts/fold8_loop.sh $MODE"
    echo "--------------------------------------------------------------------"
    exit 2
fi

DEV="$(echo "$ADB_DEVS" | head -n 1)"
echo "[FOLD8 LOOP] Connected device: $DEV"
adb -s "$DEV" shell "getprop ro.product.model; getprop ro.soc.model; getprop ro.build.version.release; uname -m"

echo "[FOLD8 LOOP] Step 3: Pushing binaries to $REMOTE_DIR..."
adb -s "$DEV" shell "mkdir -p $REMOTE_DIR/lib"
adb -s "$DEV" push "$ROOT/build/hexagon/libhexrex_skel.so" "$REMOTE_DIR/lib/"
adb -s "$DEV" push "$ROOT/build/android/hexrex-probe" "$REMOTE_DIR/"
for bin in hexrex-cli hexrex-server hexrex-quant hexrex-qwen4; do
    if [[ -f "$ROOT/build/android/$bin" ]]; then
        adb -s "$DEV" push "$ROOT/build/android/$bin" "$REMOTE_DIR/"
    fi
done
adb -s "$DEV" shell "chmod +x $REMOTE_DIR/hexrex-*"

echo "[FOLD8 LOOP] Step 4: Executing on Hexagon v81 CDSP (Unsigned PD, unrooted)..."
DSP_ENV="ADSP_LIBRARY_PATH=\"$REMOTE_DIR/lib;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp\" LD_LIBRARY_PATH=\"$REMOTE_DIR/lib:/vendor/lib64\""

case "$MODE" in
    probe)
        adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-probe --soak 50"
        ;;
    server)
        shift || true
        adb -s "$DEV" forward tcp:8080 tcp:8080
        adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-server --host 127.0.0.1 --port 8080 $*"
        ;;
    qwen4)
        shift || true
        adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-qwen4 $*"
        ;;
    *)
        shift || true
        adb -s "$DEV" shell "$DSP_ENV $REMOTE_DIR/hexrex-cli $*"
        ;;
esac
