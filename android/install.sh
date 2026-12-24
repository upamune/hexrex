#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
package=com.upamune.hexrex
models=${HEXREX_MODEL_DIR:-build/fold8_models}
case "${1:-}" in
    --w4a8) target=lfm3-1.7b-w4a8.hxr ;;
    "") target=lfm3-1.7b-hx4-full.hxr ;;
    *) echo "Usage: android/install.sh [--w4a8]" >&2; exit 2 ;;
esac
files=("$models/hxr/$target" "$models/hxr/lfm3-dflash2-hx4.hxr" "$models/LFM3-1.7B/tokenizer.json")
for src in "${files[@]}"; do
    [[ -s "$src" ]] || { echo "Missing $src. See android/README.md." >&2; exit 1; }
done
adb install --no-incremental -r --user 0 build/chat/Hexrex.apk
adb shell "run-as $package mkdir -p files"
for src in "${files[@]}"; do
    name=$(basename "$src")
    hash=$(shasum -a256 "$src" | cut -d' ' -f1)
    current=$(adb shell "run-as $package sha256sum files/$name 2>/dev/null || true")
    if [[ "$current" == "$hash "* ]]; then echo "Ready: $name"; continue; fi
    cached=/data/local/tmp/hexrex/$name
    if [[ $(adb shell "sha256sum $cached 2>/dev/null || true") == "$hash "* ]]; then
        adb shell "cat $cached | run-as $package dd of=files/$name.part bs=1M"
    else
        adb shell -T "run-as $package dd of=files/$name.part bs=1M" <"$src"
    fi
    [[ $(adb shell "run-as $package sha256sum files/$name.part") == "$hash "* ]] || { echo "Checksum mismatch: $name"; exit 1; }
    adb shell "run-as $package chmod 600 files/$name.part && run-as $package mv files/$name.part files/$name"
done

# Select only after all three files match. Keep the other model for rollback.
if [[ "${1:-}" == --w4a8 ]]; then
    adb shell "run-as $package touch files/w4a8.enabled"
else
    adb shell "run-as $package rm -f files/w4a8.enabled"
fi
