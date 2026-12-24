#!/usr/bin/env bash
# Convert a local BF16 LFM3-1.7B checkpoint, calibrating on CPU before packing.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
src="${1:?supply a BF16 model directory}"
out="${2:?supply an output HXR path}"
threads="${3:-4}"
make -C "$root" -j"$threads" HOST_CC="${HOST_CC:-cc}" build/host/hexrex-{cli,quant}
tmp="$(mktemp -d "$(dirname "$out")/w4a8.XXXXXXXX")"
trap 'rm -rf "$tmp"' EXIT
"$root/build/host/hexrex-quant" --arch auto --mode bf16 --threads "$threads" --input "$src" --output "$tmp/bf16.hxr"
"$root/build/host/hexrex-cli" --cpu --threads "$threads" --model "$tmp/bf16.hxr" \
    --tokenizer "$src/tokenizer.json" --prompt "$(cat "$root/scripts/w4a8_calibration.txt")" \
    --calibrate-w4a8 "$tmp/activations.bin"
rm "$tmp/bf16.hxr"
"$root/build/host/hexrex-quant" --arch auto --mode w4a8 --threads "$threads" --input "$src" \
    --calibration "$tmp/activations.bin" --output "$tmp/target.hxr"
mv "$tmp/target.hxr" "$out"
