#!/usr/bin/env bash
# scripts/ci_fast_apt.sh — Install only missing Ubuntu packages while skipping slow third-party PPAs.
set -euo pipefail

missing=()
for spec in "$@"; do
    cmd="${spec%%:*}"
    pkg="${spec#*:}"
    if ! command -v "$cmd" >/dev/null 2>&1; then
        missing+=("$pkg")
    fi
done

if [[ "${#missing[@]}" -eq 0 ]]; then
    echo "[FAST-APT] All requested tools already preinstalled."
    exit 0
fi

echo "[FAST-APT] Installing missing packages: ${missing[*]}"
if [[ -f /etc/apt/sources.list.d/ubuntu.sources ]]; then
    sudo mkdir -p /tmp/ubuntu-apt
    sudo cp /etc/apt/sources.list.d/ubuntu.sources /tmp/ubuntu-apt/
    sudo apt-get update -qq \
        -o Dir::Etc::sourcelist=/dev/null \
        -o Dir::Etc::sourceparts=/tmp/ubuntu-apt \
        -o APT::Get::List-Cleanup=0
else
    sudo apt-get update -qq
fi

sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "${missing[@]}"
