#!/usr/bin/env bash
# scripts/ci_fast_apt.sh — Ultra-fast CI tool provisioning:
#   --ccache <bin_dir> : installs static ccache binary once (zero apt-get!)
#   [cmd:pkg | file:/path:pkg ...] : installs only missing Ubuntu packages,
#       using cached .deb archives (APT_DEB_CACHE_DIR) + dpkg --force-unsafe-io
#       to skip apt-get update & needrestart completely on warm runs.
set -euo pipefail

if [[ "${1:-}" == "--ccache" ]]; then
    BIN_DIR="${2:?missing bin_dir}"
    mkdir -p "$BIN_DIR"
    if [[ -x "${BIN_DIR}/ccache" ]]; then
        echo "[FAST-CCACHE] Restored static ccache from cache (${BIN_DIR}/ccache)."
        exit 0
    fi
    if command -v ccache >/dev/null 2>&1; then
        cp "$(command -v ccache)" "${BIN_DIR}/ccache"
        exit 0
    fi
    VER="4.10.2"
    URL="https://github.com/ccache/ccache/releases/download/v${VER}/ccache-${VER}-linux-x86_64.tar.xz"
    echo "[FAST-CCACHE] Downloading static ccache v${VER}..."
    TMPD="$(mktemp -d)"
    curl -fsSL "$URL" | tar -xJ -C "$TMPD"
    install -m 0755 "${TMPD}/ccache-${VER}-linux-x86_64/ccache" "${BIN_DIR}/ccache"
    rm -rf "$TMPD"
    echo "[FAST-CCACHE] Installed ${BIN_DIR}/ccache."
    exit 0
fi

missing=()
for spec in "$@"; do
    if [[ "$spec" == file:* ]]; then
        rest="${spec#file:}"
        fpath="${rest%%:*}"
        pkg="${rest#*:}"
        if [[ ! -e "$fpath" ]]; then
            missing+=("$pkg")
        fi
    else
        cmd="${spec%%:*}"
        pkg="${spec#*:}"
        if ! command -v "$cmd" >/dev/null 2>&1; then
            missing+=("$pkg")
        fi
    fi
done

if [[ "${#missing[@]}" -eq 0 ]]; then
    echo "[FAST-APT] All requested tools already preinstalled."
    exit 0
fi

# Fast path: warm .deb cache -> zero apt-get update, zero network, zero fsync/needrestart!
DEB_DIR="${APT_DEB_CACHE_DIR:-}"
if [[ -n "$DEB_DIR" ]]; then
    mkdir -p "$DEB_DIR"
    DEB_DIR="$(cd "$DEB_DIR" && pwd)"
fi
if [[ -n "$DEB_DIR" ]] && compgen -G "${DEB_DIR}/*.deb" >/dev/null 2>&1; then
    echo "[FAST-APT] Installing from cached .deb archives in ${DEB_DIR}..."
    if sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_SUSPEND=1 \
        dpkg --force-unsafe-io -i "${DEB_DIR}"/*.deb >/dev/null 2>&1; then
        echo "[FAST-APT] Installed from .deb cache (0s apt-get update)!"
        exit 0
    fi
    echo "[FAST-APT] Cached .deb install incomplete; falling back to fast apt-get..."
fi

echo "[FAST-APT] Installing missing packages: ${missing[*]}"
APT_UPDATE_OPTS=(
    -o Acquire::Languages=none
    -o Acquire::GzipIndexes=true
)
if [[ -f /etc/apt/sources.list.d/ubuntu.sources ]]; then
    sudo mkdir -p /tmp/ubuntu-apt
    sudo cp /etc/apt/sources.list.d/ubuntu.sources /tmp/ubuntu-apt/
    APT_UPDATE_OPTS+=(
        -o Dir::Etc::sourcelist=/dev/null
        -o Dir::Etc::sourceparts=/tmp/ubuntu-apt
        -o APT::Get::List-Cleanup=0
    )
fi

sudo apt-get update -qq "${APT_UPDATE_OPTS[@]}"

APT_INST_OPTS=(
    -y -qq --no-install-recommends
    -o DPkg::Options::="--force-unsafe-io"
    -o Dpkg::Use-Pty=0
)
if [[ -n "$DEB_DIR" ]]; then
    mkdir -p "${DEB_DIR}/partial"
    APT_INST_OPTS+=(
        -o Dir::Cache::archives="${DEB_DIR}"
        -o APT::Keep-Downloaded-Packages=true
    )
fi

sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_SUSPEND=1 \
    apt-get install "${APT_INST_OPTS[@]}" "${missing[@]}"
if [[ -n "$DEB_DIR" ]]; then
    sudo chown -R "$(id -u):$(id -g)" "$DEB_DIR" 2>/dev/null || true
    rm -rf "${DEB_DIR}/lock" "${DEB_DIR}/partial"
fi
