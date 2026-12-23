#!/usr/bin/env bash
# fold8.sh — One-command launcher for Samsung Galaxy Z Fold8 Ultra (Hexagon v81 NPU)
# Runs: Build -> ADB Smart Push -> Phase 0 Probe -> Phase 1/2/3 Benchmarks -> Phase 4 API Server
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/fold8_loop.sh" "$@"
