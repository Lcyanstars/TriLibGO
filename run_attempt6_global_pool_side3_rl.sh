#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CONFIG="python/rl/configs/attempt6_global_pool_side3_cpu_i5_12500h.json"

if [ -x "$ROOT/.conda/trilibgo-rl/bin/python" ]; then
    PYTHON_EXE="$ROOT/.conda/trilibgo-rl/bin/python"
elif [ -x "$ROOT/.conda/trilibgo-rl/python.exe" ]; then
    PYTHON_EXE="$ROOT/.conda/trilibgo-rl/python.exe"
else
    PYTHON_EXE="python3"
fi

echo "[TriLibGo] Attempt-6 Global-Pool Side-3 RL training"
echo "[TriLibGo] Config: $CONFIG"
echo "[TriLibGo] Checkpoints: keep latest iteration checkpoint plus best checkpoint"

if [ $# -eq 0 ]; then
    echo "[TriLibGo] Starting fresh run"
    "$PYTHON_EXE" -m python.rl.train --config "$CONFIG"
else
    echo "[TriLibGo] Resuming from: $1"
    "$PYTHON_EXE" -m python.rl.train --config "$CONFIG" --resume "$1"
fi
