#!/usr/bin/env bash
# Single-GPU locked runner with nice and thread caps
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

LOG="${1:?Usage: run_gpu.sh <logfile> <cmd...>}"
shift
mkdir -p "$(dirname "$LOG")"
exec flock /tmp/omega_gpu.lock nice -n 10 "$@" > "$LOG" 2>&1
