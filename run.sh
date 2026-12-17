#!/usr/bin/env bash
# Deterministic one-command clinical term mapping:
# Usage: bash run.sh /abs/input.csv /abs/output.csv
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/scripts/env.sh"

IN_CSV="${1:?Usage: bash run.sh <input.csv> <output.csv>}"
OUT_CSV="${2:?Usage: bash run.sh <input.csv> <output.csv>}"

cd "$CODE_DIR"
$PYTHON_BIN -m src.cli_predict "$IN_CSV" "$OUT_CSV"
