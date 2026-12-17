#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_CODE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Load optional local machine overrides if present (ignored by Git)
if [ -f "${DEFAULT_CODE_DIR}/.env.local" ]; then
  set -a
  source "${DEFAULT_CODE_DIR}/.env.local"
  set +a
fi

export CODE_DIR="${CODE_DIR:-$DEFAULT_CODE_DIR}"
export NVME="${NVME:-$CODE_DIR}"
export HF_HOME="${HF_HOME:-$NVME/.hf_cache}"
export TMPDIR="${TMPDIR:-$NVME/.tmp}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="${CODE_DIR}:${PYTHONPATH:-}"
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"

mkdir -p "$NVME/data" "$NVME/db" "$NVME/runs" "$NVME/cache" "$NVME/models" "$HF_HOME" "$TMPDIR"
