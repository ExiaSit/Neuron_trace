#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OPENBLAS_NUM_THREADS=${V084_THREADS:-1} OMP_NUM_THREADS=${V084_THREADS:-1} MKL_NUM_THREADS=${V084_THREADS:-1}
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export nnUNet_compile=false
exec "${V084_PYTHON:-python3}" "$root/run_pipeline.py" "$@"
