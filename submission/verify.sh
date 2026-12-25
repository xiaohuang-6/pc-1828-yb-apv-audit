#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
if [[ "${1:-}" == "--tamper" ]]; then
  python3 -B "$SCRIPT_DIR/tamper_test.py"
else
  python3 -B "$SCRIPT_DIR/verify.py" "$@"
fi
