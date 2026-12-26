#!/usr/bin/env bash
# Run from a writable directory. Keep fresh captures apart from the original.
set -euo pipefail
: "${RATTLE_DENSE_SO:?set absolute path to librattle_adamw.so}"
: "${RATTLE_PAIRROWS_DIR:?set absolute directory containing librattle_factor.so}"
src="$(cd -- "$(dirname -- "$0")" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out="${1:-replay}"
mkdir -- "$out"
cd -- "$out"
for seed in 15321 15322 15323; do
  case "$seed" in
    15321) order=(numpy rattle c) ;;
    15322) order=(c rattle numpy) ;;
    15323) order=(rattle numpy c) ;;
  esac
  for arm in "${order[@]}"; do
    python3 -B "$src/replay.py" "$arm" "$seed" >> training.ndjson
  done
done
python3 -B "$src/check_results.py" training.ndjson
