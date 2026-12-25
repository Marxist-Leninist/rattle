#!/bin/bash
set -euo pipefail
cd /workspace/dot-w128-repair-20261225
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/venv/main/bin/python
for pair in 'diffusion_1pass_stable schedule' 'diffusion_2pass_stable anchor' 'diffusion_1pass_stable anchor' 'diffusion_2pass_stable schedule'; do
  read -r arm cand <<< "$pair"; out="results_pilot/${arm}-${cand}-6201.json"; test ! -e "$out"
  echo "BEGIN $arm $cand $(date -u +%FT%TZ)"
  timeout 150s "$PY" -B train_k32_v2.py --arm "$arm" --candidate "$cand" --seed 6201 --depth 32 --width 128 --hidden 256 --wall-target 30 --inclusive-target 120 --probe-seconds 15 --max-steps 20000 --lr .0003 --weight-decay .01 --head-max-norm 10 --out "$out"
  echo "END $arm $cand $(date -u +%FT%TZ)"
done
sha256sum results_pilot/*.json results_pilot/*.pt > results_pilot/SHA256SUMS
