#!/bin/bash
set -euo pipefail
cd /workspace/dot-w128-repair-20261225
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/venv/main/bin/python
# Frozen after the four 30s dev-only pilot arms, no test eval.
for pair in 'diffusion_1pass_stable 6201' 'diffusion_2pass_stable 6201' 'diffusion_2pass_stable 6202' 'diffusion_1pass_stable 6202' 'diffusion_1pass_stable 6203' 'diffusion_2pass_stable 6203'; do
  read -r arm seed <<< "$pair"; out="results_anchor_confirm/${arm}-anchor-${seed}.json"; test ! -e "$out"
  echo "BEGIN $arm $seed $(date -u +%FT%TZ)"
  timeout 250s "$PY" -B train_k32_v2.py --arm "$arm" --candidate anchor --seed "$seed" --depth 32 --width 128 --hidden 256 --wall-target 60 --inclusive-target 180 --probe-seconds 15 --max-steps 20000 --lr .0003 --weight-decay .01 --head-max-norm 10 --out "$out"
  echo "END $arm $seed $(date -u +%FT%TZ)"
done
sha256sum results_anchor_confirm/*.json results_anchor_confirm/*.pt > results_anchor_confirm/SHA256SUMS
