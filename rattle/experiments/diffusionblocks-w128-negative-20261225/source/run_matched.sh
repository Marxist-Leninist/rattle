#!/usr/bin/env bash
set -euo pipefail
cd /workspace/dot-w128-k32-20261225
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/venv/main/bin/python
run(){ arm=$1; seed=$2; out="results_w128/w128-k32-${arm}-${seed}.json"; [ ! -e "$out" ]; echo "BEGIN $arm $seed $(date -u +%FT%TZ)"; timeout 250s "$PY" -B train_k32_v2.py --arm "$arm" --seed "$seed" --depth 32 --width 128 --hidden 256 --wall-target 60 --inclusive-target 180 --probe-seconds 15 --max-steps 20000 --lr 0.0003 --weight-decay 0.01 --head-max-norm 10 --out "$out"; echo "END $arm $seed $(date -u +%FT%TZ)"; }
run standard 6201
run loop 6201
run diffusion_1pass_stable 6201
run diffusion_2pass_stable 6201
run loop 6202
run diffusion_2pass_stable 6202
run standard 6202
run diffusion_1pass_stable 6202
run diffusion_1pass_stable 6203
run standard 6203
run diffusion_2pass_stable 6203
run loop 6203
sha256sum results_w128/*.json results_w128/*.pt > results_w128/SHA256SUMS
sha256sum -c results_w128/SHA256SUMS
