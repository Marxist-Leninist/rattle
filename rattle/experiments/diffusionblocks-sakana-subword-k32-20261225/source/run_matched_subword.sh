#!/bin/bash
set -euo pipefail
cd /workspace/dot-sakana-subword-k32-20261225
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/venv/main/bin/python
run(){ arm=$1;seed=$2;time=$3;out="results_subword/$arm-$seed.json";test ! -e "$out";echo "BEGIN $arm $seed $(date -u +%FT%TZ)";timeout 480s "$PY" -B run_subword.py --arm "$arm" --seed "$seed" --budget "$time" --out "$out";echo "END $arm $seed $(date -u +%FT%TZ)";}
run standard 6201 60
run loop 6201 60
run huginn 6201 60
run diffusion_1pass 6201 60
run diffusion_2pass 6201 60
run diffusion_2pass 6202 60
run huginn 6202 60
run standard 6202 60
run diffusion_1pass 6202 60
run loop 6202 60
run loop 6203 60
run diffusion_1pass 6203 60
run diffusion_2pass 6203 60
run standard 6203 60
run huginn 6203 60
run teacher 6201 120
sha256sum results_subword/*.json results_subword/*.pt > results_subword/SHA256SUMS
