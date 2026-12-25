#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test -f logic.args
test "$(sha256sum logic.hashes | cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985
test "$(sha256sum ../toolchain/rattle | cut -d' ' -f1)" = f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0
test ! -e checked
ulimit -v 4194304
cpu="$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')"
mapfile -t LOGIC < logic.args
export RUST_BACKTRACE=0
time timeout 360s nice -n 19 taskset -c "$cpu" ../toolchain/rattle logic --crate-name logic --threads 1 --logic-hashes logic.hashes --output checked "${LOGIC[@]}" > logic.log 2>&1
timeout 360s nice -n 19 taskset -c "$cpu" bash run_proof.sh > proof-run.log 2>&1
