#!/bin/bash
set -eu
D="$(cd "$(dirname "$0")";pwd)"
cd "${RATTLE_CLOSURE_DIR:?}"
ulimit -v 4194304
ulimit -c 0
for x in 1 2 3; do test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456; ! pgrep -x rattle >/dev/null; sleep 1; done
cpu=$(python -c 'import os;print(min(os.sched_getaffinity(0)))')
mapfile -t LOGIC < logic.args
common=(--threads 1 --crate-name attention_positive --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
run(){ timeout 60s nice -n19 taskset -c "$cpu" ./rattle "$@"; }
spec="${1:-$D/Attention.antt}"
out="${2:-$D}"
run theorem "${common[@]}" --interface core.rti --contracts core.contracts --spec Lib.antt="$D/SpecLib.antt" --spec Attention.antt="$spec" --antt Lib.antt="$D/Lib.antt" --output "$out/main.theorem" "$D/main.rt"
run typing "${common[@]}" --interface core.rti --contracts core.contracts --output "$out/main.typing" "$out/main.theorem"
run verdict "${common[@]}" --output "$out/main.elf" core.theorem "$out/main.theorem"
