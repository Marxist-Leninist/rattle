#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for f in core.rt core.rti core.rtc core.contracts core.contracts.below core.contracts.layouts core.contracts.records core.theorem core.typing Lib.antt;do cp ../host-closure/"$f" "$f";cmp ../host-closure/"$f" "$f";done
bash run.sh | tee positive-reproduction.log
for s in c-refinement memory-refinement;do for step in theorem typing verdict native;do grep -qx "$s $step rc=0" positive-reproduction.log;done;done
ulimit -v 4194304
ulimit -c 0
mapfile -t LOGIC < ../host-closure/logic.args
cpu="$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')"
run(){ timeout 60s nice -n19 taskset -c "$cpu" ../toolchain/rattle "$@"; }
common=(--threads 1 --library-crates core --checked-logic ../host-closure/checked --logic-hashes ../host-closure/logic.hashes "${LOGIC[@]}")
for m in c-wrap c-touch c-lowbyte memory-doublemiss memory-unlock memory-publish;do
 case $m in c-*) crate=c_refinement;;*) crate=memory_refinement;;esac
 set +e
 run theorem --crate-name "$crate" "${common[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt=Lib.antt --output "mutant-$m.theorem" "mutant-$m.rt" > "mutant-$m.log" 2>&1
 rc=$?
 set -e
 test "$rc" = 1
 grep -m1 'goals that its tactic' "mutant-$m.log"
 echo "$m exit=$rc"
done
