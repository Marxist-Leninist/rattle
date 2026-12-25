#!/bin/bash
set -eu
ulimit -v 4194304
mapfile -t LOGIC < logic.args
cpu="$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')"
run(){ timeout 60s nice -n 19 taskset -c "$cpu" ../toolchain/rattle "$@"; }
common=(--threads 1 --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
run theorem --crate-name loader_bounds "${common[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt=Lib.antt --output loader-bounds.theorem loader-bounds.rt > loader-bounds.log 2>&1
run typing --crate-name loader_bounds "${common[@]}" --interface core.rti --contracts core.contracts --output loader-bounds.typing loader-bounds.theorem >> loader-bounds.log 2>&1
run verdict --crate-name loader_bounds "${common[@]}" --output loader-bounds.elf core.theorem loader-bounds.theorem >> loader-bounds.log 2>&1
./loader-bounds.elf
for m in bss read reloc;do
 set +e
 run theorem --crate-name loader_bounds "${common[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt=Lib.antt --output "loader-mutant-$m.theorem" "loader-mutant-$m.rt" > "loader-mutant-$m.log" 2>&1
 rc=$?
 set -e
 test "$rc" = 1
 grep -m1 'goals that its tactic' "loader-mutant-$m.log"
 echo "$m exit=$rc"
done
sha256sum loader-bounds.rt loader-bounds.theorem loader-bounds.typing loader-bounds.elf
