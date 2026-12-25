#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -v 4194304
ulimit -c 0
# Reuse the exact completed 42-library host bundle, local workdir copies of interface + sidecars.
for f in core.rt core.rti core.rtc core.contracts core.contracts.below core.contracts.layouts core.contracts.records core.theorem core.typing Lib.antt; do cp ../host-closure/"$f" "$f"; cmp ../host-closure/"$f" "$f"; done
test "$(sha256sum ../host-closure/logic.hashes | cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985
mapfile -t LOGIC < ../host-closure/logic.args
cpu="$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')"
run(){ timeout 60s nice -n 19 taskset -c "$cpu" ../toolchain/rattle "$@"; }
common=(--threads 1 --library-crates core --checked-logic ../host-closure/checked --logic-hashes ../host-closure/logic.hashes "${LOGIC[@]}")
for name in elf-map rw-boundary;do
 crate="${name//-/_}"
 run theorem --crate-name "$crate" "${common[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt=Lib.antt --output "$name.theorem" "$name.rt" > "$name.log" 2>&1
 run typing --crate-name "$crate" "${common[@]}" --interface core.rti --contracts core.contracts --output "$name.typing" "$name.theorem" >> "$name.log" 2>&1
 run verdict --crate-name "$crate" "${common[@]}" --output "$name.elf" core.theorem "$name.theorem" >> "$name.log" 2>&1
 ./"$name.elf"
 sha256sum "$name.rt" "$name.theorem" "$name.typing" "$name.elf"
done
for m in pageceil padzero zero-start mode clamp pos;do
 case $m in pageceil|padzero|zero-start) crate=elf_map;;*) crate=rw_boundary;;esac
 set +e
 run theorem --crate-name "$crate" "${common[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt=Lib.antt --output "mutant-$m.theorem" "mutant-$m.rt" > "mutant-$m.log" 2>&1
 rc=$?
 set -e
 test "$rc" = 1
 grep -m1 'goals that its tactic' "mutant-$m.log"
 echo "$m exit=$rc"
done
