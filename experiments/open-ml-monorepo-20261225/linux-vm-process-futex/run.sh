#!/bin/bash
set -u
cd "$(dirname "$0")"
ulimit -v 4194304
ulimit -c 0
test "$(sha256sum ../host-closure/logic.hashes | cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985 || exit 1
mapfile -t LOGIC < ../host-closure/logic.args
cpu="$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')"
run(){ timeout 60s nice -n 19 taskset -c "$cpu" ../toolchain/rattle "$@"; }
common=(--threads 1 --library-crates core --checked-logic ../host-closure/checked --logic-hashes ../host-closure/logic.hashes "${LOGIC[@]}")
for name in vm-boundary process-boundary futex-boundary; do
 crate="${name//-/_}"
 run theorem --crate-name "$crate" "${common[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt=Lib.antt --output "$name.theorem" "$name.rt" > "$name.log" 2>&1
 rc=$?;echo "$name theorem rc=$rc"
 if test "$rc" != 0;then grep -m8 'error:' "$name.log";continue;fi
 run typing --crate-name "$crate" "${common[@]}" --interface core.rti --contracts core.contracts --output "$name.typing" "$name.theorem" >> "$name.log" 2>&1
 rc=$?;echo "$name typing rc=$rc"
 if test "$rc" != 0;then continue;fi
 run verdict --crate-name "$crate" "${common[@]}" --output "$name.elf" core.theorem "$name.theorem" >> "$name.log" 2>&1
 rc=$?;echo "$name verdict rc=$rc"
 if test "$rc" != 0;then continue;fi
 ./"$name.elf";echo "$name native rc=$?"
 sha256sum "$name.rt" "$name.theorem" "$name.typing" "$name.elf"
done
