#!/bin/bash
set -eu
cd "$(dirname "$0")"
SRC=$PWD;BASE=$(realpath "${RATTLE_CLOSURE:?Set exact checked seed/core closure}");D="$SRC/native-results"
mkdir -m700 "$D";cp bounds.rt bad-*.rt "$D"/;cp "$BASE/Lib.antt" "$D/Lib.antt"
cd "$BASE"
test "$(sha256sum rattle|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
test "$(sha256sum logic.hashes|cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985
ulimit -v 4194304;ulimit -c 0
cpu=$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')
mapfile -t LOGIC < logic.args
common=(--threads 1 --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
run(){ test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456;timeout 60s nice -n19 taskset -c "$cpu" ./rattle "$@"; }
run theorem --crate-name bounds "${common[@]}" --interface core.rti --contracts core.contracts --antt "Lib.antt=$D/Lib.antt" --output "$D/bounds.theorem" "$D/bounds.rt" >"$D/theorem.log" 2>&1
run typing --crate-name bounds "${common[@]}" --interface core.rti --contracts core.contracts --output "$D/bounds.typing" "$D/bounds.theorem" >"$D/typing.log" 2>&1
run verdict --crate-name bounds "${common[@]}" --output "$D/bounds.elf" core.theorem "$D/bounds.theorem" >"$D/verdict.log" 2>&1
set +e; "$D/bounds.elf";rc=$?;echo "$rc" >"$D/native.rc";set -e;test "$rc" = 42
for m in "$D"/bad-*.rt; do set +e;run theorem --crate-name bounds "${common[@]}" --interface core.rti --contracts core.contracts --antt "Lib.antt=$D/Lib.antt" --output "${m%.rt}.theorem" "$m" >"${m%.rt}.log" 2>&1;rc=$?;set -e;echo "$rc" >"${m%.rt}.rc";test "$rc" = 1;grep -m1 'goals that its tactic' "${m%.rt}.log";done
cd "$D";sha256sum bounds.rt bounds.theorem bounds.typing bounds.elf
