#!/bin/bash
set -eu
cd "$(dirname "$0")"
D=$PWD
BASE=$(realpath "${RATTLE_CLOSURE:?Set to verified seed and checked minimal closure directory}")
cp "$BASE/Lib.antt" "$D/Lib.antt"
cd "$BASE"
test "$(sha256sum "$BASE/rattle"|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
test "$(sha256sum "$BASE/logic.hashes"|cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985
ulimit -v 4194304; ulimit -c 0
cpu=$(python -c 'import os;print(min(os.sched_getaffinity(0)))')
mapfile -t LOGIC < "$BASE/logic.args"
common=(--threads 1 --library-crates core --checked-logic "$BASE/checked" --logic-hashes "$BASE/logic.hashes" "${LOGIC[@]}")
run(){ test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456; timeout 60s nice -n19 taskset -c "$cpu" "$BASE/rattle" "$@"; }
run theorem --crate-name slots "${common[@]}" --interface "$BASE/core.rti" --contracts "$BASE/core.contracts" --antt "Lib.antt=$D/Lib.antt" --output "$D/slots.theorem" "$D/slots.rt" >"$D/theorem.log" 2>&1
run typing --crate-name slots "${common[@]}" --interface "$BASE/core.rti" --contracts "$BASE/core.contracts" --output "$D/slots.typing" "$D/slots.theorem" >"$D/typing.log" 2>&1
run verdict --crate-name slots "${common[@]}" --output "$D/slots.elf" "$BASE/core.theorem" "$D/slots.theorem" >"$D/verdict.log" 2>&1
set +e
"$D/slots.elf"; rc=$?;echo "$rc" >"$D/native.rc"
set -e
test "$rc" = 42
for m in "$D"/bad_*.rt;do
 set +e
 run theorem --crate-name slots "${common[@]}" --interface "$BASE/core.rti" --contracts "$BASE/core.contracts" --antt "Lib.antt=$D/Lib.antt" --output "${m%.rt}.theorem" "$m" >"${m%.rt}.log" 2>&1
 rc=$?;set -e;echo "$rc" >"${m%.rt}.rc";test "$rc" = 1; grep -m1 'goals that its tactic' "${m%.rt}.log"
done
cd "$D"
sha256sum slots.rt slots.theorem slots.typing slots.elf
