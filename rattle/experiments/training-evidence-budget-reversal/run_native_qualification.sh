#!/bin/bash
set -eu
cd "$(dirname "$0")"
SRC=$PWD
BASE=$(realpath "${RATTLE_CLOSURE:?Set verified seed and checked core closure directory}")
D="$SRC/native-results"
mkdir -m700 "$D"
cp checker.rt mutant-*.rt "$D"/
cp "$BASE/Lib.antt" "$D/Lib.antt"
cd "$BASE"
test "$(sha256sum rattle|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
test "$(sha256sum logic.hashes|cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985
ulimit -v 4194304; ulimit -c 0
cpu=$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')
mapfile -t LOGIC < logic.args
common=(--threads 1 --library-crates core --checked-logic "$BASE/checked" --logic-hashes "$BASE/logic.hashes" "${LOGIC[@]}")
run(){ test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456; timeout 60s nice -n19 taskset -c "$cpu" "$BASE/rattle" "$@"; }
run theorem --crate-name checker "${common[@]}" --interface "$BASE/core.rti" --contracts "$BASE/core.contracts" --antt "Lib.antt=$D/Lib.antt" --output "$D/checker.theorem" "$D/checker.rt" >"$D/theorem.log" 2>&1
run typing --crate-name checker "${common[@]}" --interface "$BASE/core.rti" --contracts "$BASE/core.contracts" --output "$D/checker.typing" "$D/checker.theorem" >"$D/typing.log" 2>&1
run verdict --crate-name checker "${common[@]}" --output "$D/checker.elf" "$BASE/core.theorem" "$D/checker.theorem" >"$D/verdict.log" 2>&1
set +e
"$D/checker.elf"; rc=$?; echo "$rc" >"$D/native.rc"
set -e
test "$rc" = 42
for m in "$D"/mutant-*.rt;do
 set +e
 run theorem --crate-name checker "${common[@]}" --interface "$BASE/core.rti" --contracts "$BASE/core.contracts" --antt "Lib.antt=$D/Lib.antt" --output "${m%.rt}.theorem" "$m" >"${m%.rt}.log" 2>&1
 rc=$?; set -e; echo "$rc" >"${m%.rt}.rc";test "$rc" = 1;grep -m1 'goals that its tactic' "${m%.rt}.log"
done
cd "$D";sha256sum checker.rt checker.theorem checker.typing checker.elf
