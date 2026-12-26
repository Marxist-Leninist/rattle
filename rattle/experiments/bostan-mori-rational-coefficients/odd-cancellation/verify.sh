#!/bin/bash
set -eu
cd "$(dirname "$0")"; D=$PWD; BASE=$(realpath "${RATTLE_CLOSURE_DIR:?Set RATTLE_CLOSURE_DIR to pinned checked closure}"); cd "$BASE"
test "$(sha256sum rattle|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
test "$(sha256sum logic.hashes|cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985
ulimit -v 4194304; ulimit -c 0
cpu=$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')
mapfile -t LOGIC <logic.args
common=(--threads 1 --crate-name bostan_odd_cancellation --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
run(){ test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456;timeout 60s nice -n19 taskset -c "$cpu" ./rattle "$@"; }
run theorem "${common[@]}" --interface core.rti --contracts core.contracts --spec Lib.antt="$D/SpecLib.antt" --spec OddCancellation.antt="$D/OddCancellation.antt" --antt Lib.antt="$D/Lib.antt" --output "$D/main.theorem" "$D/main.rt" >"$D/theorem.log" 2>&1
run typing "${common[@]}" --interface core.rti --contracts core.contracts --output "$D/main.typing" "$D/main.theorem" >"$D/typing.log" 2>&1
run verdict "${common[@]}" --output "$D/main.elf" core.theorem "$D/main.theorem" >"$D/verdict.log" 2>&1
set +e; "$D/main.elf"; rc=$?; set -e; echo "$rc" >"$D/native.rc"; test "$rc" = 42
sha256sum "$D"/main.{rt,theorem,typing,elf}

for m in "$D"/bad-*.antt; do
 set +e
 run theorem "${common[@]}" --interface core.rti --contracts core.contracts --spec Lib.antt="$D/SpecLib.antt" --spec OddCancellation.antt="$m" --antt Lib.antt="$D/Lib.antt" --output "${m%.antt}.theorem" "$D/main.rt" >"${m%.antt}.log" 2>&1
 rc=$?
 set -e
 test "$rc" = 1
 grep -q 'expected type' "${m%.antt}.log"
done
