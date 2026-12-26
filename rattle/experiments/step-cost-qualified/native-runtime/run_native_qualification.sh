#!/bin/bash
set -eu
cd "$(dirname "$0")";SRC=$PWD;BASE=$(realpath "${RATTLE_CLOSURE:?Set exact checked seed/core closure}");D="$SRC/native-results"
mkdir -m700 "$D";cp step_runtime.rt bad-*.rt external_oracle.py "$D"/;cp "$BASE/Lib.antt" "$D/Lib.antt"
cd "$BASE"
test "$(sha256sum rattle|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
test "$(sha256sum logic.hashes|cut -d' ' -f1)" = 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985
ulimit -v 4194304; ulimit -c 0
cpu=$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')
mapfile -t LOGIC < logic.args
common=(--threads 1 --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
run(){ test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456;timeout 60s nice -n19 taskset -c "$cpu" ./rattle "$@"; }
run theorem --crate-name step_runtime "${common[@]}" --interface core.rti --contracts core.contracts --antt "Lib.antt=$D/Lib.antt" --output "$D/step_runtime.theorem" "$D/step_runtime.rt" > "$D/theorem.log" 2>&1
run typing --crate-name step_runtime "${common[@]}" --interface core.rti --contracts core.contracts --output "$D/step_runtime.typing" "$D/step_runtime.theorem" > "$D/typing.log" 2>&1
run bodies --threads 1 --crate-name core --library-crates core --output "$D/core.rtb" core.rt > "$D/core_bodies.log" 2>&1
run object --threads 1 --crate-name core --library-crates core --output "$D/core.rto" "$D/core.rtb" > "$D/core_object.log" 2>&1
run bodies --threads 1 --crate-name step_runtime --library-crates core --interface core.rti --codegen-interface core.rtc --output "$D/step_runtime.rtb" "$D/step_runtime.rt" > "$D/bodies.log" 2>&1
run object --threads 1 --crate-name step_runtime --library-crates core --output "$D/step_runtime.rto" "$D/step_runtime.rtb" > "$D/object.log" 2>&1
run imports --crate-name step_runtime --output "$D/imports.o" "$D/core.rto" "$D/step_runtime.rto" > "$D/imports.log" 2>&1
cc "$D/imports.o" -o "$D/image" > "$D/image.log" 2>&1
run verdict --crate-name step_runtime "${common[@]}" --axiom step_runtime::getchar --axiom step_runtime::putchar --image "$D/image" --output "$D/step_runtime.elf" core.theorem "$D/step_runtime.theorem" > "$D/verdict.log" 2>&1

for m in "$D"/bad-*.rt;do set +e;run theorem --crate-name step_runtime "${common[@]}" --interface core.rti --contracts core.contracts --antt "Lib.antt=$D/Lib.antt" --output "${m%.rt}.theorem" "$m" >"${m%.rt}.log" 2>&1;rc=$?;set -e;echo "$rc" >"${m%.rt}.rc";test "$rc" = 1;grep -m1 'goals that its tactic' "${m%.rt}.log";done
cd "$D";sha256sum step_runtime.rt step_runtime.theorem step_runtime.typing step_runtime.elf step_runtime.elf.axioms image
