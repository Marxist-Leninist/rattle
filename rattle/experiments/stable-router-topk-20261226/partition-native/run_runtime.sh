#!/bin/bash
set -eu
D=$(realpath "${1:-.}");BASE=$(realpath "$D/../closure-restore/restored");cd "$BASE"
printf '%s  %s\n' 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a rattle 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985 logic.hashes 61204f5e9cfdf60128004d50e661177519c97c805388388b4ea030fd132063b3 core.rt 5e9ac94159a5df15ab6b6bc8b193436bfe4c806e6214f8245978fa18442dc315 core.contracts |sha256sum -c
ulimit -v 4194304; ulimit -c 0
cpu=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
mapfile -t LOGIC < logic.args
common=(--threads 1 --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
run(){ test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 6291456;timeout 60s nice -n19 taskset -c "$cpu" ./rattle "$@"; }
x=topk_partition
run theorem --crate-name "$x" "${common[@]}" --interface core.rti --contracts core.contracts --antt "Lib.antt=$D/Lib.antt" --antt "Invariants.antt=$D/Invariants.antt" --output "$D/$x.theorem" "$D/$x.rt" >"$D/theorem.log" 2>&1
run typing --crate-name "$x" "${common[@]}" --interface core.rti --contracts core.contracts --output "$D/$x.typing" "$D/$x.theorem" >"$D/typing.log" 2>&1
run bodies --threads 1 --crate-name core --library-crates core --output "$D/core.rtb" core.rt
run object --threads 1 --crate-name core --library-crates core --output "$D/core.rto" "$D/core.rtb"
run bodies --threads 1 --crate-name "$x" --library-crates core --interface core.rti --codegen-interface core.rtc --output "$D/$x.rtb" "$D/$x.rt"
run object --threads 1 --crate-name "$x" --library-crates core --output "$D/$x.rto" "$D/$x.rtb"
run imports --crate-name "$x" --output "$D/imports.o" "$D/core.rto" "$D/$x.rto"
cc "$D/imports.o" -o "$D/image"
run verdict --crate-name "$x" "${common[@]}" --axiom "$x::getchar" --axiom "$x::putchar" --image "$D/image" --output "$D/$x.elf" core.theorem "$D/$x.theorem" >"$D/verdict.log" 2>&1
