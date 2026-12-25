#!/bin/bash
set -eu
R=../toolchain/rattle
mapfile -t LOGIC < logic.args
common=(--threads 1 --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
run(){ timeout 60s nice -n 19 "$R" "$@"; }
run interface --crate-name core --library-crates core --output core.rti --codegen-output core.rtc core.rt
run contracts --crate-name core "${common[@]}" --output core.contracts core.rt
run theorem --crate-name core "${common[@]}" --contracts core.contracts --output core.theorem core.rt
run typing --crate-name core "${common[@]}" --contracts core.contracts --output core.typing core.theorem
run theorem --crate-name translator_fragment "${common[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt=Lib.antt --output proof.theorem proof.rt
run typing --crate-name translator_fragment "${common[@]}" --interface core.rti --contracts core.contracts --output proof.typing proof.theorem
for m in mutant-add mutant-sign mutant-branch;do
 set +e;run theorem --crate-name translator_fragment "${common[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt=Lib.antt --output "$m.theorem" "$m.rt" >"$m.log" 2>&1;rc=$?;set -e
 echo "$m rc=$rc";test "$rc" = 1
 done
run verdict --crate-name translator_fragment "${common[@]}" --output proof.elf core.theorem proof.theorem
./proof.elf
sha256sum proof.rt proof.theorem proof.typing proof.elf core.theorem core.contracts logic.hashes
