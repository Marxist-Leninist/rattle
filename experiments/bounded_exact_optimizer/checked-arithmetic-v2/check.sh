#!/bin/bash
set -eu
D="$(cd "$(dirname "$0")" && pwd)"
BASE="${PROOF_BASE:?set PROOF_BASE to checked core/logic directory}"
R="$BASE/../toolchain/rattle"
cd "$BASE"
mapfile -t LOGIC < logic.args
common=(--threads 1 --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}" --interface core.rti --contracts core.contracts)
[ "$(sha256sum "$R"|cut -d' ' -f1)" = f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0 ]
run(){ timeout 90s nice -n19 "$R" "$@"; }
run theorem --crate-name bounded_optimizer "${common[@]}" --antt "Lib.antt=$D/Lib.antt" --output "$D/proof.theorem" "$D/proof.rt" >"$D/theorem.log" 2>&1
run typing --crate-name bounded_optimizer "${common[@]}" --output "$D/proof.typing" "$D/proof.theorem" >"$D/typing.log" 2>&1
for m in mutant-index mutant-transition mutant-cut mutant-budget mutant-status; do
 set +e;run theorem --crate-name bounded_optimizer "${common[@]}" --antt "Lib.antt=$D/Lib.antt" --output "$D/$m.theorem" "$D/$m.rt" >"$D/$m.log" 2>&1;rc=$?;set -e
 echo "$m rc=$rc";test "$rc" = 1
done
sha256sum "$D/proof.rt" "$D/proof.theorem" "$D/proof.typing" core.rti core.contracts core.theorem core.typing logic.hashes
