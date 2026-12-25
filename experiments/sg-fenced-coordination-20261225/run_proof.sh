#!/usr/bin/env bash
set -euo pipefail
: "${RATTLE:?set compiler absolute path}" "${CHECKED_CORE:?set checked core directory}"
D=$(cd "$(dirname "$0")" && pwd)
O=${1:?provide isolated output directory}
mkdir -p "$O"
cp "$D"/{policy.rt,mutant_*.rt,Lib.antt} "$O/"
cp "$CHECKED_CORE/core.rt" "$O/"
cd "$O"
mapfile -t LOGIC < "$CHECKED_CORE/logic.args"
common=(--threads 1 --crate-name sg_policy --library-crates core --checked-logic "$CHECKED_CORE/checked" --logic-hashes "$CHECKED_CORE/logic.hashes" "${LOGIC[@]}" --interface "$CHECKED_CORE/core.rti" --contracts "$CHECKED_CORE/core.contracts" --antt Lib.antt=Lib.antt)
"$RATTLE" theorem "${common[@]}" --output policy.theorem policy.rt > theorem.log 2>&1
"$RATTLE" typing "${common[@]}" --output policy.typing policy.theorem > typing.log 2>&1
for n in auth expiry pending replay overflow; do
  set +e
  "$RATTLE" theorem "${common[@]}" --output "mutant_${n}.theorem" "mutant_${n}.rt" > "mutant_${n}.log" 2>&1
  rc=$?
  set -e
  test "$rc" = 1
  case "$n" in
    auth) expected=acquire_gate-returns-clause-checked;;
    expiry) expected=renew_gate-returns-clause-checked;;
    pending) expected=reconcile_gate-returns-clause-checked;;
    replay) expected=dispatch_gate-returns-clause-checked;;
    overflow) expected=generation_next-returns-clause-exhausted;;
  esac
  grep -q "$expected" "mutant_${n}.log"
done
sha256sum policy.rt policy.theorem policy.typing theorem.log typing.log mutant_*.log > RESULT.sha256
