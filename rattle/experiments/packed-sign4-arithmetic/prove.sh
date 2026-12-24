#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_COMPILER:?}";: "${RATTLE_CHECKED_CORE:?directory containing core/core.rti, core/core.contracts, checked, logic.hashes}";: "${RATTLE_LOGIC_ARGFILE:?one compiler argument per line for your pinned logic library roots}"
mapfile -t logic < "$RATTLE_LOGIC_ARGFILE"
common=(--threads 1 --crate-name nonneural_prefix --library-crates core --interface "$RATTLE_CHECKED_CORE/core/core.rti" --contracts "$RATTLE_CHECKED_CORE/core/core.contracts" --checked-logic "$RATTLE_CHECKED_CORE/checked" --logic-hashes "$RATTLE_CHECKED_CORE/logic.hashes" "${logic[@]}" --antt Lib.antt=Lib.antt)
"$RATTLE_COMPILER" theorem --output pairpolicy.theorem "${common[@]}" pairpolicy.rt
"$RATTLE_COMPILER" typing --output pairpolicy.typing "${common[@]}" pairpolicy.theorem
"$RATTLE_COMPILER" theorem --output fastpolicy.theorem "${common[@]}" fastpolicy.rt
"$RATTLE_COMPILER" typing --output fastpolicy.typing "${common[@]}" fastpolicy.theorem
set +e; "$RATTLE_COMPILER" theorem --output mutant.theorem "${common[@]}" fastmutant.rt > mutant.log 2>&1;rc=$?;set -e
test "$rc" -eq 1;grep -E 'fast_sign32.*goals|fast_sign32-returns-clause-pos' mutant.log
