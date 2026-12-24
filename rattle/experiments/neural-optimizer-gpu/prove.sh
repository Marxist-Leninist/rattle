#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_BIN:?Rattle compiler}"
: "${RATTLE_CORE_INTERFACE:?checked core interface}"
: "${RATTLE_CORE_CONTRACTS:?matching contracts}"
: "${RATTLE_CHECKED_LOGIC:?checked logic directory}"
: "${RATTLE_LOGIC_HASHES:?matching logic hashes}"
: "${RATTLE_LOGIC_ARGS_FILE:?one CLI argument per line}"
mkdir -p out
mapfile -t LOGIC <"$RATTLE_LOGIC_ARGS_FILE"
common=(--threads 1 --crate-name gpu_policy --library-crates core --interface "$RATTLE_CORE_INTERFACE" --contracts "$RATTLE_CORE_CONTRACTS" --checked-logic "$RATTLE_CHECKED_LOGIC" --logic-hashes "$RATTLE_LOGIC_HASHES" "${LOGIC[@]}" --antt Lib.antt=proofs/Policy.antt)
"$RATTLE_BIN" theorem --output out/policy.theorem "${common[@]}" src/policy.rt
"$RATTLE_BIN" typing --output out/policy.typing "${common[@]}" out/policy.theorem
sed 's/{ t+delta }/{ t+delta+1 }/' src/policy.rt >out/mutant-peer.rt
grep -q 't+delta+1' out/mutant-peer.rt
rc=0;"$RATTLE_BIN" theorem --output out/mutant-peer.theorem "${common[@]}" out/mutant-peer.rt >out/mutant-peer.log 2>&1||rc=$?
test "$rc" = 1;test ! -s out/mutant-peer.theorem;grep -q 'goal returns-clause-exact' out/mutant-peer.log
sed 's/{ required+268435456<=available }/{ required<=available }/' src/policy.rt >out/mutant-budget.rt
grep -q 'required<=available' out/mutant-budget.rt
rc=0;"$RATTLE_BIN" theorem --output out/mutant-budget.theorem "${common[@]}" out/mutant-budget.rt >out/mutant-budget.log 2>&1||rc=$?
test "$rc" = 1;test ! -s out/mutant-budget.theorem;grep -q 'goal returns-clause-admitted' out/mutant-budget.log
