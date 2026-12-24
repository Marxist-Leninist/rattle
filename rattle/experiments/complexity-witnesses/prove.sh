#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE:?compiler}" "${LOGIC_ROOT:?compatible Rattle checkout}" "${CALL_TABLE:?generated call table source directory}" "${LOGIC_HASHES:?checked logic hash manifest}" "${CHECKED_LOGIC:?prechecked Linux logic directory}"
args=(--threads 1 --crate-name bench --logic-hashes "$LOGIC_HASHES" --checked-logic "$CHECKED_LOGIC")
while IFS=$'\t' read -r name path; do
  if [[ "$name" == RattleCallTable ]]; then path="$CALL_TABLE"; else path="$LOGIC_ROOT/$path"; fi
  args+=(--logic "$name=$path")
done <logic.tsv
shared=(--antt "Lib.antt=$PWD/Lib.antt" --antt "Invariants.antt=$PWD/Invariants.antt")
lim(){ timeout 90 "$@"; }
lim "$RATTLE" theorem --output bench.theorem "${args[@]}" "${shared[@]}" --antt "Asymptotic.antt=$PWD/Asymptotic.antt" main.rt
lim "$RATTLE" typing --output bench.typing "${args[@]}" bench.theorem
lim "$RATTLE" verdict --output bench.elf "${args[@]}" bench.theorem
rc=0; ./bench.elf || rc=$?; test "$rc" -eq 42
rc=0; lim "$RATTLE" theorem --output counter-negative.theorem "${args[@]}" "${shared[@]}" --antt "Asymptotic.antt=$PWD/Asymptotic.antt" mutant-counter.rt >counter-negative.log 2>&1 || rc=$?
test "$rc" -eq 1
grep -q 'counted_increment-loop-left-preserved-goal' counter-negative.log
grep -q 'goal does not follow' counter-negative.log
rc=0; lim "$RATTLE" theorem --output witness-negative.theorem "${args[@]}" "${shared[@]}" --antt "Asymptotic.antt=$PWD/mutant-witness.antt" main.rt >witness-negative.log 2>&1 || rc=$?
test "$rc" -eq 1
grep -q 'linear-order' witness-negative.log
grep -q 'goal does not follow' witness-negative.log
printf 'Theorem/MIR/verdict/native exit and both named mathematical controls passed.\n'
