#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE:?compiler}" "${LOGIC_ROOT:?compatible source checkout}" "${CALL_TABLE:?generated call table source directory}" "${LOGIC_HASHES:?checked logic hash manifest}" "${CHECKED_LOGIC:?prechecked Linux logic directory}"
args=(--threads 1 --crate-name bench --logic-hashes "$LOGIC_HASHES" --checked-logic "$CHECKED_LOGIC")
while IFS=$'\t' read -r name path;do
 if [[ "$name" == RattleCallTable ]];then path="$CALL_TABLE";else path="$LOGIC_ROOT/$path";fi
 args+=(--logic "$name=$path")
done <logic.tsv
lim(){ timeout 90 "$@"; }
proof=(--antt "Lib.antt=$PWD/Lib.antt")
lim "$RATTLE" theorem --output planner.theorem "${args[@]}" "${proof[@]}" main.rt
lim "$RATTLE" typing --output planner.typing "${args[@]}" planner.theorem
lim "$RATTLE" verdict --output planner.elf "${args[@]}" planner.theorem
rc=0; ./planner.elf || rc=$?; test "$rc" -eq 42
negative(){ local src="$1" goal="$2" output="$3";local rc=0
 lim "$RATTLE" theorem --output "$output" "${args[@]}" "${proof[@]}" "$src" >"$output.log" 2>&1 || rc=$?
 test "$rc" -eq 1;grep -q "$goal" "$output.log";grep -q 'goal does not follow' "$output.log"
}
negative mutant-budget.rt eligible budget-negative.theorem
negative mutant-tie.rt pick4 tie-negative.theorem
negative mutant-phase.rt classify phase-negative.theorem
echo 'Helper theorem/MIR/verdict/native exit and three named false mathematical controls passed.'
