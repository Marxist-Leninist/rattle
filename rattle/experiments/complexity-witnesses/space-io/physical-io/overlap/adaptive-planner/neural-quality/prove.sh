#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE:?compiler}" "${LOGIC_ROOT:?compatible source checkout}" "${CALL_TABLE:?generated call table source directory}" "${LOGIC_HASHES:?checked logic hash manifest}" "${CHECKED_LOGIC:?prechecked Linux logic directory}"
args=(--threads 1 --crate-name bench --logic-hashes "$LOGIC_HASHES" --checked-logic "$CHECKED_LOGIC")
while IFS=$'\t' read -r name path;do
 if [[ "$name" == RattleCallTable ]];then path="$CALL_TABLE";else path="$LOGIC_ROOT/$path";fi
 args+=(--logic "$name=$path")
done <logic.tsv
proof=(--antt "Lib.antt=$PWD/Lib.antt")
lim(){ timeout 90 "$@"; }
lim "$RATTLE" theorem --output quality.theorem "${args[@]}" "${proof[@]}" main.rt
lim "$RATTLE" typing --output quality.typing "${args[@]}" quality.theorem
lim "$RATTLE" verdict --output quality.elf "${args[@]}" quality.theorem
rc=0; ./quality.elf || rc=$?; test "$rc" -eq 42
negative(){ local src="$1" goal="$2" output="$3";local rc=0
 lim "$RATTLE" theorem --output "$output" "${args[@]}" "${proof[@]}" "$src" >"$output.log" 2>&1 || rc=$?
 test "$rc" -eq 1;grep -q "$goal" "$output.log";grep -q 'goal does not follow' "$output.log"
}
negative mutant-quality.rt quality_ok quality-negative.theorem
negative mutant-paired.rt quality_three paired-negative.theorem
negative mutant-benefit.rt admit_candidate benefit-negative.theorem
negative mutant-memory.rt admit_candidate memory-negative.theorem
negative mutant-phase.rt diagnose phase-negative.theorem
negative mutant-roofline.rt roofline_floor_ns roofline-negative.theorem
negative mutant-instruction.rt objective_score instruction-negative.theorem
echo 'Scoped theorem/MIR/verdict and seven named false mathematical controls passed.'
