#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE:?compiler}" "${LOGIC_ROOT:?compatible source checkout}" "${CALL_TABLE:?generated call table source directory}" "${LOGIC_HASHES:?checked logic hash manifest}" "${CHECKED_LOGIC:?prechecked Linux logic directory}"
args=(--threads 1 --crate-name bench --logic-hashes "$LOGIC_HASHES" --checked-logic "$CHECKED_LOGIC")
while IFS=$'\t' read -r name path; do
  if [[ "$name" == RattleCallTable ]]; then path="$CALL_TABLE"; else path="$LOGIC_ROOT/$path"; fi
  args+=(--logic "$name=$path")
done <../logic.tsv
printf '%s  %s\n' b824a0e7d2a9d041973044e2c9e566d27b9694d996ca1aea74d43ab7cd9388b2 ../Asymptotic.antt | sha256sum -c -
shared=(--antt "Lib.antt=$PWD/Lib.antt" --antt "Asymptotic.antt=$PWD/../Asymptotic.antt")
poss=("${shared[@]}" --antt "Space.antt=$PWD/Space.antt")
lim(){ timeout 90 "$@"; }
lim "$RATTLE" theorem --output space.theorem "${args[@]}" "${poss[@]}" main.rt
lim "$RATTLE" typing --output space.typing "${args[@]}" space.theorem
lim "$RATTLE" verdict --output space.elf "${args[@]}" space.theorem
rc=0; ./space.elf || rc=$?; test "$rc" -eq 42
negative(){ local output="$1" goal="$2"; shift 2; local rc=0
  lim "$RATTLE" theorem --output "$output" "${args[@]}" "$@" >"$output.log" 2>&1 || rc=$?
  test "$rc" -eq 1; grep -q "$goal" "$output.log"; grep -q 'goal does not follow' "$output.log"
}
negative io-negative.theorem reused_reads "${poss[@]}" mutant-io.rt
negative pair-negative.theorem reused_pair "${poss[@]}" mutant-pair.rt
negative space-negative.theorem selected-transfer-order "${shared[@]}" --antt "Space.antt=$PWD/mutant-space.antt" main.rt
printf 'Theorem/MIR/verdict/native exit and three named mathematical controls passed.\n'
