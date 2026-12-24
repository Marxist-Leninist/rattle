#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE:?compiler}" "${LOGIC_ROOT:?compatible Rattle checkout}" "${CALL_TABLE:?generated call table source directory}" "${LOGIC_HASHES:?checked logic hash manifest}" "${CHECKED_LOGIC:?prechecked logic directory}"
args=(--threads 1 --crate-name bench --logic-hashes "$LOGIC_HASHES" --checked-logic "$CHECKED_LOGIC")
while IFS=$'\t' read -r name path; do
  if [[ "$name" == RattleCallTable ]]; then path="$CALL_TABLE"; else path="$LOGIC_ROOT/$path"; fi
  args+=(--logic "$name=$path")
done <logic.tsv
limit(){ timeout 90 "$@"; }
limit "$RATTLE" theorem --output bench.theorem "${args[@]}" --antt "Lib.antt=$PWD/Lib.antt" main.rt
limit "$RATTLE" typing --output bench.typing "${args[@]}" bench.theorem
limit "$RATTLE" verdict --output bench.elf "${args[@]}" bench.theorem
rc=0; ./bench.elf || rc=$?; test "$rc" -eq 42
rc=0; limit "$RATTLE" theorem --output mutant.theorem "${args[@]}" --antt "Lib.antt=$PWD/Lib.antt" mutant.rt >mutant.log 2>&1 || rc=$?
test "$rc" -eq 1 && grep -q 'encode_link-returns' mutant.log && grep -q 'goal returns' mutant.log
echo 'helper theorem/MIR/verdict passed; false link rejected'
