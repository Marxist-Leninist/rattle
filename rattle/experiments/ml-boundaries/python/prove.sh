#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
src=${1:-q8.rt}; out=${2:-q8}
: "${RATTLE_COMPILER:?}"
: "${RATTLE_CHECKED_CORE:? existing checked logic and core dependency artifacts}"
b="$RATTLE_CHECKED_CORE"
args=(--threads 1 --crate-name q8 --checked-logic "$b/checked" --logic-hashes "${RATTLE_LOGIC_HASHES:-$b/logic.hashes}")
if [[ -n "${RATTLE_LOGIC_ARGS:-}" ]]; then
    mapfile -t source_args < "$RATTLE_LOGIC_ARGS"
    args+=("${source_args[@]}")
fi
deps=(--interface "$b/core/core.rti" --contracts "$b/core/core.contracts")
"$RATTLE_COMPILER" theorem "${args[@]}" "${deps[@]}" --antt Lib.antt=Lib.antt --output "$out.theorem" "$src"
"$RATTLE_COMPILER" typing "${args[@]}" "${deps[@]}" --output "$out.typing" "$out.theorem"
