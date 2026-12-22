#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source env.sh
src=${1:-tf_nonneural_core.rt}
out=${2:-tf_nonneural_core}
b="$RATTLE_CHECKED_CORE"
args=(--threads 1 --crate-name tf_nonneural_core --checked-logic "$b/checked" --logic-hashes "$RATTLE_LOGIC_HASHES")
mapfile -t source_args < "$RATTLE_LOGIC_ARGS"
args+=("${source_args[@]}")
deps=(--interface "$b/core/core.rti" --contracts "$b/core/core.contracts")
nice -n 10 "$RATTLE_COMPILER" theorem "${args[@]}" "${deps[@]}" --antt Lib.antt=Lib.antt --output "$out.theorem" "$src"
nice -n 10 "$RATTLE_COMPILER" typing "${args[@]}" "${deps[@]}" --output "$out.typing" "$out.theorem"
