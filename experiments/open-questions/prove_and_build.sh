#!/usr/bin/env bash
# Standalone non-Bazel Rattle proof-and-build wrapper.
# Requires env vars: RATTLE_COMPILER, RATTLE_CHECKED_CORE, RATTLE_LOGIC_ARGS, RATTLE_LOGIC_HASHES
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "usage: $0 <source.rt> <crate_name> [out_prefix]" >&2
  exit 2
fi
SRC="$1"
CRATE="$2"
OUT="${3:-$CRATE}"
: "${RATTLE_COMPILER:?set RATTLE_COMPILER}"
: "${RATTLE_CHECKED_CORE:?set RATTLE_CHECKED_CORE}"
: "${RATTLE_LOGIC_ARGS:?set RATTLE_LOGIC_ARGS}"
: "${RATTLE_LOGIC_HASHES:?set RATTLE_LOGIC_HASHES}"
ANTT="${RATTLE_ANTT:-Lib.antt}"

args=(--threads 1 --crate-name "$CRATE" --checked-logic "$RATTLE_CHECKED_CORE/checked" --logic-hashes "$RATTLE_LOGIC_HASHES")
mapfile -t source_args < "$RATTLE_LOGIC_ARGS"
args+=("${source_args[@]}")
deps=(--interface "$RATTLE_CHECKED_CORE/core/core.rti" --contracts "$RATTLE_CHECKED_CORE/core/core.contracts")

"$RATTLE_COMPILER" theorem "${args[@]}" "${deps[@]}" --antt "${ANTT}=${ANTT}" --output "${OUT}.theorem" "$SRC"
"$RATTLE_COMPILER" typing "${args[@]}" "${deps[@]}" --output "${OUT}.typing" "${OUT}.theorem"
echo "PROVED_OK crate=$CRATE src=$SRC"
