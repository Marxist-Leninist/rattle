#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
src=${1:-openq_core.rt}
out=${2:-openq_core}
RATTLE_COMPILER=${RATTLE_COMPILER:-/opt/sg-private/rattle-toolchain-20261219/compiler}
RATTLE_CHECKED_CORE=${RATTLE_CHECKED_CORE:-/opt/sg-private/q4-llama-rattle-msi-385b1535}
RATTLE_LOGIC_ARGS=${RATTLE_LOGIC_ARGS:-/var/tmp/rattle-gpu-shared-phase.zl8u2S/logic.args}
RATTLE_LOGIC_HASHES=${RATTLE_LOGIC_HASHES:-/var/tmp/rattle-gpu-shared-phase.zl8u2S/logic.hashes}

b="$RATTLE_CHECKED_CORE"
args=(--threads 1 --crate-name openq_core --checked-logic "$b/checked" --logic-hashes "$RATTLE_LOGIC_HASHES")
mapfile -t source_args < "$RATTLE_LOGIC_ARGS"
args+=("${source_args[@]}")
deps=(--interface "$b/core/core.rti" --contracts "$b/core/core.contracts")

rm -rf "$out.theorem" "$out.theorem.cache" "$out.typing" "$out.typing.cache"
nice -n 10 "$RATTLE_COMPILER" theorem "${args[@]}" "${deps[@]}" --antt Lib.antt=Lib.antt --output "$out.theorem" "$src"
nice -n 10 "$RATTLE_COMPILER" typing "${args[@]}" "${deps[@]}" --output "$out.typing" "$out.theorem"
