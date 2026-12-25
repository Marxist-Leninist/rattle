#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
: "${RATTLE_COMPILER:?exact compiler binary}"
: "${RATTLE_LOGIC_BUNDLE:?validated host-closure logic, core.rt/core.rti/core.contracts/core.theorem}"
: "${RATTLE_LOGIC_ARGS:?absolute or relative path to newline separated --logic args}"
RATTLE_COMPILER="$(realpath "$RATTLE_COMPILER")"
RATTLE_LOGIC_ARGS="$(realpath "$RATTLE_LOGIC_ARGS")"
cd "$RATTLE_LOGIC_BUNDLE"
mapfile -t LOGIC < "$RATTLE_LOGIC_ARGS"
common=(--threads 1 --crate-name diffusion_graph_reductions --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
withcore=("${common[@]}" --interface core.rti --contracts core.contracts)
ulimit -v 4194304
run(){ timeout 60s nice -n19 "$RATTLE_COMPILER" "$@"; }
run theorem "${withcore[@]}" --antt Lib.antt="$D/Lib.antt" --output "$D/reductions.theorem" "$D/graph_reductions.rt"
run typing "${withcore[@]}" --output "$D/reductions.typing" "$D/reductions.theorem"
for m in "$D"/mutants/*.rt;do
 name="$(basename "$m" .rt)"
 set +e
 run theorem "${withcore[@]}" --antt Lib.antt="$D/Lib.antt" --output "$D/$name.theorem" "$m" >"$D/$name.log" 2>&1
 rc=$?
 set -e
 echo "$name rc=$rc";test "$rc" = 1
 grep 'has goals that its tactic' "$D/$name.log"
done
run verdict "${common[@]}" --output "$D/reductions.elf" core.theorem "$D/reductions.theorem"
timeout 5s "$D/reductions.elf"
sha256sum "$RATTLE_COMPILER" logic.hashes core.theorem "$D/graph_reductions.rt" "$D/reductions.theorem" "$D/reductions.typing" "$D/reductions.elf"
