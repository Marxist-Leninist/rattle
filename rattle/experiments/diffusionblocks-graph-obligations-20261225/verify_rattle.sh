#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
: "${RATTLE_COMPILER:?path to exact compiler}"
: "${RATTLE_LOGIC_BUNDLE:?path to checked logic with core.rt, core.rti, core.contracts, core.theorem}"
: "${RATTLE_LOGIC_ARGS:?file with newline separated --logic arguments}"
RATTLE_COMPILER="$(realpath "$RATTLE_COMPILER")"
RATTLE_LOGIC_ARGS="$(realpath "$RATTLE_LOGIC_ARGS")"
# Checker validates core.contracts against the source, hence use bundle CWD.
cd "$RATTLE_LOGIC_BUNDLE"
mapfile -t LOGIC < "$RATTLE_LOGIC_ARGS"
common=(--threads 1 --crate-name diffusion_graph_obligations --library-crates core
 --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}" --interface core.rti --contracts core.contracts)
run(){ timeout 60s nice -n 19 "$RATTLE_COMPILER" "$@"; }
run theorem "${common[@]}" --antt Lib.antt="$D/Lib.antt" --output "$D/graph.theorem" "$D/graph_obligations.rt"
run typing "${common[@]}" --output "$D/graph.typing" "$D/graph.theorem"
echo POSITIVE_THEOREM_AND_TYPING_PASSED
for m in "$D"/mutants/*.rt; do
  name=$(basename "$m" .rt)
  set +e
  run theorem "${common[@]}" --antt Lib.antt="$D/Lib.antt" --output "$D/${name}.theorem" "$m" >"$D/${name}.log" 2>&1
  rc=$?
  set -e
  echo "$name rc=$rc"
  test "$rc" = 1
  grep 'has goals that its tactic' "$D/${name}.log"
done
sha256sum "$RATTLE_COMPILER" logic.hashes core.theorem "$D/graph_obligations.rt" "$D/graph.theorem" "$D/graph.typing"
# Native verdict intentionally omitted: this verified proof logic bundle
# does not include RattleLinuxHost.Host; no native proof claim is made.
