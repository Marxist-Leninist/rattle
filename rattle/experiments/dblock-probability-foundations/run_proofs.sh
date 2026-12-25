#!/usr/bin/env bash
set -eu
: "${RATTLE:?compiler}" "${CHECKED_CORE:?checked logic/core}"
D=$(cd "$(dirname "$0")" && pwd)
O=${1:?new isolated output directory}
mkdir -p "$O"
cp "$D"/*.rt "$D"/*.antt "$O/"
cp "$CHECKED_CORE/core.rt" "$O/"
cd "$O"
mapfile -t LOGIC < "$CHECKED_CORE/logic.args"
common=(--threads 1 --crate-name sg_policy --library-crates core --checked-logic "$CHECKED_CORE/checked" --logic-hashes "$CHECKED_CORE/logic.hashes" "${LOGIC[@]}" --interface "$CHECKED_CORE/core.rti" --contracts "$CHECKED_CORE/core.contracts")
check(){ local lib=$1 src=$2 out=$3; "$RATTLE" theorem "${common[@]}" --antt "Lib.antt=$lib" --output "$out.theorem" "$src"; "$RATTLE" typing "${common[@]}" --antt "Lib.antt=$lib" --output "$out.typing" "$out.theorem"; }
check LibReal.antt real_probe.rt real_probe
check LibRealExtendedV2.antt real_probe.rt real_extended_v2
check Lib.antt policy.rt policy
check Lib.antt amgm_probability.rt amgm
reject(){ local lib=$1 src=$2 key=$3; set +e; "$RATTLE" theorem "${common[@]}" --antt "Lib.antt=$lib" --output bad.theorem "$src" > "$key.log" 2>&1; local rc=$?;set -e; test "$rc" = 1; }
reject LibRealMutant.antt real_probe.rt strict_tangent
grep -q 'expected type' strict_tangent.log
reject LibRealNELBOMutant.antt real_probe.rt wrong_nelbo_sign
grep -q 'log px hp' wrong_nelbo_sign.log
reject LibRealJensenMutant.antt real_probe.rt strict_jensen
grep -q 'expected type' strict_jensen.log
for n in breakeven denominator log_tail low_weight mass_norm prior_noisy rollback support; do reject Lib.antt "focused_${n}.rt" "$n"; grep -q 'returns-clause' "$n.log"; done
reject Lib.antt mutant_amgm.rt amgm_mutant
grep -q 'gap_identity' amgm_mutant.log
echo 'All positive proof and intended false-control checks passed'
