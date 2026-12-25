#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_COMPILER:?Set RATTLE_COMPILER to path of rattle compiler binary}"
: "${RATTLE_LOGIC_BUNDLE:?Set RATTLE_LOGIC_BUNDLE to checked-logic bundle root (contains core/core.rti, core/core.contracts, checked, logic.hashes)}"
: "${RATTLE_LOGIC_ARGS:?Set RATTLE_LOGIC_ARGS to file listing --logic <name>=<path> args}"

mapfile -t LARGS < "$RATTLE_LOGIC_ARGS"
common=(--threads 1 --crate-name gpu_fp32_stability --library-crates core
    --interface "$RATTLE_LOGIC_BUNDLE/core/core.rti"
    --contracts "$RATTLE_LOGIC_BUNDLE/core/core.contracts"
    --checked-logic "$RATTLE_LOGIC_BUNDLE/checked"
    --logic-hashes "$RATTLE_LOGIC_BUNDLE/logic.hashes"
    "${LARGS[@]}"
    --antt Lib.antt=Lib.antt
    --antt Fp32GpuStabilityBounds.antt=Fp32GpuStabilityBounds.antt)

"$RATTLE_COMPILER" theorem --output gpu_fp32_stability.theorem "${common[@]}" gpu_fp32_stability.rt
"$RATTLE_COMPILER" typing --output gpu_fp32_stability.typing "${common[@]}" gpu_fp32_stability.theorem
echo "POSITIVE_THEOREM_AND_TYPING_OK"

for m in mutant_nan_admit mutant_fp32_overflow mutant_unbounded_edm mutant_euler_ascend mutant_rollback_regress mutant_2pass_breakeven; do
    set +e
    "$RATTLE_COMPILER" theorem --output "${m}.theorem" "${common[@]}" "${m}.rt" > "${m}.log" 2>&1
    rc=$?
    set -e
    echo "$m rc=$rc"
    test "$rc" -eq 1
done
echo "ALL_6_NEGATIVE_MUTANTS_REJECTED_OK"
