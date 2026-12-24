#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

: "${RATTLE:?path to pinned Rattle compiler binary}"
: "${LOGIC_ROOT:?path to compatible Rattle fork checkout}"
: "${CORE_RTI:?path to prechecked core.rti}"
: "${CORE_CONTRACTS:?path to prechecked core.contracts}"
: "${CHECKED_LOGIC:?path to prechecked Linux logic directory}"
: "${LOGIC_HASHES:?path to logic.hashes manifest}"
: "${CALL_TABLE:?path to generated RattleCallTable src directory}"

args=(
  --threads 1
  --crate-name hw_selector
  --library-crates core
  --interface "$CORE_RTI"
  --contracts "$CORE_CONTRACTS"
  --checked-logic "$CHECKED_LOGIC"
  --logic-hashes "$LOGIC_HASHES"
)
while IFS=$'\t' read -r name rel; do
  if [[ "$name" == "RattleCallTable" ]]; then
    args+=(--logic "$name=$CALL_TABLE")
  else
    args+=(--logic "$name=$LOGIC_ROOT/$rel")
  fi
done < logic.tsv

check_one() {
  local name="$1"
  local rt="$2"
  local antt_model="$3"
  local expect_rc="$4"
  local expect_pat="$5"

  local avail
  avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  if [ "$avail" -lt 2500000 ]; then
    echo "ADMISSION_LOW_MEM avail=$avail"; exit 3
  fi

  set +e
  (ulimit -v 3145728; timeout 45s nice -n 15 ionice -c3 \
    "$RATTLE" theorem --output "$name.theorem" "${args[@]}" \
    --antt Lib.antt=Lib.antt \
    --antt Asymptotic.antt=Asymptotic.antt \
    --antt "BottleneckModel.antt=$antt_model" \
    "$rt") >"$name-theorem.log" 2>&1
  local rc=$?
  set -e
  echo "[$name] theorem rc=$rc (expected $expect_rc)"
  if [ "$rc" -ne "$expect_rc" ]; then
    tail -n 30 "$name-theorem.log"
    exit 1
  fi
  if [ "$expect_rc" -eq 0 ]; then
    (ulimit -v 3145728; timeout 45s nice -n 15 ionice -c3 \
      "$RATTLE" typing --output "$name.typing" "${args[@]}" \
      --antt Lib.antt=Lib.antt \
      --antt Asymptotic.antt=Asymptotic.antt \
      --antt "BottleneckModel.antt=$antt_model" \
      "$name.theorem") >"$name-typing.log" 2>&1
    echo "[$name] typing rc=0"
  else
    if ! grep -q "$expect_pat" "$name-theorem.log"; then
      echo "FAIL [$name]: expected goal pattern '$expect_pat' not found"
      tail -n 20 "$name-theorem.log"
      exit 1
    fi
    echo "[$name] rejected on expected goal: $expect_pat"
  fi
}

check_one hw_selector hw_selector.rt BottleneckModel.antt 0 ""
check_one mutant_unsafe_ram mutant_unsafe_ram.rt BottleneckModel.antt 1 "io_plan_fits-returns-clause-ok_ram"
check_one mutant_unverified_fast mutant_unverified_fast.rt BottleneckModel.antt 1 "kernel_feasible-returns-clause-ok_exact"
check_one mutant_stale_hw mutant_stale_hw.rt BottleneckModel.antt 1 "select_compute_kernel_4-returns-clause-recal_hash"
check_one mutant_hardcoded_1mib mutant_hardcoded_1mib.rt BottleneckModel.antt 1 "select_io_plan_4-returns-clause-c2_opt1"
check_one mutant_misclass_io_as_compute mutant_misclass_io_as_compute.rt BottleneckModel.antt 1 "returns-then-io_us-compute_us-clause-storage_dom"
check_one mutant_amdahl hw_selector.rt mutant_amdahl.antt 1 "false-zero-compute-beats-io"

echo "PROVE_ALL_PASSED: 1 verified module + 1 unbounded model + 6 rejected mutants."
