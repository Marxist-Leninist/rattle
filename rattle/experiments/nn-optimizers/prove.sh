#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
RATTLE="${RATTLE:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
LOGIC_ROOT="${LOGIC_ROOT:-/opt/sg-private/claude-rattle-i5-20261221/fork}"
CALL_TABLE="${CALL_TABLE:-/opt/sg-private/q4-llama-rattle-msi-385b1535/table/src}"
LOGIC_HASHES="${LOGIC_HASHES:-/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/linux.hashes}"
CHECKED_LOGIC="${CHECKED_LOGIC:-/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/checked-linux}"

# Enforce exact source identity between policy.rt and the verified prefix of main.rt
python3 - <<'PY'
from pathlib import Path
m = Path('main.rt').read_text()
p = Path('policy.rt').read_text()
assert p.rstrip() + '\n' == m[:m.index('fn main()->u8')].rstrip() + '\n', "policy.rt drifted from main.rt"
PY

args=(--threads 1 --crate-name nn_opt_policy --logic-hashes "$LOGIC_HASHES" --checked-logic "$CHECKED_LOGIC")
while IFS=$'\t' read -r name path; do
  if [[ "$name" == RattleCallTable ]]; then path="$CALL_TABLE"; else path="$LOGIC_ROOT/$path"; fi
  args+=(--logic "$name=$path")
done < logic.tsv
proof=(--antt "Lib.antt=$PWD/Lib.antt")

check_mem() {
  local avail
  avail=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
  if (( avail < 6291456 )); then echo "LOW MEM: ${avail} kB"; exit 99; fi
}

mkdir -p proofs
check_mem
echo "[1/4] Proving main.rt (theorem)..."
nice -n 10 timeout 120 "$RATTLE" theorem --output proofs/nn_opt.theorem "${args[@]}" "${proof[@]}" main.rt > proofs/theorem.log 2>&1
echo "[2/4] Type-checking MIR & statics (typing)..."
nice -n 10 timeout 120 "$RATTLE" typing --output proofs/nn_opt.typing "${args[@]}" proofs/nn_opt.theorem > proofs/typing.log 2>&1
echo "[3/4] Linking verified native ELF (verdict)..."
nice -n 10 timeout 120 "$RATTLE" verdict --output proofs/nn_opt.elf "${args[@]}" proofs/nn_opt.theorem > proofs/verdict.log 2>&1
rc=0; ./proofs/nn_opt.elf || rc=$?
echo "Native verdict ELF exit code: $rc (expected 42)"
test "$rc" -eq 42

echo "[4/4] Checking 6 negative soundness mutants (all MUST be rejected)..."
check_neg() {
  local src="$1"; local fn_name="$2"; local goal_key="$3"; local out="proofs/${src%.rt}.theorem"
  local mrc=0
  check_mem
  nice -n 10 timeout 120 "$RATTLE" theorem --output "$out" "${args[@]}" "${proof[@]}" "$src" > "$out.log" 2>&1 || mrc=$?
  if [[ "$mrc" -ne 1 ]]; then
    echo "FAIL: $src exited $mrc (expected 1)"
    tail -n 20 "$out.log"
    exit 1
  fi
  if ! grep -q "$fn_name" "$out.log"; then
    echo "FAIL: $src did not reference $fn_name"
    tail -n 20 "$out.log"
    exit 1
  fi
  if ! grep -qE "(goal does not follow|has goals that its tactic doesn't prove)" "$out.log"; then
    echo "FAIL: $src did not report proof rejection"
    tail -n 20 "$out.log"
    exit 1
  fi
  if ! grep -q "$goal_key" "$out.log"; then
    echo "FAIL: $src did not reference goal $goal_key"
    tail -n 20 "$out.log"
    exit 1
  fi
  echo "  REJECTED (rc=1, $fn_name / $goal_key): $src"
}

check_neg mutant-state-bytes.rt opt_state_bytes adamw
check_neg mutant-step-boundary.rt quad_scaled_next_err strict_contract
check_neg mutant-lyapunov.rt quad_lyapunov_drop fail_err0
check_neg mutant-span-overlap.rt opt_span_ok2 sep_wg
check_neg mutant-gpu-grid.rt gpu_grid_blocks cover
check_neg mutant-selector-budget.rt opt_eligible sound
echo "ALL_15_THEOREMS_AND_6_NEGATIVE_CONTROLS_PASSED"
