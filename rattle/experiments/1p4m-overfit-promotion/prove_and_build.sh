#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
R="${RATTLE:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
LOGIC_ROOT="/opt/sg-private/claude-rattle-i5-20261221/fork"
CALL_TABLE="/opt/sg-private/q4-llama-rattle-msi-385b1535/table/src"
LOGIC_HASHES="/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/linux.hashes"
CHECKED_LOGIC="/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/checked-linux"
CORE="/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out"

args=(--threads 1 --crate-name stab_pol --logic-hashes "$LOGIC_HASHES" --checked-logic "$CHECKED_LOGIC")
while IFS=$'\t' read -r name path; do
  if [[ "$name" == RattleCallTable ]]; then path="$CALL_TABLE"; else path="$LOGIC_ROOT/$path"; fi
  args+=(--logic "$name=$path")
done < logic.tsv
proof=(--antt "Lib.antt=$PWD/Lib.antt")

mkdir -p out
echo "[1/5] Proving 12 #[total] stability/schedule/clip/overfit theorems..."
timeout 90 nice -n 10 "$R" theorem --output out/stab.theorem "${args[@]}" "${proof[@]}" main.rt
echo "[2/5] Checking MIR typing..."
timeout 90 nice -n 10 "$R" typing --output out/stab.typing "${args[@]}" out/stab.theorem
echo "[3/5] Building native verdict ELF..."
timeout 90 nice -n 10 "$R" verdict --output out/stab.elf "${args[@]}" out/stab.theorem
rc=0; ./out/stab.elf || rc=$?; test "$rc" -eq 42
echo "Native verdict ELF exit code: $rc (expected 42)"

echo "[4/5] Checking 5 negative soundness mutants..."
neg() {
  local src="$1" fn_name="$2" goal="$3" outf="$4" rc=0
  timeout 60 nice -n 10 "$R" theorem --output "out/$outf" "${args[@]}" "${proof[@]}" "$src" > "out/$outf.log" 2>&1 || rc=$?
  test "$rc" -eq 1
  grep -q "$fn_name" "out/$outf.log"
  grep -q "$goal" "out/$outf.log"
  grep -Eq "(goal does not follow|has goals that its tactic doesn't prove)" "out/$outf.log"
  echo "  REJECTED (rc=1, $fn_name / $goal): $src"
}
neg mutant-lr-exceed.rt lr_warmup_linear bounded m1.theorem
neg mutant-clip-unbound.rt grad_clip_scale_q16 clipped_bound m2.theorem
neg mutant-overfit-ignore.rt overfit_guard_trip trips_on_blowup m3.theorem
neg mutant-single-seed.rt promote_long_run_3seed reject_lt3_seeds m4.theorem
neg mutant-promote-overfit.rt promote_long_run_3seed reject_overfit_trip m5.theorem

echo "[5/5] Compiling native -O3 librattle_stable_opt.so..."
"$R" bodies --threads 1 --crate-name stable_opt --library-crates core --interface "$CORE/core.rti" --codegen-interface "$CORE/core.rtc" --output out/stable_opt.rtb stable_kernels.rt
"$R" object -O3 --no-fallback --threads 1 --crate-name stable_opt --library-crates core --output out/stable_opt.rto out/stable_opt.rtb "$CORE/core.rtg"
"$R" imports --crate-name stable_opt --output out/stable_opt-imports.o "$CORE/core.rto" out/stable_opt.rto
cc -shared -Wl,-z,nodelete out/stable_opt-imports.o -pthread -o out/stable_opt-base.so
"$R" link --unproved --crate-name stable_opt --output librattle_stable_opt.so --image out/stable_opt-base.so "$CORE/core.rto" out/stable_opt.rto
nm -D librattle_stable_opt.so | grep ' T rattle_'
echo "ALL_12_STABILITY_THEOREMS_5_MUTANTS_AND_FUSED_CLIP_DSO_PASSED"
