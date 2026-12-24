#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
R="${RATTLE:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
LOGIC_ROOT="/opt/sg-private/claude-rattle-i5-20261221/fork"
CALL_TABLE="/opt/sg-private/q4-llama-rattle-msi-385b1535/table/src"
LOGIC_HASHES="/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/linux.hashes"
CHECKED_LOGIC="/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/checked-linux"
CORE="/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out"

args=(--threads 1 --crate-name hw_dispatch --logic-hashes "$LOGIC_HASHES" --checked-logic "$CHECKED_LOGIC")
while IFS=$'\t' read -r name path; do
  if [[ "$name" == RattleCallTable ]]; then path="$CALL_TABLE"; else path="$LOGIC_ROOT/$path"; fi
  args+=(--logic "$name=$path")
done < logic.tsv
proof=(--antt "Lib.antt=$PWD/Lib.antt")

mkdir -p out
echo "[1/5] Proving 10 #[total] GPU/ISA compatibility & lowering theorems..."
timeout 90 nice -n 10 "$R" theorem --output out/hw.theorem "${args[@]}" "${proof[@]}" main.rt
echo "[2/5] Checking MIR typing..."
timeout 90 nice -n 10 "$R" typing --output out/hw.typing "${args[@]}" out/hw.theorem
echo "[3/5] Building native verdict ELF..."
timeout 90 nice -n 10 "$R" verdict --output out/hw.elf "${args[@]}" out/hw.theorem
rc=0; ./out/hw.elf || rc=$?; test "$rc" -eq 42
echo "Native verdict ELF exit code: $rc (expected 42)"

echo "[4/5] Verifying 4 negative soundness mutants are rejected..."
neg() {
  local src="$1" fn_name="$2" goal="$3" outf="$4" rc=0
  timeout 60 nice -n 10 "$R" theorem --output "out/$outf" "${args[@]}" "${proof[@]}" "$src" > "out/$outf.log" 2>&1 || rc=$?
  test "$rc" -eq 1
  grep -q "$fn_name" "out/$outf.log"
  grep -q "$goal" "out/$outf.log"
  grep -Eq "(goal does not follow|has goals that its tactic doesn't prove)" "out/$outf.log"
  echo "  REJECTED (rc=1, $fn_name / $goal): $src"
}
neg mutant-sm-incompat.rt gpu_sm_compatible no_newer_sm m1.theorem
neg mutant-isa-avx2-i5.rt cpu_isa_compatible reject_higher m2.theorem
neg mutant-lower-unverified.rt lowering_admissible need_parity m3.theorem
neg mutant-vram-reserve.rt gpu_variant_admissible reject_vram_oom m4.theorem

echo "[5/5] Building native -O3 libgpu_dispatch.so..."
"$R" bodies --threads 1 --crate-name gpu_dispatch --library-crates core --interface "$CORE/core.rti" --codegen-interface "$CORE/core.rtc" --output out/gpu_dispatch.rtb export.rt
"$R" object -O3 --no-fallback --threads 1 --crate-name gpu_dispatch --library-crates core --output out/gpu_dispatch.rto out/gpu_dispatch.rtb "$CORE/core.rtg"
"$R" imports --crate-name gpu_dispatch --output out/gpu_dispatch-imports.o "$CORE/core.rto" out/gpu_dispatch.rto
cc -shared -Wl,-z,nodelete out/gpu_dispatch-imports.o -pthread -o out/gpu_dispatch-base.so
"$R" link --unproved --crate-name gpu_dispatch --output libgpu_dispatch.so --image out/gpu_dispatch-base.so "$CORE/core.rto" out/gpu_dispatch.rto
nm -D libgpu_dispatch.so | grep ' T rattle_'
echo "ALL_10_HW_DISPATCH_THEOREMS_4_MUTANTS_AND_DSO_PASSED"
