#!/usr/bin/env bash
set -euo pipefail
: "${HOST_CLOSURE:?exact checked 42-library host bundle directory}"
: "${RATTLE:?exact compatible compiler path}"
D="$(cd "$(dirname "$0")" && pwd)"
cd "$HOST_CLOSURE"
printf '%s  %s\n' f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0 "$RATTLE" | sha256sum -c -
printf '%s  %s\n' 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985 logic.hashes 0b17c876bc7e2c66fc7b1ad633ba786dc7971837b3ad56b7ef5a2e7feedd4435 core.theorem c2ae040363a50bcfe61830343995755b37359bbc3318c4bbee7c9370b8f02f6d core.rti 64aa0cfaec99617ede0e9135485bc82310c0601301fe4a99db3433667d042a6d core.contracts | sha256sum -c -
mapfile -t LOGIC < logic.args
ulimit -v 4194304
out="$(mktemp -d)"
run(){ timeout 90s nice -n19 "$RATTLE" "$@"; }
for kind in lane pure; do
 if [[ $kind == lane ]]; then crate=sm75_lane; p="$D/lane"; src=lane.rt; mutants=(mutant-index.rt mutant-exit.rt mutant-overlap.rt); extra=(--antt "Lib.antt=$p/Lib.antt"); else crate=pure_get_output; p="$D/pure-emitter"; src=pure-refined.rt; mutants=(refined-mutant-zero.rt refined-mutant-metadata.rt); extra=(--antt "Lib.antt=$p/Lib.antt" --antt "Invariants.antt=$p/Invariants.antt"); fi
 common=(--threads 1 --crate-name "$crate" --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
 withcore=("${common[@]}" --interface core.rti --contracts core.contracts)
 run theorem "${withcore[@]}" "${extra[@]}" --output "$out/$kind.theorem" "$p/$src"
 run typing "${withcore[@]}" --output "$out/$kind.typing" "$out/$kind.theorem"
 run verdict "${common[@]}" --output "$out/$kind.elf" core.theorem "$out/$kind.theorem"
 rc=0; timeout 5s "$out/$kind.elf" || rc=$?; test "$rc" -eq 42
 test ! -e "$out/$kind.elf.axioms"
 for m in "${mutants[@]}"; do
  rc=0; run theorem "${withcore[@]}" "${extra[@]}" --output "$out/$m.theorem" "$p/$m" >"$out/$m.log" 2>&1 || rc=$?
  test "$rc" -eq 1
  grep -q "has goals that its tactic doesn't prove" "$out/$m.log"
 done
done
printf 'Qualified executable and controls complete in %s\n' "$out"
