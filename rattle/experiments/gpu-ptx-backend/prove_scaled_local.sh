#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
RATTLE_BIN=${RATTLE_BIN:-/opt/sg-private/rattle-toolchain-20261219/compiler}
RATTLE_CORE_DIR=${RATTLE_CORE_DIR:-/opt/sg-private/q4-llama-rattle-msi-385b1535/core}
RATTLE_CHECKED_LOGIC=${RATTLE_CHECKED_LOGIC:-/opt/sg-private/q4-llama-rattle-msi-385b1535/checked}
RATTLE_LOGIC_HASHES=${RATTLE_LOGIC_HASHES:-/opt/sg-private/q4-llama-rattle-msi-385b1535/logic.hashes}
RATTLE_LOGIC_ARGS_FILE=${RATTLE_LOGIC_ARGS_FILE:-/mnt/geth-vol1/counts13b-repeat-guard.JBP8EV/logic.args}
mapfile -t LOGIC <"$RATTLE_LOGIC_ARGS_FILE"
mkdir -p out-scaled-proof
for target in dyadic_scaled dyadic_scaled_backward adamw_scaled; do
  common=(--threads 1 --crate-name "${target}_verify" --library-crates core --interface "$RATTLE_CORE_DIR/core.rti" --contracts "$RATTLE_CORE_DIR/core.contracts" --checked-logic "$RATTLE_CHECKED_LOGIC" --logic-hashes "$RATTLE_LOGIC_HASHES" "${LOGIC[@]}" --antt Lib.antt=proofs/Dyadic.antt)
  echo "=== Proving $target ==="
  "$RATTLE_BIN" theorem --output "out-scaled-proof/$target.theorem" "${common[@]}" "src/${target}_verify.rt"
  "$RATTLE_BIN" typing --output "out-scaled-proof/$target.typing" "${common[@]}" "out-scaled-proof/$target.theorem"
  python3 - "$target" <<'PY'
from pathlib import Path
import sys
k = sys.argv[1]
s = Path(f'src/{k}_verify.rt').read_text()
if k == 'dyadic_scaled':
    old, new = '{ i-d*128 }', '{ i-(d-1)*128 }'
elif k == 'dyadic_scaled_backward':
    old, new = '{ i+d*128 }', '{ i+(d-1)*128 }'
else:
    old, new = 'step<=10000 }', 'step<=10001 }'
assert s.count(old) == 1, (k, old)
Path(f'out-scaled-proof/{k}-mutant.rt').write_text(s.replace(old, new))
PY
  n=0
  "$RATTLE_BIN" theorem --output "out-scaled-proof/$target-mutant.theorem" "${common[@]}" "out-scaled-proof/$target-mutant.rt" >"out-scaled-proof/$target-mutant.log" 2>&1 || n=$?
  test "$n" -eq 1
  test ! -s "out-scaled-proof/$target-mutant.theorem"
  grep -E 'goal returns-clause-(earlier|later|exact|inverse|only)' "out-scaled-proof/$target-mutant.log" | head -n 3
  sha256sum "src/${target}_verify.rt" "out-scaled-proof/$target.theorem" "out-scaled-proof/$target.typing"
done
echo "ALL_SCALED_PROOFS_AND_MUTANTS_PASSED"
