#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_BIN:?pinned Rattle compiler}"
: "${RATTLE_CORE_DIR:?pinned core.rti and core.contracts directory}"
: "${RATTLE_CHECKED_LOGIC:?checked logic directory}"
: "${RATTLE_LOGIC_HASHES:?logic hashes file}"
: "${RATTLE_LOGIC_ARGS_FILE:?newline-separated --logic arguments}"
mapfile -t LOGIC <"$RATTLE_LOGIC_ARGS_FILE"
mkdir -p out-training-proof
for target in dyadic_backward adamw_gpu; do
 common=(--threads 1 --crate-name "${target}_verify" --library-crates core --interface "$RATTLE_CORE_DIR/core.rti" --contracts "$RATTLE_CORE_DIR/core.contracts" --checked-logic "$RATTLE_CHECKED_LOGIC" --logic-hashes "$RATTLE_LOGIC_HASHES" "${LOGIC[@]}" --antt Lib.antt=proofs/Dyadic.antt)
 "$RATTLE_BIN" theorem --output "out-training-proof/$target.theorem" "${common[@]}" "src/${target}_verify.rt"
 "$RATTLE_BIN" typing --output "out-training-proof/$target.typing" "${common[@]}" "out-training-proof/$target.theorem"
 python3 - "$target" <<'PY'
from pathlib import Path
import sys
k=sys.argv[1];s=Path(f'src/{k}_verify.rt').read_text();old,new=('{ i+d*32 }','{ i+(d-1)*32 }') if k=='dyadic_backward' else ('step<=160 }','step<=161 }');assert s.count(old)==1;Path(f'out-training-proof/{k}-mutant.rt').write_text(s.replace(old,new))
PY
 n=0; "$RATTLE_BIN" theorem --output "out-training-proof/$target-mutant.theorem" "${common[@]}" "out-training-proof/$target-mutant.rt" >"out-training-proof/$target-mutant.log" 2>&1 || n=$?
 test "$n" -eq 1;test ! -s "out-training-proof/$target-mutant.theorem";grep -E 'goal returns-clause-(later|exact|inverse|only)' "out-training-proof/$target-mutant.log"
 sha256sum "src/${target}_verify.rt" "out-training-proof/$target.theorem" "out-training-proof/$target.typing"
done
