#!/bin/bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
R="${RATTLE:?set RATTLE to pinned compiler}"
VCHK="${VCHK:?set VCHK to checked logic dir}"
HASHES="${HASHES:?set HASHES to verdict logic hashes}"
CORE_DIR="${CORE_DIR:?set CORE_DIR to proved core dir}"
LOGIC_ARGS_FILE="${LOGIC_ARGS_FILE:?set LOGIC_ARGS_FILE to logic args file}"
mapfile -t LOGIC < "$LOGIC_ARGS_FILE"
COMMON=(--threads 1 --library-crates core --interface "$CORE_DIR/core.rti" --contracts "$CORE_DIR/core.contracts" --checked-logic "$VCHK" --logic-hashes "$HASHES" "${LOGIC[@]}")

"$R" theorem --crate-name sparse_milp_cert "${COMMON[@]}"   --antt "Lib.antt=$D/Lib.antt" --antt "SparseMilpCertBounds.antt=$D/SparseMilpCertBounds.antt"   --output "$D/sparse_milp_cert.theorem" "$D/sparse_milp_cert_contracts.rt"
"$R" typing --crate-name sparse_milp_cert "${COMMON[@]}"   --output "$D/sparse_milp_cert.typing" "$D/sparse_milp_cert.theorem"
"$R" verdict --crate-name sparse_milp_cert --threads 1 --library-crates core   --checked-logic "$VCHK" --logic-hashes "$HASHES" "${LOGIC[@]}"   --output "$D/sparse_milp_cert_verdict.elf" "$CORE_DIR/core.theorem" "$D/sparse_milp_cert.theorem"
chmod +x "$D/sparse_milp_cert_verdict.elf"
"$D/sparse_milp_cert_verdict.elf"
for m in "$D"/mutants/m*.rt; do
  set +e
  "$R" theorem --crate-name sparse_milp_cert "${COMMON[@]}"     --antt "Lib.antt=$D/Lib.antt" --antt "SparseMilpCertBounds.antt=$D/SparseMilpCertBounds.antt"     --output "${m%.rt}.theorem" "$m" >/dev/null 2>&1
  rc=$?
  set -e
  echo "$(basename "$m") rc=$rc"
  test "$rc" = 1
done
