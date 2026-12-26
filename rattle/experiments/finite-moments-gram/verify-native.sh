#!/usr/bin/env bash
# Pending native verification recipe; requires compatible fully checked host bundle.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
BASE=${1:?supply absolute path to compatible checked host bundle}
COMPILER=${2:?supply exact verified compatible compiler}
cd "$BASE"
mapfile -t LOGIC < logic.args
ulimit -v 4194304
COMMON=(--threads 1 --crate-name finite_moments --library-crates core --checked-logic checked --logic-hashes logic.hashes "${LOGIC[@]}")
timeout 90s nice -n19 "$COMPILER" theorem "${COMMON[@]}" --interface core.rti --contracts core.contracts --antt Lib.antt="$D/Lib.antt" --output "$D/moments.theorem" "$D/moments.rt"
timeout 90s nice -n19 "$COMPILER" typing "${COMMON[@]}" --interface core.rti --contracts core.contracts --output "$D/moments.typing" "$D/moments.rt"
timeout 90s nice -n19 "$COMPILER" verdict "${COMMON[@]}" --output "$D/moments.elf" core.theorem "$D/moments.theorem"
set +e
timeout 2s "$D/moments.elf"
rc=$?
set -e
test "$rc" = 42
test ! -s "$D/moments.elf.axioms"
echo "Scoped native executable self-test passed; independent native parity and mutants still required."

