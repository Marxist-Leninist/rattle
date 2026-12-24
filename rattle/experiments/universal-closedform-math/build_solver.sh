#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

R="${RATTLE_COMPILER:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
BASE="${RATTLE_CORE_DIR:-/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out}"

"$R" bodies --threads 1 --crate-name universal_solver --library-crates core \
    --interface "$BASE/core.rti" --codegen-interface "$BASE/core.rtc" \
    --output universal_solver.rtb universal_solver.rt
"$R" object -O3 --no-fallback --threads 1 --crate-name universal_solver --library-crates core \
    --output universal_solver.rto universal_solver.rtb "$BASE/core.rtg"
"$R" imports --crate-name universal_solver --output universal_solver_imp.o "$BASE/core.rto" universal_solver.rto
cc -shared -Wl,-z,nodelete universal_solver_imp.o -pthread -o universal_solver_base.so
"$R" link --unproved --crate-name universal_solver --output librattle_universal_solver.so \
    --image universal_solver_base.so "$BASE/core.rto" universal_solver.rto

echo "UNIVERSAL_SOLVER_BUILD_OK"
ls -lh librattle_universal_solver.so
