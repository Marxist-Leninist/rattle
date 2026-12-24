#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

R="${RATTLE_COMPILER:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
BASE="${RATTLE_CORE_DIR:-/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out}"

"$R" bodies --threads 1 --crate-name universal_tower --library-crates core \
    --interface "$BASE/core.rti" --codegen-interface "$BASE/core.rtc" \
    --output universal_tower.rtb universal_tower_engine.rt
"$R" object -O3 --no-fallback --threads 1 --crate-name universal_tower --library-crates core \
    --output universal_tower.rto universal_tower.rtb "$BASE/core.rtg"
"$R" imports --crate-name universal_tower --output universal_tower_imp.o "$BASE/core.rto" universal_tower.rto
cc -shared -Wl,-z,nodelete universal_tower_imp.o -pthread -o universal_tower_base.so
"$R" link --unproved --crate-name universal_tower --output librattle_universal_tower.so \
    --image universal_tower_base.so "$BASE/core.rto" universal_tower.rto

echo "UNIVERSAL_TOWER_BUILD_OK"
ls -lh librattle_universal_tower.so
