#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

R="${RATTLE_COMPILER:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
BASE="${RATTLE_CORE_DIR:-/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out}"

"$R" bodies --threads 1 --crate-name analytical_engine --library-crates core \
    --interface "$BASE/core.rti" --codegen-interface "$BASE/core.rtc" \
    --output analytical_engine.rtb analytical_engine.rt
"$R" object -O3 --no-fallback --threads 1 --crate-name analytical_engine --library-crates core \
    --output analytical_engine.rto analytical_engine.rtb "$BASE/core.rtg"
"$R" imports --crate-name analytical_engine --output analytical_engine_imp.o "$BASE/core.rto" analytical_engine.rto
cc -shared -Wl,-z,nodelete analytical_engine_imp.o -pthread -o analytical_engine_base.so
"$R" link --unproved --crate-name analytical_engine --output librattle_analytical_engine.so \
    --image analytical_engine_base.so "$BASE/core.rto" analytical_engine.rto

echo "ANALYTICAL_ENGINE_BUILD_OK"
ls -lh librattle_analytical_engine.so
