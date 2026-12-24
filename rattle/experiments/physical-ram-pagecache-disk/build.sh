#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

R="${RATTLE_COMPILER:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
BASE="${RATTLE_CORE_DIR:-/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out}"

"$R" bodies --threads 1 --crate-name spill_engine --library-crates core     --interface "$BASE/core.rti" --codegen-interface "$BASE/core.rtc"     --output spill_engine.rtb spill_engine.rt
"$R" object -O3 --no-fallback --threads 1 --crate-name spill_engine --library-crates core     --output spill_engine.rto spill_engine.rtb "$BASE/core.rtg"
"$R" imports --crate-name spill_engine --output spill_imp.o "$BASE/core.rto" spill_engine.rto
cc -shared -Wl,-z,nodelete spill_imp.o -pthread -o spill_base.so
"$R" link --unproved --crate-name spill_engine --output spill_engine.so     --image spill_base.so "$BASE/core.rto" spill_engine.rto
cc -O2 -Wall -Wextra -Werror measure_phys_io.c -ldl -o measure_phys_io
echo "BUILD_OK"
