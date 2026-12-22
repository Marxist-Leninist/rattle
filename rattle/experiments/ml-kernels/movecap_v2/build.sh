#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source env.sh
c="$RATTLE_COMPILER"
base="$RATTLE_CODEGEN_BASE"
test -f "$base/core.rto"
"$c" bodies --threads 1 --crate-name movecap_v2_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output movecap_v2.rtb movecap_v2_export.rt
"$c" object -O3 --threads 1 --crate-name movecap_v2_export --library-crates core --output movecap_v2.rto movecap_v2.rtb "$base/core.rtg"
"$c" imports --crate-name movecap_v2_export --output imports.o "$base/core.rto" movecap_v2.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name movecap_v2_export --output librattle_movecap_v2.so --image image.so "$base/core.rto" movecap_v2.rto
