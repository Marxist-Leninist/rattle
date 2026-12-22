#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source env.sh
c="$RATTLE_COMPILER"
base="$RATTLE_CODEGEN_BASE"
test -f "$base/core.rto"
"$c" bodies --threads 1 --crate-name movecap_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output movecap.rtb movecap_export.rt
"$c" object -O3 --threads 1 --crate-name movecap_export --library-crates core --output movecap.rto movecap.rtb "$base/core.rtg"
"$c" imports --crate-name movecap_export --output imports.o "$base/core.rto" movecap.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name movecap_export --output librattle_movecap.so --image image.so "$base/core.rto" movecap.rto
