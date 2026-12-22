#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source env.sh
c="$RATTLE_COMPILER"
base="$RATTLE_CODEGEN_BASE"
test -f "$base/core.rto"
"$c" bodies --threads 1 --crate-name router_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output router.rtb router_export.rt
"$c" object -O3 --threads 1 --crate-name router_export --library-crates core --output router.rto router.rtb "$base/core.rtg"
"$c" imports --crate-name router_export --output imports.o "$base/core.rto" router.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name router_export --output librattle_router.so --image image.so "$base/core.rto" router.rto
