#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source env.sh
c="$RATTLE_COMPILER"
base="$RATTLE_CODEGEN_BASE"
test -f "$base/core.rto"
"$c" bodies --threads 1 --crate-name packed_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output packed.rtb packed_export.rt
"$c" object -O3 --threads 1 --crate-name packed_export --library-crates core --output packed.rto packed.rtb "$base/core.rtg"
"$c" imports --crate-name packed_export --output imports.o "$base/core.rto" packed.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name packed_export --output librattle_packed.so --image image.so "$base/core.rto" packed.rto
