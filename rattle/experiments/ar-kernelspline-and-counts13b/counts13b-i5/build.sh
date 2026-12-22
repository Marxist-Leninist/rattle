#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source env.sh
c="$RATTLE_COMPILER"
base="$RATTLE_CODEGEN_BASE"
test -f "$base/core.rto"
"$c" bodies --threads 1 --crate-name counts13b_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output counts13b.rtb counts13b_export.rt
"$c" object -O3 --threads 1 --crate-name counts13b_export --library-crates core --output counts13b.rto counts13b.rtb "$base/core.rtg"
"$c" imports --crate-name counts13b_export --output imports.o "$base/core.rto" counts13b.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name counts13b_export --output librattle_counts13b.so --image image.so "$base/core.rto" counts13b.rto
