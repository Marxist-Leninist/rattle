#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source env.sh
c="$RATTLE_COMPILER"
base="$RATTLE_CODEGEN_BASE"
test -f "$base/core.rto"
"$c" bodies --threads 1 --crate-name ar_ks_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output ar_ks.rtb ar_ks_export.rt
"$c" object -O3 --threads 1 --crate-name ar_ks_export --library-crates core --output ar_ks.rto ar_ks.rtb "$base/core.rtg"
"$c" imports --crate-name ar_ks_export --output imports.o "$base/core.rto" ar_ks.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name ar_ks_export --output librattle_ar_ks.so --image image.so "$base/core.rto" ar_ks.rto
