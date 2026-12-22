#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source env.sh
c="$RATTLE_COMPILER"
base="$RATTLE_CODEGEN_BASE"
test -f "$base/core.rto"
"$c" bodies --threads 1 --crate-name tf_nonneural_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output tf_nonneural.rtb tf_nonneural_export.rt
"$c" object -O3 --threads 1 --crate-name tf_nonneural_export --library-crates core --output tf_nonneural.rto tf_nonneural.rtb "$base/core.rtg"
"$c" imports --crate-name tf_nonneural_export --output imports.o "$base/core.rto" tf_nonneural.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name tf_nonneural_export --output librattle_tf_equiv.so --image image.so "$base/core.rto" tf_nonneural.rto
