#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source env.sh
c="$RATTLE_COMPILER"
base="$RATTLE_CODEGEN_BASE"
test -f "$base/core.rto"
nice -n 10 "$c" bodies --threads 1 --crate-name counts13b_longctx_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output counts13b_longctx.rtb counts13b_longctx_export.rt
nice -n 10 "$c" object -O3 --threads 1 --crate-name counts13b_longctx_export --library-crates core --output counts13b_longctx.rto counts13b_longctx.rtb "$base/core.rtg"
nice -n 10 "$c" imports --crate-name counts13b_longctx_export --output imports.o "$base/core.rto" counts13b_longctx.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
nice -n 10 "$c" link --unproved --crate-name counts13b_longctx_export --output librattle_counts13b_longctx.so --image image.so "$base/core.rto" counts13b_longctx.rto
cc -O3 -march=ivybridge -mno-avx2 -mno-fma -mno-bmi -mno-bmi2 -fPIC -shared \
   counts13b_longctx_engine.c -L. -lrattle_counts13b_longctx -Wl,-rpath,'$ORIGIN' -lm \
   -o libcounts13b_longctx_engine.so
