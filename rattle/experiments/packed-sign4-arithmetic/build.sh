#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_COMPILER:?path to measured Rattle compiler}"
: "${RATTLE_CODEGEN_CORE:?directory containing checked core.rti/core.rtc/core.rtg/core.rto}"
# This reproduced host code requires AVX2; do not execute on i5-3330.
grep -qm1 -w avx2 /proc/cpuinfo || { echo UNSUPPORTED_ISA;exit 78; }
c="$RATTLE_COMPILER"; base="$RATTLE_CODEGEN_CORE"
"$c" bodies --threads 1 --crate-name pair_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output pair.rtb pair_export.rt
"$c" object -O3 --threads 1 --crate-name pair_export --library-crates core --output pair.rto pair.rtb "$base/core.rtg"
"$c" imports --crate-name pair_export --output imports.o "$base/core.rto" pair.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name pair_export --output librattle_pair.so --image image.so "$base/core.rto" pair.rto
bash bench-build.sh
cc -O3 -fno-tree-vectorize -march=x86-64 -fPIE -pie instruction_classes.c -ldl -o instruction_classes
