#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

: "${RATTLE:?path to pinned Rattle compiler binary}"
: "${RATTLE_CODEGEN_CORE:?path to prebuilt core.{rti,rtc,rtg,rto} directory}"

"$RATTLE" bodies --threads 1 --crate-name selector_export --library-crates core \
  --interface "$RATTLE_CODEGEN_CORE/core.rti" \
  --codegen-interface "$RATTLE_CODEGEN_CORE/core.rtc" \
  --output selector.rtb selector_export.rt
"$RATTLE" object -O3 --threads 1 --crate-name selector_export --library-crates core \
  --output selector.rto selector.rtb "$RATTLE_CODEGEN_CORE/core.rtg"
"$RATTLE" imports --crate-name selector_export --output selector_imports.o \
  "$RATTLE_CODEGEN_CORE/core.rto" selector.rto
cc -shared -Wl,-z,nodelete selector_imports.o -pthread -o selector_image.so
"$RATTLE" link --unproved --crate-name selector_export --output librattle_hw_selector.so \
  --image selector_image.so "$RATTLE_CODEGEN_CORE/core.rto" selector.rto

cc -O3 -pthread -Wall -Wextra -Werror -o io_calibrate io_calibrate.c

cc -O2 -fno-if-conversion -fno-if-conversion2 -fno-tree-vectorize -march=x86-64 -fPIC -Wall -Wextra -Werror -c k1_branchy.c -o k1_branchy.o
cc -O3 -fno-tree-vectorize -march=x86-64 -fPIC -Wall -Wextra -Werror -c k2_branchless.c -o k2_branchless.o
cc -O3 -mavx2 -mbmi2 -fPIC -Wall -Wextra -Werror -c k3_avx2.c -o k3_avx2.o
cc -O3 -mavx512f -mavx512bw -mavx512vl -mavx2 -fPIC -Wall -Wextra -Werror -c k4_avx512.c -o k4_avx512.o
cc -O3 -mavx2 -fPIC -Wall -Wextra -Werror -c k5_broken.c -o k5_broken.o

cc -O3 -Wall -Wextra -Werror -o compute_bench compute_bench.c k1_branchy.o k2_branchless.o k3_avx2.o k4_avx512.o k5_broken.o
cc -O2 -Wall -Wextra -Werror -o inst_tracer inst_tracer.c
echo "BUILD_ALL_PASSED"
