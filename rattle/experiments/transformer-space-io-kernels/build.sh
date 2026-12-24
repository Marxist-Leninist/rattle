#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

R="${RATTLE_COMPILER:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
BASE="${RATTLE_CORE_DIR:-/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out}"

build_rattle_so() {
    local crate="$1"
    local src="$2"
    local out="$3"
    "$R" bodies --threads 1 --crate-name "$crate" --library-crates core         --interface "$BASE/core.rti" --codegen-interface "$BASE/core.rtc"         --output "${crate}.rtb" "$src"
    "$R" object -O3 --no-fallback --threads 1 --crate-name "$crate" --library-crates core         --output "${crate}.rto" "${crate}.rtb" "$BASE/core.rtg"
    "$R" imports --crate-name "$crate" --output "${crate}_imp.o" "$BASE/core.rto" "${crate}.rto"
    cc -shared -Wl,-z,nodelete "${crate}_imp.o" -pthread -o "${crate}_base.so"
    "$R" link --unproved --crate-name "$crate" --output "$out"         --image "${crate}_base.so" "$BASE/core.rto" "${crate}.rto"
}

build_rattle_so tf_kernels tf_kernels.rt tf_kernels.so
build_rattle_so emit_tf_ptx emit_tf_ptx.rt emit_tf_ptx.so
cc -O3 -Wall -Wextra -Werror -shared -fPIC tf_baseline.c -lm -o tf_c_o3.so
cc -O3 -march=native -Wall -Wextra -Werror -shared -fPIC tf_baseline.c -lm -o tf_c_native.so
cc -O3 -march=native -ffast-math -Wall -Wextra -Werror -shared -fPIC tf_baseline.c -lm -o tf_c_fastmath.so
cc -O2 -Wall -Wextra -Werror trace_cpu_steps.c -ldl -lm -o trace_cpu_steps
echo "BUILD_OK"
