#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
c=/opt/sg-private/rattle-toolchain-20261219/compiler
base=/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out
test "$(sha256sum "$c" | cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
mkdir -p build
(
  cd src
  timeout 45 "$c" bodies --threads 1 --crate-name adamw_opt --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output ../build/adamw_opt.rtb adamw_opt.rt
  (ulimit -v 12582912; timeout 45 "$c" object -O3 --no-fallback --threads 1 --crate-name adamw_opt --library-crates core --output ../build/adamw_opt.rto ../build/adamw_opt.rtb "$base/core.rtg")
  timeout 45 "$c" imports --crate-name adamw_opt --output ../build/adamw_opt_imp.o "$base/core.rto" ../build/adamw_opt.rto
  cc -shared -Wl,-z,nodelete ../build/adamw_opt_imp.o -pthread -o ../build/adamw_opt_img.so
  timeout 45 "$c" link --unproved --crate-name adamw_opt --output ../build/adamw_opt.so --image ../build/adamw_opt_img.so "$base/core.rto" ../build/adamw_opt.rto
  cc -O3 -march=haswell -ffp-contract=off -fno-math-errno -shared -fPIC reference_baselines.c -lm -o ../build/c_avx2.so
  cc -O3 -march=native -ffp-contract=off -fno-math-errno -shared -fPIC reference_baselines.c -lm -o ../build/c_native.so
  cc -O3 -march=native -mprefer-vector-width=512 -ffp-contract=off -fno-math-errno -shared -fPIC reference_baselines.c -lm -o ../build/c_avx512.so
  cc -O3 -march=ivybridge -ffp-contract=off -fno-math-errno -shared -fPIC reference_baselines.c -lm -o ../build/c_ivybridge_avx1.so
  cc -O3 -march=x86-64 -msse2 -mno-avx -ffp-contract=off -fno-math-errno -shared -fPIC reference_baselines.c -lm -o ../build/c_sse2.so
  cc -O2 bench_and_trace.c -ldl -lm -o ../build/bench_and_trace
)
objdump -d -M intel build/adamw_opt.so > build/adamw_opt.dis
objdump -d -M intel build/c_avx2.so > build/c_avx2.dis
objdump -d -M intel build/c_native.so > build/c_native.dis
objdump -d -M intel build/c_avx512.so > build/c_avx512.dis
objdump -d -M intel build/c_ivybridge_avx1.so > build/c_ivybridge_avx1.dis
objdump -d -M intel build/c_sse2.so > build/c_sse2.dis
