#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
c=/opt/sg-private/rattle-toolchain-20261219/compiler
base=/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out
test "$(sha256sum "$c" | cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a

nice -n 10 timeout 60 "$c" bodies --threads 1 --crate-name kernels --library-crates core \
  --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output kernels.rtb kernels.rt
nice -n 10 timeout 60 "$c" object -O3 --no-fallback --threads 1 --crate-name kernels --library-crates core \
  --output kernels.rto kernels.rtb "$base/core.rtg"
nice -n 10 timeout 60 "$c" imports --crate-name kernels --output imports.o "$base/core.rto" kernels.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
nice -n 10 timeout 60 "$c" link --unproved --crate-name kernels --output librattle_adamw_suite.so --image image.so "$base/core.rto" kernels.rto
nm -D librattle_adamw_suite.so | grep -E ' T rattle_(adamw|policy)_'

cc -O3 -mavx2 -mfma -ffp-contract=off -fno-math-errno -shared -fPIC reference.c -lm -o libc_adamw_avx2.so
cc -O3 -march=native -ffp-contract=off -fno-math-errno -shared -fPIC reference.c -lm -o libc_adamw_native.so

objdump -d -M intel librattle_adamw_suite.so > rattle_suite.dis
objdump -d -M intel libc_adamw_avx2.so > c_avx2.dis
objdump -d -M intel libc_adamw_native.so > c_native.dis
sha256sum librattle_adamw_suite.so libc_adamw_avx2.so libc_adamw_native.so
