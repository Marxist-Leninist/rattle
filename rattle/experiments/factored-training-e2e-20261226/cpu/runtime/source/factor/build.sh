#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
c=/opt/sg-private/rattle-toolchain-20261219/compiler
base=/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out
test "$(sha256sum "$c"|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
for i in rti rtc rtg rto; do sha256sum "$base/core.$i";done
timeout 45 "$c" bodies --threads 1 --crate-name factor --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output factor.rtb factor.rt
(ulimit -v 12582912; timeout 45 "$c" object -O3 --no-fallback --threads 1 --crate-name factor --library-crates core --output factor.rto factor.rtb "$base/core.rtg")
timeout 45 "$c" imports --crate-name factor --output imports.o "$base/core.rto" factor.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
timeout 45 "$c" link --unproved --crate-name factor --output librattle_factor.so --image image.so "$base/core.rto" factor.rto
nm -D librattle_factor.so |grep ' T factor_update$'
cc -O3 -march=native -ffp-contract=off -fno-math-errno -shared -fPIC reference.c -lm -o libc_factor.so
sha256sum librattle_factor.so libc_factor.so
