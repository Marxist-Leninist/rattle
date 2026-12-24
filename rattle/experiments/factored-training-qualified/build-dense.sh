#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
c="${RATTLE_COMPILER:?Set RATTLE_COMPILER}"
base="${RATTLE_CORE_DIR:?Set RATTLE_CORE_DIR}"
test "$(sha256sum "$c"|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
for i in rti rtc rtg rto; do sha256sum "$base/core.$i";done
timeout 45 "$c" bodies --threads 1 --crate-name fused --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output fused.rtb fused.rt
(ulimit -v 12582912; timeout 45 "$c" object -O3 --no-fallback --threads 1 --crate-name fused --library-crates core --output fused.rto fused.rtb "$base/core.rtg")
timeout 45 "$c" imports --crate-name fused --output dense-imports.o "$base/core.rto" fused.rto
cc -shared -Wl,-z,nodelete dense-imports.o -pthread -o dense-image.so
timeout 45 "$c" link --unproved --crate-name fused --output librattle_adamw.so --image dense-image.so "$base/core.rto" fused.rto
nm -D librattle_adamw.so |grep ' T rattle_adamw_fused$'
cc -O3 -march=native -ffp-contract=off -fno-math-errno -shared -fPIC dense-reference.c -lm -o libc_adamw.so
sha256sum librattle_adamw.so libc_adamw.so
