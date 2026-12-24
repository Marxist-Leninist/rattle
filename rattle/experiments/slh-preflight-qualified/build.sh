#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
c="${RATTLE_COMPILER:?set compiler path}"
base="${RATTLE_CORE_DIR:?set core artifacts}"
test "$(sha256sum "$c"|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
for i in rti rtc rtg rto; do sha256sum "$base/core.$i";done
timeout 45 "$c" bodies --threads 1 --crate-name slh --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output slh.rtb slh.rt
(ulimit -v 12582912; timeout 45 "$c" object -O3 --no-fallback --threads 1 --crate-name slh --library-crates core --output slh.rto slh.rtb "$base/core.rtg")
timeout 45 "$c" imports --crate-name slh --output imports.o "$base/core.rto" slh.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
timeout 45 "$c" link --unproved --crate-name slh --output librattle_slh.so --image image.so "$base/core.rto" slh.rto
nm -D librattle_slh.so |grep ' T slh_preflight$'
