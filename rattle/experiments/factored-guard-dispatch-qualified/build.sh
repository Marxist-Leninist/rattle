#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
c="${RATTLE_COMPILER:?set compiler path}"
base="${RATTLE_CORE_DIR:?set core artifacts}"
test "$(sha256sum "$c"|cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a
for i in rti rtc rtg rto; do sha256sum "$base/core.$i";done
timeout 45 "$c" bodies --threads 1 --crate-name selector --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output selector.rtb selector.rt
(ulimit -v 12582912; timeout 45 "$c" object -O3 --no-fallback --threads 1 --crate-name selector --library-crates core --output selector.rto selector.rtb "$base/core.rtg")
timeout 45 "$c" imports --crate-name selector --output imports.o "$base/core.rto" selector.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
timeout 45 "$c" link --unproved --crate-name selector --output librattle_selector.so --image image.so "$base/core.rto" selector.rto
nm -D librattle_selector.so |grep ' T select_runtime$'
