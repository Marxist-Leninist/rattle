#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_COMPILER:?}";: "${RATTLE_CODEGEN_CORE:?}"
c="$RATTLE_COMPILER";base="$RATTLE_CODEGEN_CORE"
"$c" bodies --threads 1 --crate-name mont_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output mont.rtb mont_export.rt
"$c" object -O3 --threads 1 --crate-name mont_export --library-crates core --output mont.rto mont.rtb "$base/core.rtg"
"$c" imports --crate-name mont_export --output mont-imports.o "$base/core.rto" mont.rto
cc -shared -Wl,-z,nodelete mont-imports.o -pthread -o mont-image.so
"$c" link --unproved --crate-name mont_export --output libmont.so --image mont-image.so "$base/core.rto" mont.rto
