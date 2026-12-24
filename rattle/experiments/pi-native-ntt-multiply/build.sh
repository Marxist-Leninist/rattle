#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_COMPILER:?}";: "${RATTLE_CODEGEN_CORE:?}"
c="$RATTLE_COMPILER";base="$RATTLE_CODEGEN_CORE"
"$c" bodies --threads 1 --crate-name ntt_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output ntt.rtb ntt_export.rt
"$c" object -O3 --threads 1 --crate-name ntt_export --library-crates core --output ntt.rto ntt.rtb "$base/core.rtg"
"$c" imports --crate-name ntt_export --output imports.o "$base/core.rto" ntt.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name ntt_export --output libntt.so --image image.so "$base/core.rto" ntt.rto
