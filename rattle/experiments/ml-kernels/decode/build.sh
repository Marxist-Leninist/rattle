#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source env.sh
c="$RATTLE_COMPILER"
base="$RATTLE_CODEGEN_BASE"
test -f "$base/core.rto"
"$c" bodies --threads 1 --crate-name decode_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output decode.rtb decode_export.rt
"$c" object -O3 --threads 1 --crate-name decode_export --library-crates core --output decode.rto decode.rtb "$base/core.rtg"
"$c" imports --crate-name decode_export --output imports.o "$base/core.rto" decode.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name decode_export --output librattle_decode.so --image image.so "$base/core.rto" decode.rto
