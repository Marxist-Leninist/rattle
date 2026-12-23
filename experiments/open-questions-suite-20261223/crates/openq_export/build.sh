#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
c=${RATTLE_COMPILER:-/opt/sg-private/rattle-toolchain-20261219/compiler}
base=${RATTLE_CODEGEN_BASE:-/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out}
test -f "$base/core.rto"
nice -n 10 "$c" bodies --threads 1 --crate-name openq_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output openq_export.rtb openq_export.rt
nice -n 10 "$c" object -O3 --threads 1 --crate-name openq_export --library-crates core --output openq_export.rto openq_export.rtb "$base/core.rtg"
nice -n 10 "$c" imports --crate-name openq_export --output imports.o "$base/core.rto" openq_export.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
nice -n 10 "$c" link --unproved --crate-name openq_export --output librattle_openq_core.so --image image.so "$base/core.rto" openq_export.rto
sha256sum librattle_openq_core.so
