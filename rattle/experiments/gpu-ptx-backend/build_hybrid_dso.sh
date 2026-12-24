#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Build native x86_64 DSO exporting verified Rattle CPU sign4 kernel + hybrid selector.
set -euo pipefail
cd "$(dirname "$0")"
c="${RATTLE_BIN:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
base="${RATTLE_FFI_BASE:-/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out}"
mkdir -p out-hybrid-dso
# Place mod siblings in build dir
cp src/pairpolicy.rt out-hybrid-dso/pairpolicy.rt
cp src/sign4_hybrid_verify.rt out-hybrid-dso/sign4_hybrid_verify.rt
cp src/sign4_hybrid_export.rt out-hybrid-dso/sign4_hybrid_export.rt
cd out-hybrid-dso
"$c" bodies --threads 1 --crate-name sign4_hybrid_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output hybrid.rtb sign4_hybrid_export.rt
"$c" object -O3 --threads 1 --crate-name sign4_hybrid_export --library-crates core --output hybrid.rto hybrid.rtb "$base/core.rtg"
"$c" imports --crate-name sign4_hybrid_export --output imports.o "$base/core.rto" hybrid.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name sign4_hybrid_export --output librattle_sign4_hybrid.so --image image.so "$base/core.rto" hybrid.rto
nm -D librattle_sign4_hybrid.so | grep ' T rattle_'
sha256sum librattle_sign4_hybrid.so
