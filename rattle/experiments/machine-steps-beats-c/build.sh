#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE:?path to Rattle compiler}" "${CORE:?directory of prebuilt compatible core.rti/core.rtc/core.rtg/core.rto}"
bound(){ timeout 45 "$@"; }
bound "$RATTLE" bodies --threads 1 --crate-name suffix_image --library-crates core --interface "$CORE/core.rti" --codegen-interface "$CORE/core.rtc" --output suffix_image.rtb suffix_image.rt
bound "$RATTLE" object -O3 --no-fallback --threads 1 --crate-name suffix_image --library-crates core --output suffix_image.rto suffix_image.rtb "$CORE/core.rtg"
bound "$RATTLE" imports --crate-name suffix_image --output suffix-imports.o "$CORE/core.rto" suffix_image.rto
cc -shared -Wl,-z,nodelete suffix-imports.o -pthread -o suffix-base.so
bound "$RATTLE" link --unproved --crate-name suffix_image --output suffix.so --image suffix-base.so "$CORE/core.rto" suffix_image.rto
cc -O3 -fPIC -shared c_lookup.c -o c-lookup.so
cc -O2 count_steps.c -ldl -o count_steps
nm -D suffix.so | grep ' T sg_suffix$'
