#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE:?compiler}" "${CORE:?prebuilt compatible core artifacts}"
timeout 45 "$RATTLE" bodies --threads 1 --crate-name mul_image --library-crates core --interface "$CORE/core.rti" --codegen-interface "$CORE/core.rtc" --output mul_image.rtb mul_image.rt
timeout 45 "$RATTLE" object -O3 --no-fallback --threads 1 --crate-name mul_image --library-crates core --output mul_image.rto mul_image.rtb "$CORE/core.rtg"
timeout 45 "$RATTLE" imports --crate-name mul_image --output mul-imports.o "$CORE/core.rto" mul_image.rto
cc -shared -Wl,-z,nodelete mul-imports.o -pthread -o mul-base.so
timeout 45 "$RATTLE" link --unproved --crate-name mul_image --output mul.so --image mul-base.so "$CORE/core.rto" mul_image.rto
nm -D mul.so | grep ' T sg_mul3$'
cc -O3 -Wall -Wextra -Werror -shared -fPIC baseline.c -o c.so
