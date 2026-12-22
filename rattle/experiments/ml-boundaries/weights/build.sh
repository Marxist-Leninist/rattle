#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_COMPILER:?set to the matching Rattle compiler}"
: "${RATTLE_OBJECTS:?set to directory of matching core/os/access/global/alloc/heap/std .rti/.rtc/.rto}"
mkdir -p build
c=(--library-crates core,os,access,global,alloc,heap,std --threads 1)
o=()
deps=()
for n in core os access global alloc heap std; do
  o+=("$RATTLE_OBJECTS/$n.rto")
done
for n in core std; do
  deps+=(--interface "$RATTLE_OBJECTS/$n.rti" --codegen-interface "$RATTLE_OBJECTS/$n.rtc")
done
"$RATTLE_COMPILER" interface "${c[@]}" --crate-name sealed_weights "${deps[@]}" --output build/sealed_weights.rti --codegen-output build/sealed_weights.rtc src/lib.rt
"$RATTLE_COMPILER" object "${c[@]}" --crate-name sealed_weights "${deps[@]}" --baseline --output build/sealed_weights.rto src/lib.rt
"$RATTLE_COMPILER" object "${c[@]}" --crate-name app "${deps[@]}" --interface build/sealed_weights.rti --codegen-interface build/sealed_weights.rtc --baseline --output build/app.rto fixture.rt
o+=(build/sealed_weights.rto build/app.rto)
"$RATTLE_COMPILER" imports "${c[@]}" --crate-name app --output build/imports.o "${o[@]}"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -pthread build/imports.o linux.c -o build/image
"$RATTLE_COMPILER" link --unproved "${c[@]}" --crate-name app --output build/app --image build/image "${o[@]}"
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -fPIC -shared linux.c -o bridge.so
