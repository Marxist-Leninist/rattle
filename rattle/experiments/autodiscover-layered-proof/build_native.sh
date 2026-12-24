#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
c=/opt/sg-private/rattle-toolchain-20261219/compiler
base=/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out
test "$(sha256sum "$c" | cut -d' ' -f1)" = 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a

nice -n 10 timeout 60 "$c" bodies --threads 1 --crate-name native_bridge --library-crates core \
  --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output native_bridge.rtb native_bridge.rt
nice -n 10 timeout 60 "$c" object -O3 --no-fallback --threads 1 --crate-name native_bridge --library-crates core \
  --output native_bridge.rto native_bridge.rtb "$base/core.rtg"
nice -n 10 timeout 60 "$c" imports --crate-name native_bridge --output bridge_imports.o "$base/core.rto" native_bridge.rto
cc -shared -Wl,-z,nodelete bridge_imports.o -pthread -o bridge_image.so
nice -n 10 timeout 60 "$c" link --unproved --crate-name native_bridge --output librattle_autodiscover_layered.so --image bridge_image.so "$base/core.rto" native_bridge.rto
nm -D librattle_autodiscover_layered.so | grep ' T rt_'
sha256sum librattle_autodiscover_layered.so
