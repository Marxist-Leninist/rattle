#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
r="${RATTLE_BIN:?set RATTLE_BIN to the bootstrapped compiler}"
core="${RATTLE_ROOT:?set RATTLE_ROOT to the checkout rattle directory}/library/core/src/lib.rt"
out="${1:?usage: bash build.sh NEW_DIRECTORY}"
mkdir -- "$out"
out=$(cd "$out" && pwd)
cp "$here/exports.rt" "$here/../bf16/bf16_bridge.rt" "$here/../sealed-snapshot/model/snapshot_range.rt" "$out/"
args=(--library-crates core --threads 1)
"$r" interface --crate-name core "${args[@]}" --output "$out/core.rti" --codegen-output "$out/core.rtc" "$core"
"$r" bodies --crate-name core "${args[@]}" --output "$out/core.rtb" --export-output "$out/core.rtg" "$core"
"$r" object -O3 --crate-name core "${args[@]}" --output "$out/core.rto" "$out/core.rtb"
args+=(--crate-name exports)
"$r" bodies "${args[@]}" --interface "$out/core.rti" --codegen-interface "$out/core.rtc" --output "$out/exports.rtb" "$out/exports.rt"
"$r" object -O3 "${args[@]}" --output "$out/exports.rto" "$out/exports.rtb" "$out/core.rtg"
objects=("$out/core.rto" "$out/exports.rto")
"$r" imports --crate-name exports --output "$out/imports.o" "${objects[@]}"
cc="${CC:-cc}"
"$cc" -shared -Wl,-z,nodelete -Wl,-soname,librattle_pair.so "$out/imports.o" -pthread -o "$out/image.so"
"$r" link --unproved --crate-name exports --output "$out/librattle_pair.so" --image "$out/image.so" "${objects[@]}"
flags=(-std=c11 -O3 -Wall -Wextra -Werror)
libs=(-L"$out" -lrattle_pair '-Wl,-rpath,$ORIGIN')
"$cc" "${flags[@]}" "$here/exhaustive.c" "${libs[@]}" -o "$out/exhaustive"
"$cc" "${flags[@]}" -fPIC -shared -Wl,-z,defs "$here/bridge.c" "$here/../sealed-snapshot/linux.c" "${libs[@]}" -o "$out/libbf16_snapshot.so"
"$cc" "${flags[@]}" "$here/../sealed-snapshot/test_seals.c" -o "$out/test_seals"
