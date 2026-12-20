#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Exercise the compiled library and hosted C adapters with a deterministic host.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
r=${RATTLE:-"$here/../../build/rattle"}
build=${1:?usage: test_abi.sh OUTPUT_DIRECTORY}
build=$(realpath "$build")
out="$build/abi"
mkdir -p "$out"
common=(--library-crates core,os,access,global,alloc,heap,std --threads 2)
flags=("${common[@]}" --crate-name app)
objects=()
for name in core os access global alloc heap std child_process; do
    flags+=(--interface "$build/$name.rti" --codegen-interface "$build/$name.rtc")
    objects+=("$build/$name.rto")
done
"$r" object "${flags[@]}" --baseline --output "$out/app.rto" "$here/tests/abi.rt"
objects+=("$out/app.rto")
"$r" imports "${common[@]}" --crate-name app --output "$out/imports.o" "${objects[@]}"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -pthread "$out/imports.o" \
    "$here/tests/abi_host.c" -o "$out/image"
"$r" link --unproved "${common[@]}" --crate-name app --output "$out/app" \
    --image "$out/image" "${objects[@]}"
timeout 10 "$out/app" | tee "$out/result.txt"
grep -q '^PASS hosted ABI ' "$out/result.txt"
