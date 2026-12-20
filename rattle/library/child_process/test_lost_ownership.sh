#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run after build.sh/test.sh populated OUTPUT_DIRECTORY with this crate's objects.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
r=${RATTLE:-"$here/../../build/rattle"}
build=${1:?usage: test_lost_ownership.sh OUTPUT_DIRECTORY}
build=$(realpath "$build")
out="$build/lost-ownership"
mkdir -p "$out"
common=(--library-crates core,os,access,global,alloc,heap,std --threads 2)
flags=("${common[@]}" --crate-name app)
objects=()
for name in core os access global alloc heap std child_process; do
    flags+=(--interface "$build/$name.rti" --codegen-interface "$build/$name.rtc")
    objects+=("$build/$name.rto")
done
"$r" object "${flags[@]}" --baseline --output "$out/app.rto" "$here/tests/lost_ownership.rt"
objects+=("$out/app.rto")
"$r" imports "${common[@]}" --crate-name app --output "$out/imports.o" "${objects[@]}"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -pthread -include "$here/abi.h" "$out/imports.o" \
    "$here/tests/lost_ownership_host.c" -o "$out/image"
"$r" link --unproved "${common[@]}" --crate-name app --output "$out/app" \
    --image "$out/image" "${objects[@]}"
timeout 10 "$out/app" | tee "$out/result.txt"
