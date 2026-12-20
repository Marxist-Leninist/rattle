#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Native FFI build for x86-64 Linux. No Rattle proof verdict is requested.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
r=${RATTLE:-"$here/../../build/rattle"}
lib=${RATTLE_LIBRARY:-"$here/.."}
test -x "$r" || { echo "Set RATTLE to an absolute compiler path" >&2; exit 1; }
build=${1:?usage: build.sh OUTPUT_DIRECTORY [MAIN.rt]}
main=${2:-"$here/tests/main.rt"}
mkdir -p "$build"
build=$(realpath "$build")
common=(--library-crates core,os,access,global,alloc,heap,std --threads 2)
objects=()
compile() {
    local name=$1 file=$2 dep
    shift 2
    local flags=("${common[@]}" --crate-name "$name")
    for dep in "$@"; do
        flags+=(--interface "$build/$dep.rti" --codegen-interface "$build/$dep.rtc")
    done
    if [[ $name != app ]]; then
        "$r" interface "${flags[@]}" --output "$build/$name.rti" --codegen-output "$build/$name.rtc" "$file"
    fi
    "$r" object "${flags[@]}" --baseline --output "$build/$name.rto" "$file"
    objects+=("$build/$name.rto")
}
compile core "$lib/core/src/lib.rt"
compile os "$lib/os/src/lib.rt" core
compile access "$lib/access/src/lib.rt" core os
compile global "$lib/global/src/lib.rt" core
compile alloc "$lib/alloc/src/lib.rt" core global
compile heap "$lib/heap/src/lib.rt" core access os
compile std "$lib/std/src/lib.rt" core access alloc global heap os
compile child_process "$here/src/lib.rt" core std
compile app "$main" core std child_process
"$r" imports "${common[@]}" --crate-name app --output "$build/imports.o" "${objects[@]}"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -pthread -include "$here/abi.h" "$build/imports.o" "$here/linux.c" -o "$build/image"
"$r" link --unproved "${common[@]}" --crate-name app --output "$build/app" --image "$build/image" "${objects[@]}"
