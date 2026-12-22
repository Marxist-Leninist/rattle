#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
r=${RATTLE:?set RATTLE to a compatible compiler}
lib=${RATTLE_LIBRARY:?set RATTLE_LIBRARY to matching rattle/library}
build=${1:?usage: build.sh NEW_OUTPUT_DIRECTORY}
mkdir -- "$build"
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
compile global "$lib/global/src/lib.rt" core access os
compile alloc "$lib/alloc/src/lib.rt" core global
compile heap "$lib/heap/src/lib.rt" core access os
compile std "$lib/std/src/lib.rt" core access alloc global heap os
compile sealed_snapshot "$here/src/lib.rt" core std
compile app "$here/test.rt" core std sealed_snapshot
"$r" imports "${common[@]}" --crate-name app --output "$build/imports.o" "${objects[@]}"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror "$build/imports.o" "$here/linux.c" -o "$build/image"
"$r" link --unproved "${common[@]}" --crate-name app --output "$build/app" --image "$build/image" "${objects[@]}"
