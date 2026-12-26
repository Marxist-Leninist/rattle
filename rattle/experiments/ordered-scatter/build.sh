#!/usr/bin/env bash
# Run from this directory. Require the full x86-64 Linux core from this compiler.
set -euo pipefail
: "${RATTLE:?set absolute path to Rattle compiler}"
: "${RATTLE_CORE:?set absolute path to matching full core directory}"
c="$(realpath "$RATTLE")"
core="$(realpath "$RATTLE_CORE")"
src="$(cd -- "$(dirname -- "$0")" && pwd)"
out="${1:-build}"
mkdir -- "$out"  # refuse to mix stale and new objects
cd -- "$out"
cp -- "$src"/{scatter.rt,reference.c} .
args=(--threads 1 --crate-name scatter --library-crates core)
"$c" bodies "${args[@]}" --interface "$core/core.rti" --codegen-interface "$core/core.rtc" --output scatter.rtb scatter.rt
"$c" object -O3 --no-fallback "${args[@]}" --output scatter.rto scatter.rtb "$core/core.rtg"
"$c" imports --crate-name scatter --output imports.o "$core/core.rto" scatter.rto
"${CC:-cc}" -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name scatter --output librattle_scatter.so --image image.so "$core/core.rto" scatter.rto
nm -D librattle_scatter.so | grep -E ' T scatter_add_rows$'
"${CC:-cc}" -O3 -march=native -ffp-contract=off -fno-math-errno -shared -fPIC reference.c -o libc_scatter.so
sha256sum scatter.rt reference.c librattle_scatter.so libc_scatter.so
