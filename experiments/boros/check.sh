#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Explicit opt-in compatibility checks, not a proof or deployment.
set -euo pipefail
[ "$#" -eq 1 ] || { echo "Usage: RATTLE_COMPILER=/path/to/rattle bash check.sh /path/to/boros-git" >&2; exit 2; }
[[ "$(uname -s):$(uname -m)" == Linux:x86_64 ]] && grep -qw avx2 /proc/cpuinfo || {
  echo "Boros requires x86-64 Linux with AVX2." >&2; exit 2;
}
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "${RATTLE_ROOT:-$here/../..}" && pwd)"
compiler="$(realpath "${RATTLE_COMPILER:-$root/rattle/build/rattle}")"
[[ -x "$compiler" ]] || { echo "A bootstrapped Rattle compiler is required." >&2; exit 2; }
boros="$(cd "$1" && pwd)"
pin=09a130a8bb7bd44781cc690d7bc270a6489f7969
git -C "$boros" cat-file -e "$pin^{commit}"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/home" "$tmp/src" "$tmp/build"
git -C "$boros" archive "$pin" | tar -xf - -C "$tmp/src"
cp "$here/compat.rt" "$tmp/src/fork_compat.rt"
lib="$root/rattle/library"
cd "$tmp/src"
export PYTHONDONTWRITEBYTECODE=1
python3 -B check/reference.py
printf 'Compiler SHA-256: '
sha256sum "$compiler" | cut -d ' ' -f1
build_run() {
  local name="$1" source="$2"
  env -i PATH=/usr/bin:/bin HOME="$tmp/home" TMPDIR="$tmp/build" LANG=C "$compiler" build \
    --unproved --baseline --threads 1 --crate-name "$name" --output "$tmp/$name" \
    --library-crates core,os,access,heap,global,alloc,std \
    "core=$lib/core/src/lib.rt" "os=$lib/os/src/lib.rt,core" \
    "access=$lib/access/src/lib.rt,core,os" "heap=$lib/heap/src/lib.rt,core,access,os" \
    "global=$lib/global/src/lib.rt,core" "alloc=$lib/alloc/src/lib.rt,core,global" \
    "std=$lib/std/src/lib.rt,core,access,alloc,global,heap,os" \
    linalg=rattle/linalg/src/lib.rt,core,std \
    checkpoint=rattle/checkpoint/src/lib.rt,linalg,core,std \
    boros=rattle/boros/src/lib.rt,linalg,checkpoint,core,std \
    "$name=$source,boros,linalg,core,std"
  env -i PATH=/usr/bin:/bin HOME="$tmp/home" "$tmp/$name"
  printf '%s passed (unproved compatibility build)\n' "$name"
}
build_run workflow examples/workflow/src/main.rt
build_run products examples/products/src/main.rt
build_run compat fork_compat.rt
