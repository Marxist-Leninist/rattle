#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${RATTLE_COMPILER:?Set to the Rattle compiler}"
: "${RATTLE_ROOT:?Set to the directory containing the Rattle library}"
: "${RATTLE_STDLIB_DIR:?Set to the matching built Rattle interfaces}"
src=$(realpath "$(dirname "$0")/probe.rt")
out=$(realpath -m "${1:-./probe}")
std=$(realpath "$RATTLE_STDLIB_DIR")
compiler=$(realpath "$RATTLE_COMPILER")
if [ -f "$std/key" ]; then
  test "$(cat "$std/key")" = "$(sha256sum "$compiler" | cut -c1-16)"
fi
args=()
for spec in core= os=core access=core,os global=core alloc=core,global heap=core,access,os std=core,access,alloc,global,heap,os; do
  n=${spec%%=*}; d=${spec#*=}
  test -f "$std/$n.rti"
  args+=("$n=$std/$n.rti${d:+,$d}")
done
cd "$RATTLE_ROOT"
exec "$compiler" build --unproved -O3 --whole-program --crate-name probe \
  --library-crates core,os,access,heap,global,alloc,std \
  --output "$out" "${args[@]}" "probe=$src,core,std"
