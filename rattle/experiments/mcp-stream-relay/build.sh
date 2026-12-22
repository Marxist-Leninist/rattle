#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${RATTLE_COMPILER:?Path to the Rattle compiler}"
: "${RATTLE_ROOT:?Path to a compatible Rattle source tree}"
: "${RATTLE_STDLIB_DIR:?Path to matching built Rattle interfaces}"
src=$(realpath "$(dirname "$0")/relay.rt")
out=$(realpath -m "${1:-./rattle-mcp-relay}")
compiler=$(realpath "$RATTLE_COMPILER")
std=$(realpath "$RATTLE_STDLIB_DIR")
test ! -f "$std/key" || test "$(cat "$std/key")" = "$(sha256sum "$compiler" | cut -c1-16)"
deps=()
for spec in core= os=core access=core,os global=core alloc=core,global heap=core,access,os std=core,access,alloc,global,heap,os; do
  n=${spec%%=*}; d=${spec#*=}
  test -f "$std/$n.rti"
  deps+=("$n=$std/$n.rti${d:+,$d}")
done
cd "$RATTLE_ROOT"
"$compiler" build --unproved -O3 --whole-program --crate-name relay \
  --library-crates core,os,access,heap,global,alloc,std --output "$out" \
  "${deps[@]}" "relay=$src,core,std"
