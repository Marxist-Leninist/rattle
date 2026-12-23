#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
RT=${RATTLE_BIN:-/opt/sg-private/rattle-toolchain-20261219/compiler}
LIB=${RATTLE_SRC:-/opt/sg-private/rattle-process/rattle}
OUT=${1:-"$here/out/rattle-ptx-emit"}
mkdir -p "$(dirname "$OUT")"
"$RT" build --unproved --baseline --threads 2 \
  --crate-name rattle_ptx_emit \
  --output "$OUT" \
  --library-crates core,os,access,heap,global,alloc,std \
  "core=$LIB/library/core/src/lib.rt" \
  "os=$LIB/library/os/src/lib.rt,core" \
  "access=$LIB/library/access/src/lib.rt,core,os" \
  "heap=$LIB/library/heap/src/lib.rt,core,access,os" \
  "global=$LIB/library/global/src/lib.rt,core,access,os" \
  "alloc=$LIB/library/alloc/src/lib.rt,core,global" \
  "std=$LIB/library/std/src/lib.rt,core,access,alloc,global,heap,os" \
  "gpu_ptx_backend=$here/src/lib.rt,core,std" \
  "rattle_ptx_emit=$here/src/main.rt,core,std,gpu_ptx_backend"
