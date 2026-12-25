#!/bin/bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
R="${RATTLE:?set RATTLE to pinned compiler}"
L="${RATTLE_LIBRARY:?set RATTLE_LIBRARY to pinned library root}"
exec "$R" build --unproved -O3 --no-fallback --threads 4 --table-space 4194304 --max-type-depth 16  --crate-name cert_verify --output "$D/rattle-cert-verify"  --library-crates core,os,access,heap,global,alloc,std  "core=$L/core/src/lib.rt" "os=$L/os/src/lib.rt,core" "access=$L/access/src/lib.rt,core,os"  "heap=$L/heap/src/lib.rt,core,access,os" "global=$L/global/src/lib.rt,core"  "alloc=$L/alloc/src/lib.rt,core,global" "std=$L/std/src/lib.rt,core,os,access,heap,global,alloc"  "cert_verify=$D/main.rt,core,std"
