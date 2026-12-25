#!/bin/bash
set -eu
D="$(cd "$(dirname "$0")" && pwd)"
R="${RATTLE:?set RATTLE to pinned compiler}"
L="${RATTLE_LIBRARY:?set RATTLE_LIBRARY to pinned library root}"
[ "$(sha256sum "$R" | cut -d' ' -f1)" = f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0 ]
exec "$R" build --unproved --threads 1 --table-space 4194304 --max-type-depth 16 --crate-name app --output "$D/rational-simplex-revised-refactor" --library-crates core,os,access,heap,global,alloc,std \
 "core=$L/core/src/lib.rt" "os=$L/os/src/lib.rt,core" "access=$L/access/src/lib.rt,core,os" "heap=$L/heap/src/lib.rt,core,access,os" "global=$L/global/src/lib.rt,core" "alloc=$L/alloc/src/lib.rt,core,global" "std=$L/std/src/lib.rt,core,os,access,heap,global,alloc" "app=$D/main.rt,core,std"
