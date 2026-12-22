#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
rt=${RATTLE_COMPILER:?}
std=${RATTLE_BUILT_STD:?}
deps=()
for spec in core= os=core access=core,os global=core alloc=core,global heap=core,access,os std=core,access,alloc,global,heap,os; do
 name=${spec%%=*}; deps0=${spec#*=}
 deps+=("$name=$std/$name.rti${deps0:+,$deps0}")
done
"$rt" build --unproved --threads 1 --crate-name worker --library-crates core,os,access,heap,global,alloc,std --output "$here/worker" "${deps[@]}" "q8=$here/q8.rt,core" "worker=$here/main.rt,core,std,q8"
