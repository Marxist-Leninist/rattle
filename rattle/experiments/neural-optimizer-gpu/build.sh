#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_BIN:?Rattle compiler}"
: "${RATTLE_PREBUILT_LIBS:?matching .rti/.rto standard-library directory}"
mkdir -p out
deps=()
for spec in core= os=core access=core,os global=core alloc=core,global heap=core,access,os std=core,access,alloc,global,heap,os;do
name=${spec%%=*};dep=${spec#*=};deps+=("$name=$RATTLE_PREBUILT_LIBS/$name.rti${dep:+,$dep}");done
"$RATTLE_BIN" build --unproved --baseline --threads 1 --crate-name rattle_gpu_opt --library-crates core,os,access,heap,global,alloc,std --output out/rattle-gpu-opt "${deps[@]}" "gpu_policy=src/policy.rt,core" "rattle_gpu_opt=src/main.rt,core,std,gpu_policy"
