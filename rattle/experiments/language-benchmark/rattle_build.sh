#!/bin/bash
set -euo pipefail
r=$1;l=$2;out=/tmp/rt2/run; meas=/tmp/rattle-language-speed/bin
mkdir -p "$out" "$meas"
for name in sg_count_lines_direct sg_count_lines_lean sg_count_lines_vector; do
 output=$name
 level=(--baseline)
 if test "$name" = sg_count_lines_vector; then output=sg_count_lines_vector_o3; level=(-O3 --whole-program); fi
 s="$PWD/$name.rt"
 TIMEFORMAT='%R'
 { time "$r" build --unproved "${level[@]}" --threads 2 --crate-name "$output" --output "$out/$output" --library-crates core,os,access,heap,global,alloc,std \
  "core=$l/core/src/lib.rt" "os=$l/os/src/lib.rt,core" "access=$l/access/src/lib.rt,core,os" "heap=$l/heap/src/lib.rt,core,access,os" \
  "global=$l/global/src/lib.rt,core" "alloc=$l/alloc/src/lib.rt,core,global" "std=$l/std/src/lib.rt,core,access,alloc,global,heap,os" "$output=$s,core,std"; } 2>"$meas/$output.build"
done
