#!/bin/bash
set -euo pipefail
b=/tmp/rattle-language-speed/bin
mkdir -p "$b"
comp(){
 name=$1;shift
 SECONDS=0
 TIMEFORMAT='%R'
 { time "$@"; } 2>"$b/$name.build"
}
comp c gcc -O3 -march=native nl.c -o "$b/c"
comp c_scalar gcc -O3 -fno-tree-vectorize -march=native nl.c -o "$b/c_scalar"
comp cpp g++ -O3 -march=native -x c++ nl.c -o "$b/cpp"
comp cpp_std g++ -O3 -march=native -DCPPSTD -x c++ nl.c -o "$b/cpp_std"
comp asm gcc -O3 -DASM nl.c nl_asm.S -o "$b/asm"
if command -v rustc >/dev/null;then comp rust rustc -C opt-level=3 -C target-cpu=native nl.rs -o "$b/rust";fi
