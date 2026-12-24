#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd);cd "$root"
out="$root/build";mkdir -p "$out"
CXX=${CXX:-g++};CLANGXX=${CLANGXX:-clang++};PTXAS=${PTXAS:-ptxas};WIN_CXX=${WIN_CXX:-x86_64-w64-mingw32-g++}
"$CXX" -O3 -std=c++17 -ffp-contract=off src/cpu_hybrid_main.cpp -ldl -o "$out/cpu-hybrid-linux"
"$CXX" -O3 -std=c++17 -ffp-contract=off src/gpu_only_main.cpp -ldl -o "$out/gpu-only-linux"
"$CLANGXX" --cuda-device-only --cuda-gpu-arch=sm_75 -nocudainc -nocudalib -S -O3 -ffp-contract=off src/neural.cu -o "$out/neural.ptx"
"$PTXAS" -v -arch=sm_75 "$out/neural.ptx" -o "$out/neural_sm75.cubin" 2>"$out/ptxas.log"
"$WIN_CXX" -O3 -std=c++17 -ffp-contract=off -static -static-libgcc -static-libstdc++ src/cpu_hybrid_main.cpp -lpsapi -lshell32 -o "$out/cpu-hybrid-msi.exe"
"$WIN_CXX" -O3 -std=c++17 -ffp-contract=off -static -static-libgcc -static-libstdc++ src/gpu_only_main.cpp -lpsapi -lshell32 -o "$out/gpu-only-msi.exe"
"$out/cpu-hybrid-linux" --guard-self-test
"$out/gpu-only-linux" --guard-self-test
sha256sum "$out/neural_sm75.cubin" "$out/"*.exe "$out/"*-linux
