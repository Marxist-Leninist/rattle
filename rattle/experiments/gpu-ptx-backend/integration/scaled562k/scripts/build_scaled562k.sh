#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
backend=$(cd "$root/../.." && pwd)
cd "$root"
mkdir -p build

CLANGXX=${CLANGXX:-/usr/lib/llvm-16/bin/clang++}
PTXAS=${PTXAS:-/var/tmp/rattle-dyadic-ptx.W4swlq/tool/ptxas}
CXX=${CXX:-g++}
WIN_CXX=${WIN_CXX:-x86_64-w64-mingw32-g++}

# 1. Emit & assemble Rattle sm_75 CUDA cubins
"$backend/build.sh" "$backend/out/rattle-ptx-emit"
mkdir -p "$backend/out-scaled"
"$backend/out/rattle-ptx-emit" --dyadic-scaled-sm75 > "$backend/out-scaled/dyadic_scaled_fwd_sm75.ptx"
"$backend/out/rattle-ptx-emit" --dyadic-scaled-backward-sm75 > "$backend/out-scaled/dyadic_scaled_bwd_sm75.ptx"
"$backend/out/rattle-ptx-emit" --adamw-scaled-sm75 > "$backend/out-scaled/adamw_scaled_sm75.ptx"
"$PTXAS" -v -arch=sm_75 "$backend/out-scaled/dyadic_scaled_fwd_sm75.ptx" -o build/dyadic_scaled_fwd_sm75.cubin 2>build/ptxas_rattle_fwd.log
"$PTXAS" -v -arch=sm_75 "$backend/out-scaled/dyadic_scaled_bwd_sm75.ptx" -o build/dyadic_scaled_bwd_sm75.cubin 2>build/ptxas_rattle_bwd.log
"$PTXAS" -v -arch=sm_75 "$backend/out-scaled/adamw_scaled_sm75.ptx" -o build/adamw_scaled_sm75.cubin 2>build/ptxas_rattle_adamw.log

# 2. Compile remaining CUDA C++ neural graph kernels (tiled GEMM, LN, GELU, Causal Attention)
"$CLANGXX" --cuda-device-only --cuda-gpu-arch=sm_75 -nocudainc -nocudalib -S -O3 -ffp-contract=off src/neural_scaled.cu -o build/neural_scaled.ptx
"$PTXAS" -v -arch=sm_75 build/neural_scaled.ptx -o build/neural_scaled_sm75.cubin 2>build/ptxas_neural.log

# 3. Compile standalone Linux and static Windows MSI binaries
"$CXX" -O3 -std=c++17 -ffp-contract=off src/scaled_bench.cpp -ldl -o build/scaled-bench-linux
"$WIN_CXX" -O3 -std=c++17 -ffp-contract=off -static -static-libgcc -static-libstdc++ src/scaled_bench.cpp -lpsapi -o build/scaled-bench-msi.exe

sha256sum build/*.cubin build/scaled-bench-linux build/scaled-bench-msi.exe
