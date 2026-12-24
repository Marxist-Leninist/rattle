#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
cc -O3 -march=native -fPIC -shared opt.c -o libopt_native.so
cc -O3 -march=ivybridge -fPIC -shared opt.c -o libopt_ivy.so
cc -O3 -fno-tree-vectorize -march=x86-64 instruction_count.c -ldl -o instruction_count
