#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cc -O3 -march=native -ffp-contract=off -fno-math-errno -Wall -Wextra -Werror -shared -fPIC factor_pairrows.c -lm -o libc_factor_pairrows.so
cc --version > compiler_version.txt
python3 verify_control.py
