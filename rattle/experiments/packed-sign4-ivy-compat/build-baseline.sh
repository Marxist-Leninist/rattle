#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_COMPILER:?}";: "${RATTLE_CODEGEN_CORE:?}"
c="$RATTLE_COMPILER";base="$RATTLE_CODEGEN_CORE"
# Baseline generator consumes source ROOT instead of optimized bodies.
"$c" object --baseline --threads 1 --crate-name pair_export --library-crates core --interface "$base/core.rti" --codegen-interface "$base/core.rtc" --output pair.rto pair_export.rt
"$c" imports --crate-name pair_export --output imports.o "$base/core.rto" pair.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$c" link --unproved --crate-name pair_export --output librattle_pair.so --image image.so "$base/core.rto" pair.rto
cc -O2 -march=x86-64 -fPIE -pie smoke.c -ldl -o smoke
objdump -d --no-show-raw-insn librattle_pair.so > baseline-disasm.txt
