#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
RATTLE="${RATTLE:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
CORE="${CORE:-/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out}"
python3 - <<'PY'
from pathlib import Path
m = Path('main.rt').read_text()
p = Path('policy.rt').read_text()
assert p.strip() == m[:m.index('fn main()->u8')].strip()
PY
timeout 45 "$RATTLE" bodies --threads 1 --crate-name opt_kernels --library-crates core --interface "$CORE/core.rti" --codegen-interface "$CORE/core.rtc" --output opt_kernels.rtb opt_kernels.rt
timeout 45 "$RATTLE" object -O3 --no-fallback --threads 1 --crate-name opt_kernels --library-crates core --output opt_kernels.rto opt_kernels.rtb "$CORE/core.rtg"
timeout 45 "$RATTLE" imports --crate-name opt_kernels --output opt_imports.o "$CORE/core.rto" opt_kernels.rto
cc -shared -Wl,-z,nodelete opt_imports.o -pthread -o opt_image.so
timeout 45 "$RATTLE" link --unproved --crate-name opt_kernels --output librattle_nn_opt.so --image opt_image.so "$CORE/core.rto" opt_kernels.rto
nm -D librattle_nn_opt.so | grep -E ' T rattle_'
gcc -O3 -fno-math-errno -shared -fPIC baseline_opt.c -lm -o libbaseline_c.so
