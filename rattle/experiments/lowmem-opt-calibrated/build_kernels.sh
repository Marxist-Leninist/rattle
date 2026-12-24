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
timeout 45 "$RATTLE" bodies --threads 1 --crate-name lowmem_kernels --library-crates core --interface "$CORE/core.rti" --codegen-interface "$CORE/core.rtc" --output lowmem_kernels.rtb lowmem_kernels.rt
timeout 45 "$RATTLE" object -O3 --no-fallback --threads 1 --crate-name lowmem_kernels --library-crates core --output lowmem_kernels.rto lowmem_kernels.rtb "$CORE/core.rtg"
timeout 45 "$RATTLE" imports --crate-name lowmem_kernels --output lowmem_imports.o "$CORE/core.rto" lowmem_kernels.rto
cc -shared -Wl,-z,nodelete lowmem_imports.o -pthread -o lowmem_image.so
timeout 45 "$RATTLE" link --unproved --crate-name lowmem_kernels --output librattle_lowmem_opt.so --image lowmem_image.so "$CORE/core.rto" lowmem_kernels.rto
nm -D librattle_lowmem_opt.so | grep -E ' T rattle_'
