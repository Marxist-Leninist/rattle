#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_COMPILER:?Set RATTLE_COMPILER to path of rattle compiler binary}"
: "${RATTLE_NATIVE_CORE:?Set RATTLE_NATIVE_CORE to directory containing core.rti, core.rtc, core.rtg, core.rto}"

ulimit -v 12582912
"$RATTLE_COMPILER" bodies --threads 1 --crate-name db_ptx_v2 --library-crates core     --interface "$RATTLE_NATIVE_CORE/core.rti" --codegen-interface "$RATTLE_NATIVE_CORE/core.rtc"     --output emit_v2.rtb emit_v2.rt
"$RATTLE_COMPILER" object -O3 --no-fallback --threads 1 --crate-name db_ptx_v2 --library-crates core     --output emit_v2.rto emit_v2.rtb "$RATTLE_NATIVE_CORE/core.rtg"
"$RATTLE_COMPILER" imports --crate-name db_ptx_v2 --output imports.o "$RATTLE_NATIVE_CORE/core.rto" emit_v2.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
"$RATTLE_COMPILER" link --unproved --crate-name db_ptx_v2 --output libemit_v2.so --image image.so     "$RATTLE_NATIVE_CORE/core.rto" emit_v2.rto

python3 -B - <<'PY'
import ctypes as C, hashlib, pathlib
p = pathlib.Path.cwd()
lib = C.CDLL(str(p / "libemit_v2.so"))
f = lib.db_emit_ptx_v2
f.argtypes = [C.c_void_p, C.c_size_t]
f.restype = C.c_int64
buf = C.create_string_buffer(65536)
n = f(buf, 65536)
assert 0 < n < 65536
actual = buf.raw[:n]
expected = (p / "db_kernels_v2.ptx").read_bytes()
assert actual == expected, "Rattle emitted PTX v2 bytes mismatch!"
print("EMIT_V2_VERIFIED", n, hashlib.sha256(actual).hexdigest())
PY
