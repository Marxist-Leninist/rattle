#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${DB_RATTLE_ROOT:?exact transferred toolchain directory}"
R="$DB_RATTLE_ROOT/compiler"; N="$DB_RATTLE_ROOT/native"
(cd "$DB_RATTLE_ROOT" && sha256sum -c TOOLCHAIN.sha256)
sha256sum -c EMITTER_SOURCE.sha256
ulimit -v 4194304
run(){ timeout 90 nice -n15 "$@"; }
run "$R" bodies --threads 1 --crate-name db_ptx --library-crates core --interface "$N/core.rti" --codegen-interface "$N/core.rtc" --output emit.rtb emit.rt
run "$R" object -O3 --no-fallback --threads 1 --crate-name db_ptx --library-crates core --output emit.rto emit.rtb "$N/core.rtg"
run "$R" imports --crate-name db_ptx --output imports.o "$N/core.rto" emit.rto
cc -shared -Wl,-z,nodelete imports.o -pthread -o image.so
run "$R" link --unproved --crate-name db_ptx --output libemit.so --image image.so "$N/core.rto" emit.rto
python3 -B - <<'PY'
import ctypes as C,pathlib,hashlib
p=pathlib.Path.cwd();lib=C.CDLL(str(p/'libemit.so'));f=lib.db_emit_ptx;f.argtypes=[C.c_void_p,C.c_size_t];f.restype=C.c_int64
b=C.create_string_buffer(65536);n=f(b,65536)
if not 0<n<65536:raise SystemExit(2)
expected=(p/'expected.ptx').read_bytes();actual=b.raw[:n]
if actual!=expected:raise SystemExit('Rattle emitted bytes mismatch')
with (p/'db_kernels.ptx').open('xb') as o:o.write(actual)
print('Rattle native emitted',n,'bytes',hashlib.sha256(actual).hexdigest())
short=C.create_string_buffer(8);short.raw=b'Z'*8
if f(short,8)!=-1 or short.raw!=b'Z'*8:raise SystemExit('capacity control')
PY
