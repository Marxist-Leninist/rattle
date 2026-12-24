#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

R="${RATTLE_COMPILER:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
BASE="${RATTLE_CORE_DIR:-/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out}"

for mod in boundary_engine emit_boundary_ptx; do
    "$R" bodies --threads 1 --crate-name "$mod" --library-crates core \
        --interface "$BASE/core.rti" --codegen-interface "$BASE/core.rtc" \
        --output "${mod}.rtb" "${mod}.rt"
    "$R" object -O3 --no-fallback --threads 1 --crate-name "$mod" --library-crates core \
        --output "${mod}.rto" "${mod}.rtb" "$BASE/core.rtg"
    "$R" imports --crate-name "$mod" --output "${mod}_imp.o" "$BASE/core.rto" "${mod}.rto"
    cc -shared -Wl,-z,nodelete "${mod}_imp.o" -pthread -o "${mod}_base.so"
    "$R" link --unproved --crate-name "$mod" --output "librattle_${mod}.so" \
        --image "${mod}_base.so" "$BASE/core.rto" "${mod}.rto"
done

python3 - <<'PY'
import ctypes, pathlib
lib = ctypes.CDLL("./librattle_emit_boundary_ptx.so")
lib.rattle_emit_adamw_sm75_ptx.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
lib.rattle_emit_adamw_sm75_ptx.restype = ctypes.c_int64
buf = ctypes.create_string_buffer(16384)
n = lib.rattle_emit_adamw_sm75_ptx(buf, 16384)
assert n > 0, f"emit failed: {n}"
pathlib.Path("adamw_boundary_sm75.ptx").write_bytes(buf.raw[:n])
print("EMITTED_PTX_BYTES", n)
PY

echo "OBJDUMP_ZMM_COUNT=$(objdump -d librattle_boundary_engine.so | grep -c zmm || true)"
echo "OBJDUMP_YMM_COUNT=$(objdump -d librattle_boundary_engine.so | grep -c ymm || true)"
echo "BUILD_KERNELS_OK"
