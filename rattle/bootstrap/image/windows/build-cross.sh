#!/usr/bin/env bash
# Copyright 2026 ScAGI / Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
#
# Cross-compile rattle_host.dll directly on Linux using x86_64-pc-windows-gnu
# (MinGW-w64) with static libgcc/winpthread so it depends ONLY on Windows
# system DLLs (zero non-system runtime DLLs required on Windows).
#
# Usage:
#   bash rattle/bootstrap/image/windows/build-cross.sh SHIMS_PATH [IMPORTS_PATH] [OUT_DIR]
#
# Environment:
#   CARGO_BUILD_JOBS  (default: min(6, nproc))
#   HOST_LTO          ("thin" or "fat"; default: "thin" for low RAM, "fat" for max speed)
#   HOST_CGU          (default: 8 for thin, 1 for fat)
set -euo pipefail

[ $# -ge 1 ] && [ $# -le 3 ] || {
  echo "usage: build-cross.sh SHIMS_PATH [IMPORTS_PATH] [OUT_DIR]" >&2
  exit 2
}

shims=$(realpath "$1")
imports=${2:+$(realpath "$2")}
here=$(cd "$(dirname "$0")" && pwd)
rattle=$(cd "$here/../../.." && pwd)
antt=$(cd "$rattle/../antt" && pwd)
out=${3:-"$rattle/build/windows-host"}
mkdir -p "$out"
out=$(realpath "$out")

[ -s "$shims" ] || { echo "build-cross.sh: missing or empty shims file: $shims" >&2; exit 1; }
shim_count=$(grep -c 'unsafe extern "C" fn rattle_shim_' "$shims" || true)
[ "$shim_count" -gt 0 ] || { echo "build-cross.sh: $shims defines no rattle_shim_* functions" >&2; exit 1; }
command -v x86_64-w64-mingw32-gcc >/dev/null || { echo "build-cross.sh: x86_64-w64-mingw32-gcc not found (install gcc-mingw-w64-x86-64)" >&2; exit 1; }
command -v x86_64-w64-mingw32-objdump >/dev/null || { echo "build-cross.sh: x86_64-w64-mingw32-objdump not found" >&2; exit 1; }

host="$out/host"
rm -rf "$host"
mkdir -p "$host/facade-crate" "$host/.cargo" "$host/antt/tools"
cp -rL "$antt/crates" "$host/antt/crates"
cp -rL "$antt/kernels" "$host/antt/kernels"
cp -rL "$antt/tools/agda2antt" "$host/antt/tools/agda2antt"
cp -rL "$rattle/compiler/antt-facade" "$host/facade"
for name in Cargo.toml rust-toolchain.toml rustfmt.toml; do
  [ -f "$antt/$name" ] && cp "$antt/$name" "$host/antt/$name"
done
cp "$antt/rust-toolchain.toml" "$host/rust-toolchain.toml"
cp "$here/Cargo.toml" "$here/host.rs" "$here/Cargo.lock" "$host/"
cp "$here/.cargo/config.toml" "$host/.cargo/config.toml"
cp "$here/facade/Cargo.toml" "$host/facade-crate/Cargo.toml"
cp "$rattle/bootstrap/image/allocator.rs" "$host/"
cp "$shims" "$host/antt.shims"

lto=${HOST_LTO:-thin}
cgu=${HOST_CGU:-$([ "$lto" = "fat" ] && echo 1 || echo 8)}
jobs=${CARGO_BUILD_JOBS:-6}

echo "build-cross.sh: compiling rattle_host.dll (x86_64-pc-windows-gnu, lto=$lto, cgu=$cgu, jobs=$jobs, $shim_count shims)..."
(
  cd "$host"
  CARGO_BUILD_JOBS="$jobs" cargo build --release --locked --target x86_64-pc-windows-gnu \
    --config "profile.release.lto=\"$lto\"" \
    --config "profile.release.codegen-units=$cgu"
)

dll="$host/target/x86_64-pc-windows-gnu/release/rattle_host.dll"
[ -f "$dll" ] || { echo "build-cross.sh: cargo did not write $dll" >&2; exit 1; }
cp "$dll" "$out/rattle_host.dll"

# Verify PE exports and confirm ONLY Windows system DLLs are imported.
python3 - "$out/rattle_host.dll" "$shims" "${imports:-}" <<'PY'
import re, subprocess, sys
from pathlib import Path

dll_path, shims_path, imports_path = sys.argv[1], sys.argv[2], sys.argv[3]
objdump = subprocess.run(
    ["x86_64-w64-mingw32-objdump", "-p", dll_path],
    check=True, capture_output=True, text=True,
).stdout

# 1. Check imported DLLs: allow only standard Windows OS DLLs
allowed_exact = {
    "kernel32.dll", "msvcrt.dll", "ntdll.dll", "ws2_32.dll", "bcrypt.dll",
    "bcryptprimitives.dll", "userenv.dll", "advapi32.dll", "shell32.dll",
    "ole32.dll", "secur32.dll", "crypt32.dll", "ucrtbase.dll", "psapi.dll",
}
imported = sorted({m.group(1) for m in re.finditer(r"DLL Name:\s+(\S+)", objdump)})
bad_dlls = [
    d for d in imported
    if d.lower() not in allowed_exact and not d.lower().startswith("api-ms-win-")
]
if bad_dlls:
    raise SystemExit(f"build-cross.sh: non-system DLL imports found: {bad_dlls} (all: {imported})")

# 2. Check all rattle_shim_* functions are exported
want = set(re.findall(r'unsafe extern "C" fn (rattle_shim_\w+)', Path(shims_path).read_text()))
exports = set(re.findall(r"\b(rattle_shim_\w+)\b", objdump))
missing = sorted(want - exports)
if missing:
    raise SystemExit(f"build-cross.sh: missing {len(missing)} shim exports (first 5: {missing[:5]})")

print(f"build-cross.sh: verified {dll_path} ({Path(dll_path).stat().st_size} bytes)")
print(f"  system DLL imports ({len(imported)}): {', '.join(imported)}")
print(f"  rattle_shim exports: {len(exports)}/{len(want)} present")
PY
