#!/usr/bin/env bash
# Copyright 2026 ScAGI / Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
#
# Cross-compile rattle_host.dll directly on Linux with ZERO Windows host required.
#
# Supported backends (set via HOST_BACKEND):
#   gnu        x86_64-pc-windows-gnu (MinGW-w64) with static libgcc/winpthread (~81 MiB DLL; requires gcc-mingw-w64-x86-64).
#   msvc-xwin  x86_64-pc-windows-msvc via rust-lld + xwin Microsoft CRT/SDK (~55 MiB DLL; zero root, zero MinGW).
#              Note: LLVM lld-link /Brepro writes a 0-byte PE type-16 Repro debug entry (whereas Microsoft
#              link.exe /Brepro writes a 36-byte build hash needed by AnTT cross-process proof-cache sharing).
#              Windows --unproved compilation and execution are unaffected.
#   auto       Uses gnu when x86_64-w64-mingw32-gcc is on PATH and XWIN_SDK_DIR is unset; otherwise msvc-xwin.
#
# Usage:
#   bash rattle/bootstrap/image/windows/build-cross.sh SHIMS_PATH [IMPORTS_PATH] [OUT_DIR]
#
# Environment:
#   HOST_BACKEND      gnu | msvc-xwin | auto (default: gnu)
#   CARGO_BUILD_JOBS  Parallel Cargo jobs (default: 6)
#   HOST_LTO          thin | fat (default: thin for gnu, fat for msvc-xwin)
#   HOST_CGU          Codegen units (default: 8 for thin, 1 for fat)
#   XWIN_SDK_DIR      Pre-splatted xwin SDK directory (with lowercase lib symlinks) for msvc-xwin
#   XWIN_CACHE_DIR    Cache directory for xwin binary + splat (default: ${XDG_CACHE_HOME:-$HOME/.cache}/rattle-xwin)
#   XWIN_ACCEPT_LICENSE  Set to 1 to accept Microsoft CRT/SDK EULA when auto-splatting xwin (default: 0)
#   MSVC_SYSROOT      Optional rustc --sysroot overlay directory containing lib/rustlib/x86_64-pc-windows-msvc
#                     (useful when RUSTUP_HOME is read-only)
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

backend=${HOST_BACKEND:-gnu}
if [ "$backend" = "auto" ]; then
  if [ -n "${XWIN_SDK_DIR:-}" ] || ! command -v x86_64-w64-mingw32-gcc >/dev/null 2>&1; then
    backend="msvc-xwin"
  else
    backend="gnu"
  fi
fi

case "$backend" in
  gnu|msvc-xwin) ;;
  *) echo "build-cross.sh: unknown HOST_BACKEND='$backend' (expected gnu, msvc-xwin, or auto)" >&2; exit 2 ;;
esac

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

jobs=${CARGO_BUILD_JOBS:-6}

if [ "$backend" = "gnu" ]; then
  command -v x86_64-w64-mingw32-gcc >/dev/null || {
    echo "build-cross.sh: x86_64-w64-mingw32-gcc not found (install gcc-mingw-w64-x86-64 or use HOST_BACKEND=msvc-xwin)" >&2
    exit 1
  }
  lto=${HOST_LTO:-thin}
  cgu=${HOST_CGU:-$([ "$lto" = "fat" ] && echo 1 || echo 8)}
  target="x86_64-pc-windows-gnu"

  echo "build-cross.sh: compiling rattle_host.dll ($target, lto=$lto, cgu=$cgu, jobs=$jobs, $shim_count shims)..."
  (
    cd "$host"
    CARGO_BUILD_JOBS="$jobs" cargo build --release --locked --target "$target" \
      --config "profile.release.lto=\"$lto\"" \
      --config "profile.release.codegen-units=$cgu"
  )
else
  lto=${HOST_LTO:-fat}
  cgu=${HOST_CGU:-$([ "$lto" = "fat" ] && echo 1 || echo 8)}
  target="x86_64-pc-windows-msvc"

  xwin_cache=${XWIN_CACHE_DIR:-"${XDG_CACHE_HOME:-$HOME/.cache}/rattle-xwin"}
  sdk_dir=${XWIN_SDK_DIR:-"$xwin_cache/sdk"}
  if [ ! -d "$sdk_dir/crt/lib/x86_64" ] || [ ! -d "$sdk_dir/sdk/lib/um/x86_64" ]; then
    if [ "${XWIN_ACCEPT_LICENSE:-0}" != "1" ]; then
      echo "build-cross.sh: XWIN_SDK_DIR not populated at $sdk_dir." >&2
      echo "  Set XWIN_SDK_DIR to an existing xwin splat (with lowercase symlinks), or re-run with XWIN_ACCEPT_LICENSE=1" >&2
      echo "  to download xwin 0.10.0 and accept Microsoft's CRT/Windows SDK license." >&2
      exit 1
    fi
    mkdir -p "$xwin_cache"
    xwin_bin="$xwin_cache/xwin-0.10.0-x86_64-unknown-linux-musl/xwin"
    if [ ! -x "$xwin_bin" ]; then
      xwin_tgz="$xwin_cache/xwin-0.10.0-x86_64-unknown-linux-musl.tar.gz"
      xwin_url="https://github.com/Jake-Shadle/xwin/releases/download/0.10.0/xwin-0.10.0-x86_64-unknown-linux-musl.tar.gz"
      xwin_sha="d870eb4b2f390878af6da1ccd3cf321d22fcb72720984853b4be732ae597fc88"
      if [ ! -f "$xwin_tgz" ]; then
        echo "build-cross.sh: downloading xwin 0.10.0..."
        curl -fsSL "$xwin_url" -o "$xwin_tgz.part"
        mv "$xwin_tgz.part" "$xwin_tgz"
      fi
      got_sha=$(sha256sum "$xwin_tgz" | awk '{print $1}')
      [ "$got_sha" = "$xwin_sha" ] || { echo "build-cross.sh: xwin SHA-256 mismatch ($got_sha != $xwin_sha)" >&2; exit 1; }
      tar -C "$xwin_cache" -xzf "$xwin_tgz"
    fi
    echo "build-cross.sh: splatting Microsoft CRT/Windows SDK into $sdk_dir (with lowercase lib symlinks)..."
    "$xwin_bin" --accept-license --cache-dir "$xwin_cache/dl" splat --output "$sdk_dir" --arch x86_64
  fi
  sdk_dir=$(realpath "$sdk_dir")

  # Resolve rust-lld and optional --sysroot wrapper (for read-only RUSTUP_HOME)
  sysroot=$(cd "$host" && rustc --print sysroot)
  rustc_env=()
  if [ -n "${MSVC_SYSROOT:-}" ]; then
    msvc_sysroot=$(realpath "$MSVC_SYSROOT")
    [ -d "$msvc_sysroot/lib/rustlib/$target" ] || {
      echo "build-cross.sh: MSVC_SYSROOT missing lib/rustlib/$target: $msvc_sysroot" >&2
      exit 1
    }
    real_rustc=$(cd "$host" && rustup which rustc 2>/dev/null || command -v rustc)
    cat > "$host/rustc-msvc-wrapper.sh" <<EOF
#!/usr/bin/env bash
exec "$real_rustc" --sysroot "$msvc_sysroot" "\$@"
EOF
    chmod +x "$host/rustc-msvc-wrapper.sh"
    rustc_env=(RUSTC="$host/rustc-msvc-wrapper.sh")
    sysroot="$msvc_sysroot"
  elif [ ! -d "$sysroot/lib/rustlib/$target" ]; then
    echo "build-cross.sh: installing rust-std target $target via rustup..."
    (cd "$host" && rustup target add "$target")
  fi

  rust_lld=$(find "$sysroot/lib/rustlib" -maxdepth 4 -name rust-lld -type f 2>/dev/null | head -n 1 || true)
  [ -n "$rust_lld" ] || rust_lld=$(command -v rust-lld || true)
  [ -n "$rust_lld" ] || { echo "build-cross.sh: rust-lld not found in $sysroot or PATH" >&2; exit 1; }

  # Write self-contained .cargo/config.toml for Linux -> x86_64-pc-windows-msvc via rust-lld
  cat > "$host/.cargo/config.toml" <<EOF
[target.x86_64-pc-windows-msvc]
linker = "$rust_lld"
rustflags = [
  "-C", "linker-flavor=lld-link",
  "-C", "target-feature=+crt-static",
  "-C", "link-arg=/Brepro",
  "-L", "native=$sdk_dir/crt/lib/x86_64",
  "-L", "native=$sdk_dir/sdk/lib/ucrt/x86_64",
  "-L", "native=$sdk_dir/sdk/lib/um/x86_64",
]
EOF

  echo "build-cross.sh: compiling rattle_host.dll ($target via rust-lld + xwin, lto=$lto, cgu=$cgu, jobs=$jobs, $shim_count shims)..."
  (
    cd "$host"
    env "${rustc_env[@]}" CARGO_BUILD_JOBS="$jobs" cargo build --release --locked --target "$target" \
      --config "profile.release.lto=\"$lto\"" \
      --config "profile.release.codegen-units=$cgu"
  )
fi

dll="$host/target/$target/release/rattle_host.dll"
[ -f "$dll" ] || { echo "build-cross.sh: cargo did not write $dll" >&2; exit 1; }
cp "$dll" "$out/rattle_host.dll"

# Pure-Python PE32+ verification (no external objdump required):
# confirms x86-64 PE, Windows-system-DLL-only imports, 100% rattle_shim_* exports,
# optional rattle.imports coverage, and reports PE Debug Directory type-16 Repro status.
python3 - "$out/rattle_host.dll" "$shims" "${imports:-}" <<'PY'
import re, struct, sys
from pathlib import Path

dll_path, shims_path, imports_path = sys.argv[1], sys.argv[2], sys.argv[3]
data = Path(dll_path).read_bytes()

if data[:2] != b"MZ":
    raise SystemExit(f"build-cross.sh: {dll_path} is missing MZ header")
pe = struct.unpack_from("<I", data, 0x3C)[0]
if data[pe:pe + 4] != b"PE\0\0":
    raise SystemExit(f"build-cross.sh: {dll_path} is not a PE image")
machine = struct.unpack_from("<H", data, pe + 4)[0]
if machine != 0x8664:
    raise SystemExit(f"build-cross.sh: unexpected PE machine 0x{machine:04x} (want 0x8664)")

count = struct.unpack_from("<H", data, pe + 6)[0]
opt_size = struct.unpack_from("<H", data, pe + 20)[0]
optional = pe + 24
magic = struct.unpack_from("<H", data, optional)[0]
if magic != 0x20B:
    raise SystemExit(f"build-cross.sh: expected PE32+ (0x20B), got 0x{magic:04x}")
directories = optional + 112
sections = optional + opt_size

sec_table = []
for k in range(count):
    base = sections + 40 * k
    virtual, rva, raw_size, raw = struct.unpack_from("<IIII", data, base + 8)
    sec_table.append((rva, max(virtual, raw_size), raw))

def rva_to_off(rva):
    for start, size, raw in sec_table:
        if start <= rva < start + size:
            return raw + (rva - start)
    raise SystemExit(f"build-cross.sh: RVA 0x{rva:x} outside PE sections")

def cstr(rva):
    off = rva_to_off(rva)
    end = data.index(b"\0", off)
    return data[off:end].decode("ascii", "replace")

# 1. Exports
exports = set()
exp_rva, exp_size = struct.unpack_from("<II", data, directories)
if exp_size:
    at = rva_to_off(exp_rva)
    n_names = struct.unpack_from("<I", data, at + 24)[0]
    names_rva = struct.unpack_from("<I", data, at + 32)[0]
    names_off = rva_to_off(names_rva)
    for k in range(n_names):
        exports.add(cstr(struct.unpack_from("<I", data, names_off + 4 * k)[0]))

# 2. Imported DLLs
imported = []
imp_rva, imp_size = struct.unpack_from("<II", data, directories + 8)
if imp_size:
    at = rva_to_off(imp_rva)
    while True:
        lookup, _, _, name_rva, address = struct.unpack_from("<IIIII", data, at)
        if name_rva == 0:
            break
        imported.append(cstr(name_rva))
        at += 20
imported = sorted(set(imported))

allowed_exact = {
    "kernel32.dll", "msvcrt.dll", "ntdll.dll", "ws2_32.dll", "bcrypt.dll",
    "bcryptprimitives.dll", "userenv.dll", "advapi32.dll", "shell32.dll",
    "ole32.dll", "secur32.dll", "crypt32.dll", "ucrtbase.dll", "psapi.dll",
}
bad_dlls = [
    d for d in imported
    if d.lower() not in allowed_exact and not d.lower().startswith("api-ms-win-")
]
if bad_dlls:
    raise SystemExit(f"build-cross.sh: non-system DLL imports found: {bad_dlls} (all: {imported})")

want_shims = set(re.findall(r'unsafe extern "C" fn (rattle_shim_\w+)', Path(shims_path).read_text()))
missing_shims = sorted(want_shims - exports)
if missing_shims:
    raise SystemExit(f"build-cross.sh: missing {len(missing_shims)} shim exports (first 5: {missing_shims[:5]})")

if imports_path:
    want_imports = {
        m.decode("ascii")
        for m in re.findall(rb"rattle_shim_[0-9A-Za-z_]+", Path(imports_path).read_bytes())
    }
    if not want_imports:
        raise SystemExit(f"build-cross.sh: {imports_path} names no rattle_shim_* symbols")
    missing_imp = sorted(want_imports - exports)
    if missing_imp:
        raise SystemExit(f"build-cross.sh: missing {len(missing_imp)} compiler imports (first 5: {missing_imp[:5]})")

# 3. Inspect PE Debug Directory type-16 (IMAGE_DEBUG_TYPE_REPRO)
repro_note = "no type-16 Repro debug entry"
dbg_rva, dbg_size = struct.unpack_from("<II", data, directories + 6 * 8)
if dbg_size:
    dbg_off = rva_to_off(dbg_rva)
    for off in range(dbg_off, dbg_off + dbg_size, 28):
        _, _, _, _, dtype, dsize, _, _ = struct.unpack_from("<IIHHIIII", data, off)
        if dtype == 16:
            if dsize >= 36:
                repro_note = f"Repro debug entry present ({dsize} B, full AnTT build-id hash)"
            else:
                repro_note = (
                    f"Repro debug entry present ({dsize} B — lld-link /Brepro; "
                    f"Windows --unproved works, AnTT cross-process build-id cache needs Microsoft link.exe)"
                )
            break

print(f"build-cross.sh: verified {dll_path} ({len(data)} bytes)")
print(f"  system DLL imports ({len(imported)}): {', '.join(imported)}")
print(f"  rattle_shim exports: {len(want_shims & exports)}/{len(want_shims)} present (total exports: {len(exports)})")
print(f"  debug directory: {repro_note}")
PY
