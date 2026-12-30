#!/usr/bin/env bash
# Copyright 2026 ScAGI / Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
#
# Unified one-command Linux + Windows x86-64 release builder for ScAGI / Rattle.
#
# Builds BOTH:
#   build/dist/rattle-linux-x86_64/    (rattle, VERSION.txt, SHA256SUMS) + .tar.gz
#   build/dist/rattle-windows-x86_64/  (rattle.exe, rattle_host.dll, std/, lib/, rattle-win.ps1, install.ps1, VERSION.txt, SHA256SUMS) + .zip
#
# Usage:
#   bash rattle/bootstrap/build-windows-linux.sh [SEED_LINUX_RATTLE] [PREBUILT_HOST_DLL]
#
# Environment:
#   SKIP_LINUX_BOOTSTRAP=1   Reuse existing rattle/build/rattle (or SEED_LINUX_RATTLE) without running bootstrap.sh
#   BOOTSTRAP_JOBS           Parallelism cap for -O3 stages (default: nproc)
#   HOST_BACKEND             gnu | msvc-xwin | auto for rattle_host.dll cross-build (default: gnu)
#   HOST_LTO                 thin | fat for rattle_host.dll cross-build (default: thin for gnu, fat for msvc-xwin)
#   VERIFY_WINE=1            Run headless portable Wine 11.23 verification on the packaged Windows bundle
#   OUT_DIST                 Output directory (default: rattle/build/dist)
set -euo pipefail

seed=${1:+$(realpath "$1")}
prebuilt_dll=${2:+$(realpath "$2")}

cd "$(dirname "$0")/.."
repo_root=$(cd .. && pwd)
out_dist=${OUT_DIST:-"$PWD/build/dist"}
mkdir -p "$out_dist"
out_dist=$(realpath "$out_dist")

commit=$(git -C "$repo_root" rev-parse HEAD 2>/dev/null || echo "unknown")
branch=$(git -C "$repo_root" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "unknown")
built_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
product_label=${PRODUCT_LABEL:-"ScAGI/Rattle"}

echo "=== [1/5] Linux compiler (rattle) ==="
if [ "${SKIP_LINUX_BOOTSTRAP:-0}" = "1" ]; then
  linux_compiler=${seed:-"$PWD/build/rattle"}
  [ -x "$linux_compiler" ] || { echo "SKIP_LINUX_BOOTSTRAP=1 but no executable at $linux_compiler" >&2; exit 1; }
  source bootstrap/steps.sh
  if [ ! -f build/compiler/cli/source-hash/src/lib.rt ] || [ ! -f build/cargo/release/antt ]; then
    build_antt antt --config profile.release.lto=false --config profile.release.codegen-units=16
    generate_sources
  fi
else
  if [ -n "${seed:-}" ]; then
    bash bootstrap.sh "$seed"
  else
    bash bootstrap.sh
  fi
  linux_compiler="$PWD/build/rattle"
fi
[ -x "$linux_compiler" ] || { echo "Linux compiler missing: $linux_compiler" >&2; exit 1; }

# Save verified listings_lib.rt cache for zero-WSL native Windows self-builds
mkdir -p bootstrap/windows-generated
if [ -f build/compiler/backend/abi/tables/listings/src/lib.rt ]; then
  cp build/compiler/backend/abi/tables/listings/src/lib.rt bootstrap/windows-generated/listings_lib.rt
  {
    printf '%s  Print.antt\n' "$(sha256sum compiler/backend/abi/tables/assembly/src/Print.antt | awk '{print $1}')"
    printf '%s  line.rt\n' "$(sha256sum compiler/backend/abi/tables/listings/line.rt | awk '{print $1}')"
  } > bootstrap/windows-generated/listings.sha256
fi

echo "=== [2/5] Windows shims (antt.shims) ==="
shims_dir="$PWD/build/windows-shims"
rm -rf "$shims_dir"
bash bootstrap/image/windows/write-shims.sh "$linux_compiler" "$shims_dir"

echo "=== [3/5] Windows Rust host DLL (rattle_host.dll) ==="
if [ -n "${prebuilt_dll:-}" ]; then
  dll="$prebuilt_dll"
  host_backend="prebuilt-msvc-or-external"
else
  req_backend=${HOST_BACKEND:-gnu}
  if [ "$req_backend" = "auto" ]; then
    if [ -n "${XWIN_SDK_DIR:-}" ] || ! command -v x86_64-w64-mingw32-gcc >/dev/null 2>&1; then
      eff_backend="msvc-xwin"
    else
      eff_backend="gnu"
    fi
  else
    eff_backend="$req_backend"
  fi
  HOST_BACKEND="$eff_backend" bash bootstrap/image/windows/build-cross.sh "$shims_dir/antt.shims" "" "$PWD/build/windows-host"
  dll="$PWD/build/windows-host/rattle_host.dll"
  if [ "$eff_backend" = "msvc-xwin" ]; then
    host_backend="linux-cross-x86_64-pc-windows-msvc-xwin-lld-link"
  else
    host_backend="linux-cross-x86_64-pc-windows-gnu-static"
  fi
fi

echo "=== [4/5] Cross-compile Windows compiler (rattle.exe + std) ==="
RATTLE="$linux_compiler" OUT="$PWD/build/windows" bash bootstrap/windows.sh "$dll"

echo "=== [5/5] Package versioned Linux & Windows release bundles ==="
# --- Linux bundle ---
lin_dir="$out_dist/rattle-linux-x86_64"
rm -rf "$lin_dir"
mkdir -p "$lin_dir/std"
cp "$linux_compiler" "$lin_dir/rattle"
chmod 755 "$lin_dir/rattle"
if [ -x "$PWD/build/emit_ptx" ]; then
  cp "$PWD/build/emit_ptx" "$lin_dir/emit_ptx"
  chmod 755 "$lin_dir/emit_ptx"
fi
if [ -x "$PWD/build/gpu" ]; then
  cp "$PWD/build/gpu" "$lin_dir/gpu"
  chmod 755 "$lin_dir/gpu"
fi
if [ -f "$repo_root/stack/cargo-rattle/cargo-rattle" ]; then
  cp "$repo_root/stack/cargo-rattle/starter.py" "$lin_dir/cargo-rattle"
  cp "$repo_root/stack/cargo-rattle/cargo-rattle" "$lin_dir/cargo_rattle.py"
  chmod 755 "$lin_dir/cargo-rattle"
fi
if [ -d "$PWD/build/linux-std" ]; then
  cp -R "$PWD/build/linux-std/." "$lin_dir/std/"
fi
cat > "$lin_dir/VERSION.txt" <<EOF
product=$product_label
platform=linux-x86_64
commit=$commit
branch=$branch
gpu_tools=emit_ptx(sm_70,sm_75,sm_80,sm_87,sm_90),gpu(CUDA-driver+CUDA-graphs),cargo-rattle(--image+ptx+prove)
built_utc=$built_utc
proof_status=linux-x86_64-supported (theorem -> typing -> verdict supported for x86_64-linux; compiler binary itself built with --unproved self-host stages 4==5)
EOF
chmod 644 "$lin_dir/VERSION.txt"
(cd "$lin_dir" && find . -maxdepth 2 -type f ! -name SHA256SUMS | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS)
chmod 644 "$lin_dir/SHA256SUMS"
tar -C "$out_dist" -czf "$out_dist/rattle-linux-x86_64.tar.gz" rattle-linux-x86_64

# --- Windows bundle (keeps .exe, rattle_host.dll, std/, lib/, helpers, VERSION.txt, SHA256SUMS together) ---
win_dir="$out_dist/rattle-windows-x86_64"
rm -rf "$win_dir"
mkdir -p "$win_dir/std" "$win_dir/lib"
cp "$PWD/build/windows/rattle.exe" "$win_dir/rattle.exe"
cp "$PWD/build/windows/rattle_host.dll" "$win_dir/rattle_host.dll"
cp -R "$PWD/build/windows/std/." "$win_dir/std/"
for c in core os access heap global alloc std; do
  cp "$win_dir/std/$c.interface"         "$win_dir/lib/$c.rti"
  cp "$win_dir/std/$c.codegen-interface" "$win_dir/lib/$c.rtc"
  cp "$win_dir/std/$c.object"            "$win_dir/lib/$c.rto"
  [ -f "$win_dir/std/$c.bodies" ]    && cp "$win_dir/std/$c.bodies"    "$win_dir/lib/$c.rtb"
  [ -f "$win_dir/std/$c.optimized" ] && cp "$win_dir/std/$c.optimized" "$win_dir/lib/$c.rts"
done
cp bootstrap/image/windows/rattle-win.ps1 "$win_dir/rattle-win.ps1"
cp bootstrap/image/windows/install.ps1 "$win_dir/install.ps1"
cat > "$win_dir/VERSION.txt" <<EOF
product=$product_label
platform=windows-x86_64
commit=$commit
branch=$branch
host_dll_backend=$host_backend
built_utc=$built_utc
proof_status=unproved-preview (x86_64-windows ABI/syscalls not yet formally modeled; use --unproved for Windows targets)
EOF
chmod 755 "$win_dir/rattle.exe"
chmod 644 "$win_dir/rattle_host.dll" "$win_dir/VERSION.txt" "$win_dir/rattle-win.ps1" "$win_dir/install.ps1" "$win_dir"/std/* "$win_dir"/lib/*
(
  cd "$win_dir"
  {
    sha256sum rattle.exe rattle_host.dll VERSION.txt rattle-win.ps1 install.ps1
    sha256sum std/* lib/*
  } > SHA256SUMS
)
chmod 644 "$win_dir/SHA256SUMS"

if [ "${VERIFY_WINE:-0}" = "1" ]; then
  echo "=== [Optional] Headless Wine 11.23 verification ==="
  bash bootstrap/image/windows/test-wine.sh "$win_dir" "$repo_root"
fi

python3 - "$out_dist" <<'PY'
import sys, zipfile
from pathlib import Path
out = Path(sys.argv[1])
src = out / "rattle-windows-x86_64"
zpath = out / "rattle-windows-x86_64.zip"
with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for p in sorted(src.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(out).as_posix())
print(f"Wrote {zpath} ({zpath.stat().st_size} bytes)")
PY

(
  cd "$out_dist"
  sha256sum rattle-linux-x86_64.tar.gz rattle-windows-x86_64.zip > SHA256SUMS
  cat SHA256SUMS
)
echo "=== DONE: Linux + Windows bundles ready in $out_dist ==="
