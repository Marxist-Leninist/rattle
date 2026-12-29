#!/usr/bin/env bash
# Copyright 2026 ScAGI / Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
#
# Headless Linux-side runtime verification for Windows x86-64 Rattle bundles
# (rattle.exe + rattle_host.dll + std/ + lib/) using pure-64-bit portable Wine
# (amd64-wow64, zero 32-bit i386 dependencies, zero root privileges required).
#
# Why portable Wine 11.23 (amd64-wow64) instead of distro wine64 6.x:
#   rattle.exe and rattle_host.dll import bcryptprimitives.dll, which older
#   distro Wine 6.x builds omit (exiting with status 53 / ERROR_MOD_NOT_FOUND).
#   The amd64-wow64 build runs purely on 64-bit Linux libc without i386 multiarch.
#
# Usage:
#   bash rattle/bootstrap/image/windows/test-wine.sh WINDOWS_BUNDLE_DIR [REPO_ROOT]
#
# Environment:
#   WINE_BIN         Path to an existing Wine 9+/11+ binary (skips download)
#   WINE_CACHE_DIR   Cache directory for portable Wine (default: ${XDG_CACHE_HOME:-$HOME/.cache}/rattle-wine)
#   WINE_URL         Tarball URL (default: Kron4ek Wine-Builds 11.23 amd64-wow64)
#   WINE_SHA256      Expected SHA-256 of the Wine tarball (verified before extraction)
#   WINE_TIMEOUT     Per-invocation timeout in seconds (default: 180)
set -euo pipefail

[ $# -ge 1 ] && [ $# -le 2 ] || {
  echo "usage: test-wine.sh WINDOWS_BUNDLE_DIR [REPO_ROOT]" >&2
  exit 2
}

bundle=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
repo_root=${2:+$(realpath "$2")}
if [ -z "${repo_root:-}" ]; then
  if [ -d "$here/../../../.." ]; then
    repo_root=$(cd "$here/../../../.." && pwd)
  else
    repo_root=""
  fi
fi

[ -f "$bundle/rattle.exe" ] || { echo "test-wine.sh: missing $bundle/rattle.exe" >&2; exit 1; }
[ -f "$bundle/rattle_host.dll" ] || { echo "test-wine.sh: missing $bundle/rattle_host.dll" >&2; exit 1; }
[ -d "$bundle/std" ] || { echo "test-wine.sh: missing $bundle/std" >&2; exit 1; }

if [ -f "$bundle/SHA256SUMS" ]; then
  echo "test-wine.sh: verifying $bundle/SHA256SUMS..."
  (cd "$bundle" && sha256sum -c SHA256SUMS >/dev/null)
  echo "test-wine.sh: SHA256SUMS OK"
fi

wine_url=${WINE_URL:-"https://github.com/Kron4ek/Wine-Builds/releases/download/11.23/wine-11.23-amd64-wow64.tar.xz"}
wine_sha256=${WINE_SHA256:-"9f5cda8a0f5f8ca0e08337fd133952ae49f0eddf9f63a6879ccec47cdfcc294d"}
wine_cache=${WINE_CACHE_DIR:-"${XDG_CACHE_HOME:-$HOME/.cache}/rattle-wine"}
wine_timeout=${WINE_TIMEOUT:-180}

if [ -n "${WINE_BIN:-}" ]; then
  wine_bin=$(realpath "$WINE_BIN")
  [ -x "$wine_bin" ] || { echo "test-wine.sh: WINE_BIN is not executable: $wine_bin" >&2; exit 1; }
else
  wine_bin="$wine_cache/wine-11.23-amd64-wow64/bin/wine"
  if [ ! -x "$wine_bin" ]; then
    mkdir -p "$wine_cache"
    tarball="$wine_cache/wine-11.23-amd64-wow64.tar.xz"
    if [ ! -f "$tarball" ]; then
      echo "test-wine.sh: downloading portable Wine 11.23 (amd64-wow64)..."
      curl -fsSL "$wine_url" -o "$tarball.part"
      mv "$tarball.part" "$tarball"
    fi
    got_sha=$(sha256sum "$tarball" | awk '{print $1}')
    if [ "$got_sha" != "$wine_sha256" ]; then
      echo "test-wine.sh: SHA-256 mismatch for $tarball (want $wine_sha256, got $got_sha)" >&2
      exit 1
    fi
    echo "test-wine.sh: SHA-256 verified ($got_sha); extracting..."
    tar -C "$wine_cache" -xJf "$tarball"
  fi
fi

wineserver_bin="$(dirname "$wine_bin")/wineserver"
prefix_dir=${WINE_PREFIX_DIR:-"/tmp/rattle-wine-prefix"}
work=${WINE_WORK_DIR:-$(mktemp -d /tmp/rattle-wine-run.XXXXXX)}
mkdir -p "$prefix_dir" "$work/xdg" "$work/out" "$work/lib"
chmod 700 "$work/xdg"

cleanup() {
  if [ -x "$wineserver_bin" ]; then
    WINEPREFIX="$prefix_dir" WINEDEBUG=-all "$wineserver_bin" -k >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

export WINEPREFIX="$prefix_dir"
export WINEDEBUG=-all
export DISPLAY=
export XDG_RUNTIME_DIR="$work/xdg"

run_wine() {
  timeout "$wine_timeout" "$wine_bin" "$@"
}

# Prepare a self-contained lib/ directory mapping std/*.{interface,codegen-interface,object,bodies,optimized}
lib_dir="$work/lib"
has_bodies=1
has_opt=1
for c in core os access heap global alloc std; do
  ln -sf "$bundle/std/$c.interface"         "$lib_dir/$c.rti"
  ln -sf "$bundle/std/$c.codegen-interface" "$lib_dir/$c.rtc"
  ln -sf "$bundle/std/$c.object"            "$lib_dir/$c.rto"
  if [ -f "$bundle/std/$c.bodies" ]; then
    ln -sf "$bundle/std/$c.bodies" "$lib_dir/$c.rtb"
  else
    has_bodies=0
  fi
  if [ -f "$bundle/std/$c.optimized" ]; then
    ln -sf "$bundle/std/$c.optimized" "$lib_dir/$c.rts"
  else
    has_opt=0
  fi
done

win_path() {
  # Convert Linux absolute path to Wine Z: path
  printf 'Z:%s' "${1//\//\\}"
}

libs_csv="core,os,access,heap,global,alloc,std"
built_args=()
for c in core os access heap global alloc std; do
  built_args+=("$c=$(win_path "$lib_dir/$c.rti")")
done

echo "test-wine.sh: using $("$wine_bin" --version)"

# 1. Compiler CLI smoke (--help and optional --version)
run_wine "$bundle/rattle.exe" --help >"$work/help.txt"
grep -q "usage: rattle" "$work/help.txt"
if ver=$(run_wine "$bundle/rattle.exe" --version 2>/dev/null | tr -d '\r'); then
  echo "test-wine.sh: rattle.exe --version => $ver"
fi

# 2. Compile & execute standalone Fibonacci test (--baseline)
cat > "$work/fib.rt" <<'EOF'
fn fib(n: u64) -> u64 {
    if n <= 1 {
        return n;
    }
    fib(n - 1) + fib(n - 2)
}

fn main() -> u8 {
    println!("rattle windows wine ok: fib(20) = {}", fib(20));
    0
}
EOF

echo "test-wine.sh: compiling fib.rt (--baseline)..."
run_wine "$bundle/rattle.exe" build --unproved --baseline --target x86_64-windows \
  --library-crates "$libs_csv" --crate-name fib \
  --output "$(win_path "$work/out/fib-baseline.exe")" \
  "${built_args[@]}" \
  "fib=$(win_path "$work/fib.rt"),$libs_csv"

got_base=$(run_wine "$work/out/fib-baseline.exe" | tr -d '\r')
[ "$got_base" = "rattle windows wine ok: fib(20) = 6765" ] || {
  echo "test-wine.sh: unexpected --baseline output: '$got_base'" >&2
  exit 1
}
echo "test-wine.sh: PASS --baseline ($(stat -c%s "$work/out/fib-baseline.exe") B, sha256=$(sha256sum "$work/out/fib-baseline.exe" | awk '{print $1}')): $got_base"

# 3. Compile & execute -O3 --whole-program tests when .bodies/.rtb are bundled
if [ "$has_bodies" = "1" ]; then
  echo "test-wine.sh: compiling fib.rt (-O3 --whole-program, pre-optimized .rts=$has_opt)..."
  run_wine "$bundle/rattle.exe" build --unproved -O3 --whole-program --target x86_64-windows \
    --library-crates "$libs_csv" --crate-name fib \
    --output "$(win_path "$work/out/fib-o3.exe")" \
    "${built_args[@]}" \
    "fib=$(win_path "$work/fib.rt"),$libs_csv"

  got_o3=$(run_wine "$work/out/fib-o3.exe" | tr -d '\r')
  [ "$got_o3" = "rattle windows wine ok: fib(20) = 6765" ] || {
    echo "test-wine.sh: unexpected -O3 output: '$got_o3'" >&2
    exit 1
  }
  echo "test-wine.sh: PASS -O3 --whole-program ($(stat -c%s "$work/out/fib-o3.exe") B, sha256=$(sha256sum "$work/out/fib-o3.exe" | awk '{print $1}')): $got_o3"

  bank_src="$repo_root/rattle/tests/first_programs/bank/src/main.rt"
  bank_exp="$repo_root/rattle/tests/first_programs/bank/expected.txt"
  if [ -n "$repo_root" ] && [ -f "$bank_src" ] && [ -f "$bank_exp" ]; then
    echo "test-wine.sh: compiling bank (-O3 --whole-program)..."
    run_wine "$bundle/rattle.exe" build --unproved -O3 --whole-program --target x86_64-windows \
      --library-crates "$libs_csv" --crate-name bank \
      --output "$(win_path "$work/out/bank-o3.exe")" \
      "${built_args[@]}" \
      "bank=$(win_path "$bank_src"),$libs_csv"
    run_wine "$work/out/bank-o3.exe" | tr -d '\r' > "$work/out/bank.stdout"
    diff -u "$bank_exp" "$work/out/bank.stdout"
    echo "test-wine.sh: PASS bank -O3 matched expected.txt byte-for-byte ($(stat -c%s "$work/out/bank-o3.exe") B, sha256=$(sha256sum "$work/out/bank-o3.exe" | awk '{print $1}'))"
  fi
else
  echo "test-wine.sh: skipping -O3 --whole-program tests (bundle does not include std/*.bodies)"
fi

# 4. Optional repo Windows hello.rt smoke check
win_hello="$repo_root/rattle/tests/windows/src/hello.rt"
if [ -n "$repo_root" ] && [ -f "$win_hello" ]; then
  mode_flags=(--baseline)
  [ "$has_bodies" = "1" ] && mode_flags=(-O3 --whole-program)
  run_wine "$bundle/rattle.exe" build --unproved "${mode_flags[@]}" --target x86_64-windows \
    --library-crates "$libs_csv" --crate-name hello \
    --output "$(win_path "$work/out/win-hello.exe")" \
    "${built_args[@]}" \
    "hello=$(win_path "$win_hello"),$libs_csv"
  got_hello=$(run_wine "$work/out/win-hello.exe" | tr -d '\r')
  echo "test-wine.sh: PASS rattle/tests/windows/src/hello.rt => $got_hello"
fi

echo "test-wine.sh: ALL CHECKS PASSED for $bundle"
