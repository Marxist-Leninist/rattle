#!/usr/bin/env bash
set -euo pipefail

RATTLE_BIN="${1:?Usage: verify_linux.sh /path/to/rattle [lib_dir] [out_dir]}"
LIB_DIR="${2:-}"
OUT_DIR="${3:-/tmp/rattle-linux-verify}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT_DIR"

echo "[1/3] Checking Windows path safety across repo..."
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
if [ -f "$REPO_ROOT/.github/scripts/windows_paths.py" ]; then
    python3 "$REPO_ROOT/.github/scripts/windows_paths.py"
fi

echo "[2/3] Checking compiler CLI help..."
"$RATTLE_BIN" --help >/dev/null

if [ -n "$LIB_DIR" ] && [ -f "$LIB_DIR/std.rti" ]; then
    echo "[3/3] Checking x86_64-windows refusal without --unproved..."
    rm -f "$OUT_DIR/refused.exe"
    libs="core,os,access,heap,global,alloc,std"
    set +e
    out="$("$RATTLE_BIN" build --baseline --target x86_64-windows         --library-crates "$libs" --crate-name app --output "$OUT_DIR/refused.exe"         "core=$LIB_DIR/core.rti" "os=$LIB_DIR/os.rti" "access=$LIB_DIR/access.rti"         "heap=$LIB_DIR/heap.rti" "global=$LIB_DIR/global.rti" "alloc=$LIB_DIR/alloc.rti"         "std=$LIB_DIR/std.rti" "app=$HERE/hello_win.rt,$libs" 2>&1)"
    rc=$?
    set -e
    if [ "$rc" -eq 0 ] || [ -f "$OUT_DIR/refused.exe" ] || ! grep -q "needs --unproved" <<<"$out"; then
        echo "ERROR: expected 'needs --unproved' refusal, got rc=$rc out=$out" >&2
        exit 1
    fi
    echo "  OK: refused cleanly (rc=$rc): $out"
else
    echo "[3/3] Pass optional [lib_dir] containing std.rti to also check x86_64-windows --unproved refusal."
fi
echo "ALL LINUX CHECKS PASSED."
