#!/usr/bin/env bash
set -euo pipefail

RATTLE_BIN="${1:?Usage: verify_linux.sh /path/to/rattle [out_dir]}"
OUT_DIR="${2:-/tmp/rattle-linux-verify}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT_DIR"

echo "[1/3] Checking Windows path safety across repo..."
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
if [ -f "$REPO_ROOT/.github/scripts/windows_paths.py" ]; then
    python3 "$REPO_ROOT/.github/scripts/windows_paths.py"
fi

echo "[2/3] Checking x86_64-windows refusal without --unproved..."
rm -f "$OUT_DIR/refused.exe"
if "$RATTLE_BIN" executable --target x86_64-windows --baseline "$HERE/hello_win.rt" -o "$OUT_DIR/refused.exe" >/dev/null 2>&1; then
    echo "ERROR: x86_64-windows build unexpectedly succeeded without --unproved" >&2
    exit 1
fi
test ! -f "$OUT_DIR/refused.exe"
echo "  OK: refused cleanly without --unproved."

echo "[3/3] Checking compiler version/help..."
"$RATTLE_BIN" --help >/dev/null
echo "ALL LINUX SMOKE CHECKS PASSED."
