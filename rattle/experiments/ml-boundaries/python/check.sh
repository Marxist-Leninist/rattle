#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
torch=()
proof=0
for arg in "$@"; do
    case "$arg" in
        --torch) torch=(--torch);;
        --proof) proof=1;;
        *) printf 'unknown option: %s\n' "$arg" >&2; exit 2;;
    esac
done
bash build.sh
python3 test_extension.py "${torch[@]}"
if (( proof )); then
    bash prove.sh
fi
