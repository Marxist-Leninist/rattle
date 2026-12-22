#!/usr/bin/env bash
# Build native Rattle RCMP v1 binary (`rattle-rcmp`) using the Rattle compiler.
#
# Usage:
#   ./build.sh [--output PATH]
#
# Environment variables:
#   RATTLE_COMPILER  Path to `rattle` compiler binary
#                    (default: /opt/sg-private/rattle-toolchain-20261219/compiler)
#   RATTLE_STD_DIR   Path to prebuilt stdlib `.rti` directory
#                    (default: /var/tmp/claude-sg-science-compress-1222/std)
#
# Note: The Rattle -O3 --whole-program backend emits AVX2 instructions in stdlib
# memory helpers. For non-AVX2 x86-64 hosts (e.g., Intel Core i5-3330), use the
# wire-identical pure-Rust `rcmp` build (`cargo build --release`, 0 AVX2 insns).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RATTLE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
COMPILER="${RATTLE_COMPILER:-/opt/sg-private/rattle-toolchain-20261219/compiler}"
STD="${RATTLE_STD_DIR:-/var/tmp/claude-sg-science-compress-1222/std}"
OUT="$RATTLE_DIR/build/rattle-rcmp"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --output|-o)
            OUT="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

mkdir -p "$(dirname "$OUT")"

"$COMPILER" build --unproved -O3 --whole-program \
    --crate-name rcmp \
    --library-crates core,os,access,heap,global,alloc,std \
    --output "$OUT" \
    "core=$STD/core.rti" \
    "os=$STD/os.rti,core" \
    "access=$STD/access.rti,core,os" \
    "global=$STD/global.rti,core" \
    "alloc=$STD/alloc.rti,core,global" \
    "heap=$STD/heap.rti,core,access,os" \
    "std=$STD/std.rti,core,access,alloc,global,heap,os" \
    "rcmp=$RATTLE_DIR/src/main.rt,core,std"

echo "Built $OUT ($(wc -c < "$OUT") bytes)"
