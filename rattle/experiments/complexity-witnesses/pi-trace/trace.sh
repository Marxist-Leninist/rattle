#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Caller supplies only trusted, locally built shared objects. This profiler
# single-steps its own forked child; never attaches to an unrelated process.
test "$#" -eq 2
test -f "$1" && test -f "$2"
R="$(realpath "$1")"; C="$(realpath "$2")"
cc -O2 -Wall trace.c -ldl -o trace
timeout 90 ./trace "$R" "$C"
