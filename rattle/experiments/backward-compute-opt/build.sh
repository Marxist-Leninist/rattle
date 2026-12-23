#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
RT=${RATTLE_BIN:-/opt/sg-private/rattle-toolchain-20261219/compiler}
LIB=${RATTLE_SRC:-/opt/sg-private/rattle-process/rattle}
OUT=${1:-"$here/out/backward-compute-opt"}
mkdir -p "$(dirname "$OUT")"
"$RT" build --unproved --baseline --threads 2 \
  --crate-name backward_compute_opt_cli \
  --output "$OUT" \
  --library-crates core \
  "core=$LIB/library/core/src/lib.rt" \
  "backward_compute_opt_verify=$here/src/verify.rt,core" \
  "backward_compute_opt_cli=$here/src/main.rt,core,backward_compute_opt_verify"
