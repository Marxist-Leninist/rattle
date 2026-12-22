#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# caches.sh FOLDER: lists, in order, the caches that `bazel build //FOLDER` left as it proved that program.
# After a change here, run caches_test.sh, which needs no build.

set -euo pipefail
cd "$(dirname "$0")/../.."
source bootstrap/steps.sh
bin=$(realpath "${BIN:-bazel-bin}")

# The compiler's logic may not have been built. An unmatched glob stays as it is, and -e skips it.
for logic in "$bin"/bazel/checked_linux_logic "$bin"/compiler/*logic; do
  [ ! -e "$logic" ] || printf '%s\n' "$logic"
done
for crate in $(crates "$1"); do
  own=$bin/${crate%:*}/$(name "$crate")
  # A verdict type checks its own part of each sliced crate, and takes the typing step of the others.
  steps=(contracts theorem)
  if ! grep -Eq '^[[:space:]]*sliced[[:space:]]*=[[:space:]]*True[[:space:]]*(,|#|$)' "${crate%:*}/BUILD.bazel" 2> /dev/null; then
    steps+=(typing)
  fi
  steps+=(verdict)
  for step in "${steps[@]}"; do
    [ ! -d "$own.$step.cache" ] || printf '%s\n' "$own.$step.cache"
  done
done
