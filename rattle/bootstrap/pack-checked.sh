#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# Checks the logic and the library with build/rattle, and packs the results as build/checked.tar.gz.
# BAZEL_TEST replaces the command "bazel test".

set -euo pipefail
shopt -s nullglob
cd "$(dirname "$0")/.."

# Every step runs again, and nothing from an earlier build gets in.
rm -f build/checked.tar.gz
bazel clean

# An unproved crate, such as one with foreign functions, has no results.
crates=()
for file in library/*/BUILD.bazel; do
  if grep -Eq '^[[:space:]]*proved[[:space:]]*=[[:space:]]*False[[:space:]]*(,|#|$)' "$file"; then
    echo "${file%/*} says that it isn't proved, so it isn't packed" >&2
  else
    crates+=("${file%/*}")
  fi
done
${BAZEL_TEST:-bazel test --//bazel:rattle=//:bootstrapped} --disk_cache= --remote_cache= --define checked=record \
  "${crates[@]/#///}" //tests/programs/cat:cat_test

# An option of the user's could have left a step out.
for crate in "${crates[@]}"; do
  for step in contracts theorem typing; do
    [ -d "bazel-bin/$crate/${crate#*/}.$step.record" ] || { echo "error: $crate had no $step step" >&2; exit 1; }
  done
done
for record in bazel-bin/{bazel,library/*}/*.record; do
  entries=("$record"/*)
  ((${#entries[@]} == 1)) || { echo "error: $record has to hold one entry" >&2; exit 1; }
done

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/checked"
cp bazel-bin/{bazel,library/*}/*.record/*.tar "$work/checked"
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --mode=u=rwX,go=rX,a-st -cf - -C "$work" checked |
  gzip -n > build/checked.tar.gz
sha256sum build/checked.tar.gz
