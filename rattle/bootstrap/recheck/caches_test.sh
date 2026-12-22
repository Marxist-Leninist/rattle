#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# Runs caches.sh on a made-up set of crates and a made-up Bazel output tree.
set -euo pipefail

here=$(dirname "$(realpath "$0")")
root=$(realpath "$here/../..")
# caches.sh prints resolved paths, so this one has no symbolic link in it either.
work=$(realpath "$(mktemp -d)")
trap 'rm -rf "$work"' EXIT
repo="$work/repo with space"
bin=$repo/bazel-bin
mkdir -p "$repo/bootstrap/recheck" "$repo/bazel"
cp "$here/caches.sh" "$repo/bootstrap/recheck/caches.sh"
cp "$root/bootstrap/steps.sh" "$repo/bootstrap/steps.sh"
cp "$root/bazel/rust.bzl" "$repo/bazel/rust.bzl"

# crate FOLDER: writes that crate's BUILD.bazel from standard input.
crate() {
  mkdir -p "$repo/$1"
  cat > "$repo/$1/BUILD.bazel"
}

crate library/core <<'EOF'
rattle_library(
    name = "core",
    sliced = True,
)
EOF

crate library/std <<'EOF'
rattle_library(
    name = "std",
    sliced = True,
    deps = ["//library/core"],
)
EOF

crate library/arena <<'EOF'
rattle_library(
    name = "arena",
    needs_type_depth = 1,
    # sliced = True is not set for this crate.
    sliced = False,
)
EOF

crate compiler/sliced_helper <<'EOF'
rattle_library(
    name = "sliced_helper",
    sliced=True,
)
EOF

crate tests/programs/cat <<'EOF'
program_test(
    name = "cat",
    deps = ["//library/std"],
)
EOF

crate tests/programs/boxes <<'EOF'
program_test(
    name = "boxes",
    deps = [
        "//library/arena",
        "//library/std",
    ],
)
EOF

# This one is the real file. The crate has foreign functions, so it is unproved, and a build leaves no cache of it.
crate library/child_process < "$root/library/child_process/BUILD.bazel"

# reset_bin: starts a Bazel output tree with the crates' caches, but no logic cache.
reset_bin() {
  rm -rf "$bin"
  mkdir -p "$bin"
  for step in contracts theorem typing; do
    mkdir -p "$bin/library/core/core.$step.cache"
    mkdir -p "$bin/library/std/std.$step.cache"
    mkdir -p "$bin/library/arena/arena.$step.cache"
    mkdir -p "$bin/compiler/sliced_helper/sliced_helper.$step.cache"
  done
  for step in contracts theorem verdict; do
    mkdir -p "$bin/tests/programs/cat/cat.$step.cache"
    mkdir -p "$bin/tests/programs/boxes/boxes.$step.cache"
  done
}

# check FOLDER CACHE...: runs caches.sh and compares its exact output, status and stderr.
check() {
  local folder=$1 status=0
  shift
  : > "$work/want"
  [ $# = 0 ] || printf '%s\n' "$@" > "$work/want"
  BIN="$bin" bash "$repo/bootstrap/recheck/caches.sh" "$folder" > "$work/out" 2> "$work/err" || status=$?
  if [ "$status" != 0 ]; then
    echo "caches.sh $folder exited with $status" >&2
    cat "$work/err" >&2
    exit 1
  fi
  if [ -s "$work/err" ]; then
    echo "caches.sh $folder wrote to stderr" >&2
    cat "$work/err" >&2
    exit 1
  fi
  if ! cmp -s "$work/want" "$work/out"; then
    echo "caches.sh $folder listed the wrong caches" >&2
    diff -u "$work/want" "$work/out" >&2 || :
    exit 1
  fi
}

# A program build leaves only checked_linux_logic, and skips typing for sliced library crates.
reset_bin
mkdir -p "$bin/bazel/checked_linux_logic"
check tests/programs/cat \
  "$bin/bazel/checked_linux_logic" \
  "$bin/library/core/core.contracts.cache" \
  "$bin/library/core/core.theorem.cache" \
  "$bin/library/std/std.contracts.cache" \
  "$bin/library/std/std.theorem.cache" \
  "$bin/tests/programs/cat/cat.contracts.cache" \
  "$bin/tests/programs/cat/cat.theorem.cache" \
  "$bin/tests/programs/cat/cat.verdict.cache"

# A program that uses a non-sliced library crate needs that crate's typing cache.
# The compiler's extra logic cache is listed too, and a comment is not an attribute.
reset_bin
mkdir -p "$bin/bazel/checked_linux_logic" "$bin/compiler/extra_logic"
check tests/programs/boxes \
  "$bin/bazel/checked_linux_logic" \
  "$bin/compiler/extra_logic" \
  "$bin/library/core/core.contracts.cache" \
  "$bin/library/core/core.theorem.cache" \
  "$bin/library/arena/arena.contracts.cache" \
  "$bin/library/arena/arena.theorem.cache" \
  "$bin/library/arena/arena.typing.cache" \
  "$bin/library/std/std.contracts.cache" \
  "$bin/library/std/std.theorem.cache" \
  "$bin/tests/programs/boxes/boxes.contracts.cache" \
  "$bin/tests/programs/boxes/boxes.theorem.cache" \
  "$bin/tests/programs/boxes/boxes.verdict.cache"

# A sliced crate outside library/ skips its typing cache, even with no space around `=`.
reset_bin
mkdir -p "$bin/bazel/checked_linux_logic"
check compiler/sliced_helper \
  "$bin/bazel/checked_linux_logic" \
  "$bin/library/core/core.contracts.cache" \
  "$bin/library/core/core.theorem.cache" \
  "$bin/compiler/sliced_helper/sliced_helper.contracts.cache" \
  "$bin/compiler/sliced_helper/sliced_helper.theorem.cache"

# An unproved crate has nothing to list, which is no error, but the crates below it do.
reset_bin
mkdir -p "$bin/bazel/checked_linux_logic"
check library/child_process \
  "$bin/bazel/checked_linux_logic" \
  "$bin/library/core/core.contracts.cache" \
  "$bin/library/core/core.theorem.cache" \
  "$bin/library/std/std.contracts.cache" \
  "$bin/library/std/std.theorem.cache"

# No logic cache at all is fine, and an output tree with no caches lists nothing.
reset_bin
check tests/programs/cat \
  "$bin/library/core/core.contracts.cache" \
  "$bin/library/core/core.theorem.cache" \
  "$bin/library/std/std.contracts.cache" \
  "$bin/library/std/std.theorem.cache" \
  "$bin/tests/programs/cat/cat.contracts.cache" \
  "$bin/tests/programs/cat/cat.theorem.cache" \
  "$bin/tests/programs/cat/cat.verdict.cache"

rm -rf "$bin"
mkdir -p "$bin"
check tests/programs/cat
