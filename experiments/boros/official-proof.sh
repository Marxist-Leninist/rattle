#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Reproduce two upstream Boros proof targets without modifying proofs or pins.
set -euo pipefail
[[ $# == 2 ]] || { echo "Usage: bash official-proof.sh BOROS_GIT UPSTREAM_RATTLE_GIT" >&2; exit 2; }
case "$(uname -s):$(uname -m)" in
    Linux:x86_64) ;;
    *) echo "The upstream proof executable requires Linux x86-64." >&2; exit 2;;
esac
grep -qw avx2 /proc/cpuinfo || { echo "The upstream proof executable requires AVX2; use the separate scalar experiment." >&2; exit 2; }
boros=$(cd "$1" && pwd)
rattle=$(cd "$2" && pwd)
boros_pin=09a130a8bb7bd44781cc690d7bc270a6489f7969
rattle_pin=3237c1496bb7566637d2bacf51c67d8c984d4e56
[[ "$(git -C "$boros" rev-parse HEAD)" == "$boros_pin" ]]
[[ "$(git -C "$rattle" rev-parse HEAD)" == "$rattle_pin" ]]
git -C "$boros" diff --quiet
git -C "$boros" diff --cached --quiet
[[ -z "$(git -C "$boros" ls-files --others --exclude-standard)" ]]
cd "$boros"
export BOROS_STRICT_TOOLCHAIN=1
sh scripts/check-rattle.sh "$rattle"
printf 'Boros %s; upstream Rattle %s\n' "$boros_pin" "$rattle_pin"
sha256sum "$rattle/rattle/build/rattle"
sh scripts/link-rattle.sh "$rattle"
[[ "$(bazel --version)" == "bazel $(cat .bazelversion)" ]]
bazel --batch build --jobs=1 --lockfile_mode=error //examples/workflow //examples/products
./bazel-bin/examples/workflow/workflow
./bazel-bin/examples/products/products
sha256sum ./bazel-bin/examples/workflow/workflow ./bazel-bin/examples/products/products
printf 'Pinned upstream Boros proof build: workflow and products passed.\n'
