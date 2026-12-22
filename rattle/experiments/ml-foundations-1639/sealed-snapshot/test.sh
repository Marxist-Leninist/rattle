#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: test.sh NEW_OUTPUT_DIRECTORY}
mkdir -- "$out"
out=$(realpath "$out")
printf abcdefgh > "$out/input"
: > "$out/empty"
ln -s "$out/input" "$out/link"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror "$here/test_seals.c" -o "$out/test-seals"
"$out/test-seals" "$out/input"
printf abcdefgh > "$out/input"
bash "$here/build.sh" "$out/rattle"
"$out/rattle/app" "$out/input" "$out/empty" "$out/link"
