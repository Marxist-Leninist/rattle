#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: test.sh BUILD_DIRECTORY}
mkdir -p "$out"
out=$(realpath "$out")
bash "$here/build.sh" "$out"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror "$here/tests/fixture.c" -o "$out/fixture"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -pthread \
    -include "$here/abi.h" "$here/linux.c" "$here/tests/lifecycle_regressions.c" -Wl,--wrap=syscall \
    -o "$out/lifecycle_regressions"
bash "$here/test_lost_ownership.sh" "$out"
bash "$here/test_abi.sh" "$out"
export PARENT_ONLY=present
exec 9</dev/null
ulimit -n 48
timeout 20 "$out/app" "$out/fixture"
timeout 20 "$out/lifecycle_regressions"
