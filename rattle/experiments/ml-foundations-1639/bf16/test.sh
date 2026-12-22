#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
rt=${RATTLE:?set RATTLE to a compatible compiler}
lib=${RATTLE_LIBRARY:?set RATTLE_LIBRARY to the matching rattle/library directory}
output=${1:?usage: bash test.sh /absolute/path/to/new-artifact}
test ! -e "$output"
"$rt" build --unproved --threads 1 --crate-name fixture --output "$output" \
  --library-crates core,os,access,heap,global,alloc,std \
  "core=$lib/core/src/lib.rt" "os=$lib/os/src/lib.rt,core" \
  "access=$lib/access/src/lib.rt,core,os" "heap=$lib/heap/src/lib.rt,core,access,os" \
  "global=$lib/global/src/lib.rt,core,access,os" "alloc=$lib/alloc/src/lib.rt,core,global" \
  "std=$lib/std/src/lib.rt,core,access,alloc,global,heap,os" fixture=fixture.rt,core,std
"$output"
