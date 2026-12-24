#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_BIN:?path to Rattle compiler}"
: "${RATTLE_PREBUILT_LIBS:?directory containing linked standard-library .rti/.rto pairs}"
mkdir -p out
deps=()
for spec in core= os=core access=core,os global=core alloc=core,global heap=core,access,os std=core,access,alloc,global,heap,os; do
 name=${spec%%=*}; dep=${spec#*=}
 test -s "$RATTLE_PREBUILT_LIBS/$name.rti"
 test -s "$RATTLE_PREBUILT_LIBS/$name.rto"
 deps+=("$name=$RATTLE_PREBUILT_LIBS/$name.rti${dep:+,$dep}")
done
# The compiler/whole host executable is not proved. Separate theorem check below.
"$RATTLE_BIN" build --unproved --baseline --threads 1 --crate-name rattle_sass_emit --library-crates core,os,access,heap,global,alloc,std --output out/rattle-sass-emit "${deps[@]}" "sass_encoding=src/encoding.rt,core" "rattle_sass_emit=src/main.rt,core,std,sass_encoding"
