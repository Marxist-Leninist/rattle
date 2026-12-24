#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE:?compatible compiler}" "${CORE:?prebuilt checked core artifacts}"
python3 - <<'PY'
from pathlib import Path
m=Path('main.rt').read_text(); assert Path('policy.rt').read_text()==m[:m.index('fn main()->u8')]
PY
timeout 45 "$RATTLE" bodies --threads 1 --crate-name planner --library-crates core --interface "$CORE/core.rti" --codegen-interface "$CORE/core.rtc" --output planner.rtb export.rt
timeout 45 "$RATTLE" object -O3 --no-fallback --threads 1 --crate-name planner --library-crates core --output planner.rto planner.rtb "$CORE/core.rtg"
timeout 45 "$RATTLE" imports --crate-name planner --output planner-imports.o "$CORE/core.rto" planner.rto
cc -shared -Wl,-z,nodelete planner-imports.o -pthread -o planner-base.so
timeout 45 "$RATTLE" link --unproved --crate-name planner --output planner.so --image planner-base.so "$CORE/core.rto" planner.rto
nm -D planner.so |grep -E ' T rattle_(eligible|layout|payload|pick4|classify)$'
