#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Rattle/AnTT proof only, not a proof of the native emitter, CUDA driver, or GPU.
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_BIN:?path to pinned Rattle compiler}"
: "${RATTLE_CORE_DIR:?directory with pinned core.rti and core.contracts}"
: "${RATTLE_CHECKED_LOGIC:?path to checked logic}"
: "${RATTLE_LOGIC_HASHES:?path to matching logic hashes}"
: "${RATTLE_LOGIC_ARGS_FILE:?newline-separated --logic arguments as compiler accepts}"
mapfile -t LOGIC <"$RATTLE_LOGIC_ARGS_FILE"
common=(--threads 1 --crate-name dyadic_gpu_verify --library-crates core --interface "$RATTLE_CORE_DIR/core.rti" --contracts "$RATTLE_CORE_DIR/core.contracts" --checked-logic "$RATTLE_CHECKED_LOGIC" --logic-hashes "$RATTLE_LOGIC_HASHES" "${LOGIC[@]}" --antt Lib.antt=proofs/Dyadic.antt)
mkdir -p out-dyadic-proof
"$RATTLE_BIN" theorem --output out-dyadic-proof/dyadic.theorem "${common[@]}" src/dyadic_verify.rt
"$RATTLE_BIN" typing --output out-dyadic-proof/dyadic.typing "${common[@]}" out-dyadic-proof/dyadic.theorem
sed 's/i-d\*32 }/i-(d-1)*32 }/' src/dyadic_verify.rt > out-dyadic-proof/mutant.rt
n=0; "$RATTLE_BIN" theorem --output out-dyadic-proof/mutant.theorem "${common[@]}" out-dyadic-proof/mutant.rt >out-dyadic-proof/mutant.log 2>&1 || n=$?
test "$n" -eq 1 && test ! -s out-dyadic-proof/mutant.theorem && grep -E 'goal returns-clause-(earlier|exact)' out-dyadic-proof/mutant.log
sha256sum src/dyadic_verify.rt proofs/Dyadic.antt out-dyadic-proof/dyadic.theorem out-dyadic-proof/dyadic.typing
