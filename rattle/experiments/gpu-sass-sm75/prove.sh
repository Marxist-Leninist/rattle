#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
: "${RATTLE_BIN:?path to Rattle compiler}"
: "${RATTLE_CORE_INTERFACE:?checked core interface}"
: "${RATTLE_CORE_CONTRACTS:?matching core contracts}"
: "${RATTLE_CHECKED_LOGIC:?checked logic directory}"
: "${RATTLE_LOGIC_HASHES:?matching logic hashes}"
: "${RATTLE_LOGIC_ARGS_FILE:?one CLI argument per line for the pinned logic inputs}"
mapfile -t LOGIC <"$RATTLE_LOGIC_ARGS_FILE"
common=(--threads 1 --crate-name sass_encoding --library-crates core --interface "$RATTLE_CORE_INTERFACE" --contracts "$RATTLE_CORE_CONTRACTS" --checked-logic "$RATTLE_CHECKED_LOGIC" --logic-hashes "$RATTLE_LOGIC_HASHES" "${LOGIC[@]}" --antt Lib.antt=proofs/Encoding.antt)
mkdir -p out
"$RATTLE_BIN" theorem --output out/encoding.theorem "${common[@]}" src/encoding.rt
"$RATTLE_BIN" typing --output out/encoding.typing "${common[@]}" out/encoding.theorem
sed 's/imm \* 4294967296/imm * 4294967296 + 1/' src/encoding.rt >out/mutant.rt
rc=0; "$RATTLE_BIN" theorem --output out/mutant.theorem "${common[@]}" out/mutant.rt >out/mutant.log 2>&1 || rc=$?
test "$rc" = 1; test ! -s out/mutant.theorem;grep -q 'goal returns-clause-opcode' out/mutant.log
