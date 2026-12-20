#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Publish a local monitor only after verification of its final linked bytes.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: build_checked.sh NEW_OUTPUT_DIRECTORY}
mkdir -- "$out"
out=$(realpath "$out")
cd "$here"
export PYTHONDONTWRITEBYTECODE=1
export LC_ALL=C.UTF-8
export RATTLE=${RATTLE:-"$here/../../build/rattle"}
export RATTLE_LIBRARY=${RATTLE_LIBRARY:-"$here/.."}
RATTLE=$(realpath -- "$RATTLE")
RATTLE_LIBRARY=$(realpath -- "$RATTLE_LIBRARY")
export Z3=${Z3:-z3}
"$Z3" -version
inputs=(abi.h linux.c src/lib.rt src/lifecycle.rt examples/monitor.rt
        build.sh build_checked.sh test.sh test_abi.sh test_lost_ownership.sh tests/*.c tests/*.rt
        verification/build_provenance.py verification/abi/*.py verification/rattle_lifecycle/{Lib.antt,verify.py,receipt.json}
        verification/kernel/{check.py,probe.py} verification/native_c/*.py)
sha256sum "${inputs[@]}" > "$out/inputs.sha256"
# Validate the existing proof receipt against this compiler and core library.
# This binds inputs; it does not replace generating or replaying a theorem.
proof_inputs=(python3 verification/build_provenance.py
              --child-process "$here" --compiler "$RATTLE" --library "$RATTLE_LIBRARY")
"${proof_inputs[@]}" --record "$out/proof-inputs.json"

python3 verification/kernel/check.py
python3 verification/kernel/probe.py
bash test.sh "$out/native-tests"
bash build.sh "$out/candidate" "$here/examples/monitor.rt"
app="$out/candidate/app"
digest=$(sha256sum "$app")
python3 verification/abi/check.py "$app" --emit "$out/queries"
python3 verification/abi/helpers.py "$app" --emit "$out/queries"
python3 verification/abi/negative.py "$app"
python3 verification/abi/helpers_negative.py "$app"
python3 verification/native_c/check.py "$app" --output "$out/native-c" --negative-controls
# The outer timeout uses a different failure code from the monitor's 124.
timeout --preserve-status 10 "$app" 3 /bin/true
status=0
timeout --preserve-status 10 "$app" 1 /bin/sleep 4 || status=$?
test "$status" = 124 || { echo "Unexpected deadline status $status" >&2; exit 1; }
"${proof_inputs[@]}" --check "$out/proof-inputs.json"
sha256sum --check --quiet "$out/inputs.sha256"
test "$(sha256sum "$app")" = "$digest"
mv -- "$app" "$out/monitor"
(cd "$out" && sha256sum monitor > monitor.sha256 && sha256sum --check monitor.sha256)
echo "PASS native monitor checks"
