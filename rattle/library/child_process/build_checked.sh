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
export Z3=${Z3:-z3}
"$Z3" -version
inputs=(abi.h linux.c src/lib.rt src/lifecycle.rt examples/monitor.rt
        build.sh test.sh test_abi.sh test_lost_ownership.sh tests/*.c tests/*.rt
        verification/abi/*.py verification/rattle_lifecycle/{Lib.antt,verify.py,receipt.json}
        verification/kernel/{check.py,probe.py})
sha256sum "${inputs[@]}" > "$out/inputs.sha256"
# Bind this build to the exact helper source in the recorded Rattle run.
# The receipt check does not replace reproducing the theorem with verify.py.
python3 - <<'PY'
import hashlib, json
from pathlib import Path
p = Path("verification/rattle_lifecycle")
r = json.loads((p / "receipt.json").read_text())
for name, file in [("helper", Path("src/lifecycle.rt")), ("verifier", p / "verify.py"),
                   ("proof_rules", p / "Lib.antt")]:
    if hashlib.sha256(file.read_bytes()).hexdigest() != r[name+"_sha256"]:
        raise SystemExit("Rerun the lifecycle proof for the changed " + name)
if r.get("status") != "passed" or not r.get("same_production_bytes"):
    raise SystemExit("Missing successful lifecycle proof record")
PY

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
# The outer timeout uses a different failure code from the monitor's 124.
timeout --preserve-status 10 "$app" 3 /bin/true
status=0
timeout --preserve-status 10 "$app" 1 /bin/sleep 4 || status=$?
test "$status" = 124 || { echo "Unexpected deadline status $status" >&2; exit 1; }
sha256sum --check --quiet "$out/inputs.sha256"
test "$(sha256sum "$app")" = "$digest"
mv -- "$app" "$out/monitor"
(cd "$out" && sha256sum monitor > monitor.sha256 && sha256sum --check monitor.sha256)
echo "PASS native monitor checks"
