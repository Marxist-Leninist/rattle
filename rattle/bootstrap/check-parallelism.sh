#!/bin/bash
# SPDX-License-Identifier: Apache-2.0

# Exercise bootstrap scheduling without compiling Rattle or running AnTT.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cat > "$work/task.py" <<'PY'
import fcntl
import json
import os
from pathlib import Path
import sys
import time

root, crate, step = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
key = f"{crate}:{step}"
failure = os.environ.get("FAIL_STEP") == key

def update(start):
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / "state.json"
        state = json.loads(path.read_text()) if path.exists() else {
            "active": 0, "maximum": 0, "completed": [], "events": []
        }
        if start:
            if step != "optimized" and crate:
                for interface in ("interface", "codegen-interface"):
                    assert f"{crate - 1}:{interface}" in state["completed"]
            if step == "optimized":
                assert len(state["completed"]) >= 27
            state["active"] += 1
            state["maximum"] = max(state["maximum"], state["active"])
        else:
            state["active"] -= 1
            if not failure:
                state["completed"].append(key)
        state["events"].append(["start" if start else "end", key])
        path.write_text(json.dumps(state))

update(True)
if step == "optimized" and crate == 2:
    (root / "third-started").touch()
if step == "optimized" and crate == 0 and os.environ.get("JOBS") == "2":
    deadline = time.monotonic() + 10
    while not (root / "third-started").exists():
        assert time.monotonic() < deadline, "a free slot was not reused while the first job was running"
        time.sleep(0.005)
time.sleep(0.2 if step in ("object", "bodies") else 0.005)
update(False)
sys.exit(int(os.environ.get("FAIL_CODE", "7")) if failure else 0)
PY

cat > "$work/driver.sh" <<'SH'
set -euo pipefail
cd "$1/rattle"
source bootstrap/steps.sh
crates() { for ((i = 0; i < 9; i++)); do echo "test/$i"; done; }
source_step() { python3 "$2/../task.py" "$2" "${3##*/}" "$4"; }
optimize_crate() { python3 "$2/../task.py" "$2" "${3##*/}" optimized; }
if [ "${FIT:-}" ]; then jobs_that_fit() { echo "$FIT"; }; fi
# `optimize` takes no crate, only an option.
if [ "$3" = compile ]; then compile unused "$2" compiler/cli/rattle; else optimize unused "$2"; fi
SH

# steps COMMAND...: runs a function of steps.sh, on what looks like a machine with four cores.
steps() { (cd "$repo/rattle" && source bootstrap/steps.sh && nproc() { echo 4; } && "$@"); }
large=$(awk '/^MemAvailable/ { print int($2 / 2.5) }' /proc/meminfo)
[ "$(steps jobs_that_fit 1) $(steps jobs_that_fit "$large") $(steps jobs_that_fit 1e15)" = "4 2 1" ] ||
  { echo "the number of jobs that fit is wrong" >&2; exit 1; }
[ "$(JOBS='' steps cargo_jobs) $(JOBS=2 steps cargo_jobs) $(JOBS=2147483647 steps cargo_jobs)" = " --jobs=2 --jobs=4" ] ||
  { echo "Cargo's number of jobs is wrong" >&2; exit 1; }

# Without JOBS, the limit is the number that fits.
mkdir "$work/default"
env -u JOBS FIT=2 bash "$work/driver.sh" "$repo" "$work/default" optimize > /dev/null
python3 - "$work/default/state.json" <<'PY'
import json
import sys

state = json.load(open(sys.argv[1]))
assert 0 < state["maximum"] <= 2, state
assert len(state["completed"]) == 36, state
PY

for limit in 1 2 3 20 2147483647; do
  for mode in compile optimize; do
    state=$work/$mode-$limit
    mkdir "$state"
    JOBS=$limit bash "$work/driver.sh" "$repo" "$state" "$mode" > /dev/null
    python3 - "$state/state.json" "$limit" "$mode" <<'PY'
import json
import sys

state = json.load(open(sys.argv[1]))
assert state["active"] == 0, state
assert 0 < state["maximum"] <= int(sys.argv[2]), state
assert len(state["completed"]) == (27 if sys.argv[3] == "compile" else 36), state
if sys.argv[3] == "optimize" and sys.argv[2] == "2":
    assert state["events"].index(["start", "2:optimized"]) < state["events"].index(["end", "0:optimized"]), state
PY
  done
done

for code in 7 127; do
  for step in 0:object 0:interface 0:codegen-interface 8:object 0:optimized 8:optimized; do
    state=$work/failure-$code-${step/:/-}
    mkdir "$state"
    set +e
    mode=compile
    [[ $step != *:optimized ]] || mode=optimize
    FAIL_CODE=$code FAIL_STEP=$step JOBS=3 bash "$work/driver.sh" "$repo" "$state" "$mode" > /dev/null 2> "$state/error"
    status=$?
    set -e
    [ "$status" = "$code" ] || { cat "$state/error" >&2; echo "failure status was lost: $step ($status)" >&2; exit 1; }
    grep -q "^error: .* test/${step%:*}\( ${step#*:}\)\? ended with status $code\$" "$state/error" ||
      { cat "$state/error" >&2; echo "nothing says that $step failed" >&2; exit 1; }
    python3 - "$state/state.json" <<'PY'
import json
import sys
assert json.load(open(sys.argv[1]))["active"] == 0
PY
  done
done

# If only the script's shell is killed, its stage starts no other job. The stage's output ends with its last process.
state=$work/killed
mkdir "$state"
exec 3< <(exec env JOBS=1 bash "$work/driver.sh" "$repo" "$state" compile 2> "$state/error")
script=$!
until [ -s "$state/state.json" ]; do
  kill -0 "$script" 2> /dev/null || { cat "$state/error" >&2; echo "the stage didn't start" >&2; exit 1; }
  sleep 0.01
done
kill -KILL "$script"
cat <&3 > /dev/null
exec 3<&-
python3 - "$state/state.json" <<'PY'
import json
import sys

state = json.load(open(sys.argv[1]))
assert state["active"] == 0, state
assert len(state["completed"]) < 27, "the stage went on without its script"
PY

for limit in 0 -1 invalid 2147483648 9223372036854775808 18446744073709551616; do
  state=$work/invalid-$limit
  mkdir "$state"
  set +e
  JOBS=$limit bash "$work/driver.sh" "$repo" "$state" compile > /dev/null 2> "$state/error"
  status=$?
  set -e
  [ "$status" = 2 ] || { echo "invalid JOBS=$limit was accepted" >&2; exit 1; }
done

echo "Bootstrap scheduling respects job limits, dependency barriers, and failures."
