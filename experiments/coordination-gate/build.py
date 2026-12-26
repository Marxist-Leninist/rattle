# SPDX-License-Identifier: Apache-2.0
"""Build and check sg_gate, with a C-ABI test and mandatory mutation controls."""
import ctypes as C
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
OUT = Path(tempfile.mkdtemp(prefix="checked-", dir=ROOT))
print("Build directory:", OUT, flush=True)
os.chdir(OUT)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def path(name):
    return Path(os.environ[name]).resolve()

r = path("RATTLE")
core, profile = path("RATTLE_CORE"), path("RATTLE_PROFILE")
logic, host = path("RATTLE_LOGIC"), path("RATTLE_HOST")
logic_args = ["--checked-logic", logic/"vchk_fresh", "--logic-hashes", logic/"verdict.hashes"]
for name, folder in json.loads(profile.read_text())["logic"]:
    logic_args += ["--logic", name + "=" + folder]
logic_args += ["--logic", "RattleLinuxHost=" + str(host)]
unit = ["--threads", "1", "--crate-name", "sg_gate", "--library-crates", "core"]
interface = ["--interface", core/"core.rti"]
theory = [*unit, *interface, "--contracts", core/"core.contracts",
          *logic_args, "--antt", "Lib.antt=Lib.antt"]
verdict = [r, "verdict", "--stack-size", "2097152", "--table-space", "4194304", "-O3", "--no-fallback", *unit, *logic_args]
for name in ("sg_gate.rt", "Lib.antt"):
    Path(name).write_bytes((ROOT/name).read_bytes())
inputs = [r, core/"core.theorem", core/"core.contracts", core/"core.rto",
          core/"core.rti", core/"core.rtc", logic/"verdict.hashes",
          ROOT/"build.py", Path("sg_gate.rt"), Path("Lib.antt")]
receipt = {"sha256": {p.name: sha(p) for p in inputs}, "stages": [], "rejected": []}

def run(stage, args, reject=False):
    result = subprocess.run(args, capture_output=True, text=True, timeout=90)
    diagnostic = result.stdout + result.stderr
    if reject:
        if result.returncode != 1 or "`sg_can_compact` has goals that its tactic" not in diagnostic:
            raise RuntimeError(f"Unexpected mutation outcome {stage} {diagnostic[-2000:]}")
        receipt["rejected"].append(stage)
        print("REJECTED", stage, flush=True)
    else:
        if result.returncode:
            raise RuntimeError(f"{stage} failed with {result.returncode} {diagnostic[-2500:]}")
        receipt["stages"].append(stage)
        print("PASS", stage, flush=True)

run("theorem", [r, "theorem", *theory, "--output", "sg_gate.theorem", "sg_gate.rt"])
run("typing", [r, "typing", *theory, "--output", "sg_gate.typing", "sg_gate.theorem"])
theorems = [core/"core.theorem", "sg_gate.theorem"]
run("verdict -O3 --no-fallback", [*verdict, "--output", "sg_gate.elf", *theorems])
run("execute", ["./sg_gate.elf"])
run("bodies", [r, "bodies", *unit, *interface, "--codegen-interface", core/"core.rtc",
               "--output", "sg_gate.rtb", "sg_gate.rt"])
run("object -O3 --no-fallback", [r, "object", "-O3", "--no-fallback", *unit,
                                "--output", "sg_gate.rto", "sg_gate.rtb"])
run("imports", [r, "imports", "--library", "--crate-name", "sg_gate", "--output",
                "sg_gate.o", core/"core.rto", "sg_gate.rto"])
run("shared base", ["cc", "-shared", "-Wl,-z,nodelete", "sg_gate.o", "-pthread", "-o", "base.so"])
run("shared verdict -O3 --no-fallback",
    [*verdict, "--image", "base.so", "--output", "sg_gate.so", *theorems])
if "export sg_gate::sg_can_compact, as symbol `sg_can_compact`" not in Path("sg_gate.so.axioms").read_text():
    raise RuntimeError("No checked C export")
for ext in ("theorem", "typing", "elf", "so", "so.axioms"):
    name = "sg_gate." + ext
    receipt["sha256"][name] = sha(name)

gate = C.CDLL(str(OUT/"sg_gate.so")).sg_can_compact
gate.argtypes = [C.c_uint32] * 4
gate.restype = C.c_uint32
values = (0, 1, 2, 3, 255, 65535, 2**31 - 1, 2**31, 2**32 - 1)
for inputs in itertools.product(values, repeat=4):
    if gate(*inputs) != int(inputs == (1, 1, 1, 0)):
        raise RuntimeError(f"Native test failed for {inputs!r}")
receipt["abi_cases"] = len(values)**4
print("PASS ABI", receipt["abi_cases"], flush=True)

source = Path("sg_gate.rt").read_text()
for name, before, after in [
    ("unnamed", "named == 1", "named == 0"),
    ("different", "same == 1", "same == 0"),
    ("expired", "fresh == 1", "fresh == 0"),
    ("forced", "forced == 0", "forced == 1"),
    ("noncanonical", "named == 1", "named > 0"),
    ("disabled", "{ 1 } else { 0 }", "{ 0 } else { 0 }"),
    ("nonbinary", "{ 1 } else { 0 }", "{ 1 } else { 2 }"),
]:
    if source.count(before) != 1:
        raise RuntimeError(f"Mutation does not apply uniquely {name}")
    Path(name+".rt").write_text(source.replace(before, after))
    run(name, [r, "theorem", *theory, "--output", name+".theorem", name+".rt"], reject=True)
Path("receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("All checks passed", OUT/"receipt.json", flush=True)
