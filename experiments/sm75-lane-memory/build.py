# SPDX-License-Identifier: Apache-2.0
"""Build and check lanes, with a C-ABI test and mandatory mutation controls."""
import hashlib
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
unit = ["--threads", "1", "--crate-name", "lanes", "--library-crates", "core"]
interface = ["--interface", core/"core.rti"]
theory = [*unit, *interface, "--contracts", core/"core.contracts",
          *logic_args, "--antt", "Lib.antt=Lib.antt"]
verdict = [r, "verdict", "--stack-size", "2097152", "--table-space", "4194304", "-O3", "--no-fallback", *unit, *logic_args]
for name in ("lanes.rt", "Lib.antt"):
    Path(name).write_bytes((ROOT/name).read_bytes())
inputs = [r, core/"core.theorem", core/"core.contracts", core/"core.rto",
          core/"core.rti", core/"core.rtc", logic/"verdict.hashes",
          ROOT/"build.py", Path("lanes.rt"), Path("Lib.antt")]
receipt = {"sha256": {p.name: sha(p) for p in inputs}, "stages": [], "rejected": []}

def run(stage, args, reject=False):
    result = subprocess.run(args, capture_output=True, text=True, timeout=90)
    diagnostic = result.stdout + result.stderr
    if reject:
        if result.returncode != 1 or f"`{reject}` has goals that its tactic" not in diagnostic:
            raise RuntimeError(f"Unexpected mutation outcome {stage} {diagnostic[-2000:]}")
        receipt["rejected"].append(stage)
        print("REJECTED", stage, flush=True)
    else:
        if result.returncode:
            raise RuntimeError(f"{stage} failed with {result.returncode} {diagnostic[-2500:]}")
        receipt["stages"].append(stage)
        print("PASS", stage, flush=True)

run("theorem", [r, "theorem", *theory, "--output", "lanes.theorem", "lanes.rt"])
run("typing", [r, "typing", *theory, "--output", "lanes.typing", "lanes.theorem"])
theorems = [core/"core.theorem", "lanes.theorem"]
run("verdict -O3 --no-fallback", [*verdict, "--output", "lanes.elf", *theorems])
run("execute", ["./lanes.elf"])
run("bodies", [r, "bodies", *unit, *interface, "--codegen-interface", core/"core.rtc",
               "--output", "lanes.rtb", "lanes.rt"])
run("object -O3 --no-fallback", [r, "object", "-O3", "--no-fallback", *unit,
                                "--output", "lanes.rto", "lanes.rtb"])
run("imports", [r, "imports", "--library", "--crate-name", "lanes", "--output",
                "lanes.o", core/"core.rto", "lanes.rto"])
run("shared base", ["cc", "-shared", "-Wl,-z,nodelete", "lanes.o", "-pthread", "-o", "base.so"])
run("shared verdict -O3 --no-fallback",
    [*verdict, "--image", "base.so", "--output", "lanes.so", *theorems])
symbols = ('sm75_blocks','sm75_word_end','sm75_store','sm75_huber_event','sm75_address_end')
assumptions = Path('lanes.so.axioms').read_text()
for symbol in symbols:
    if f'export lanes::{symbol}, as symbol `{symbol}`' not in assumptions:
        raise RuntimeError(f"Missing checked export {symbol}")
for ext in ("theorem", "typing", "elf", "so", "so.axioms"):
    name = "lanes." + ext
    receipt["sha256"][name] = sha(name)
receipt["checked_exports"] = list(symbols)
receipt["standalone_axioms_file"] = Path('lanes.elf.axioms').exists()
receipt["shared_axioms_file"] = True

text = Path('lanes.rt').read_text()
for name, symbol, before, after in [
    ('short_grid', 'sm75_blocks', '(n + 127) / 128', '(n + 126) / 128'),
    ('wrong_stride', 'sm75_word_end', 'index * 4 + 4', 'index * 8 + 4'),
    ('late_exit', 'sm75_word_end', 'if index >= n', 'if index > n'),
    ('invalid_thread', 'sm75_word_end', 'if tid >= 128', 'if tid > 128'),
    ('bad_store', 'sm75_store', 'word * 4 + 4 == end', 'word * 4 + 4 != end'),
    ('early_load', 'sm75_huber_event', 'if pc == 9', 'if pc == 8'),
    ('missing_store', 'sm75_huber_event', 'if pc == 15', 'if pc == 16'),
    ('wraparound', 'sm75_address_end', ' - n * 4 {', ' - n * 3 {'),
]:
    if text.count(before) != 1:
        raise RuntimeError(f'Expected one match for {before}')
    Path(name+'.rt').write_text(text.replace(before, after))
    run(name, [r,"theorem",*theory,"--output",name+".theorem",name+".rt"], symbol)
receipt['sha256']['verify.py'] = sha(ROOT/'verify.py')
native = subprocess.run(['python3','-B',str(ROOT/'verify.py'),str(OUT/'lanes.so')],check=True,capture_output=True,text=True)
receipt['native'] = json.loads(native.stdout)
Path("receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print('PASS',native.stdout,flush=True)
