# SPDX-License-Identifier: Apache-2.0
"""Prove, compile and run the scalar routing and attention references."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TC = Path(os.environ["RATTLE_TOOLCHAIN"]).resolve()
R = TC / "rattle-cdylib"
CORE = TC / "core_fma"
OUT = Path(tempfile.mkdtemp(prefix="loop-refs-"))
print(OUT, flush=True)
os.chdir(OUT)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


pins = {
    R: "e3139e4e16e06c7e297405d232fd7d6b14137e4082320cf549ba79e213cd67ae",
    TC / "verdict.hashes": "7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985",
    CORE / "core.theorem": "454ca3c4f13570cbae8590154fe048928b9912ba2c00ec867d7a93619173691e",
    CORE / "core.typing": "8a7b10ef725d0323fbf52df1a8b3d3ea7fcc496f62d76fd3a2c0879b0c00865c",
    CORE / "core.rti": "7a52985dcecebfb843bcdf0bebdd838c32cd8cdc13cb0c230536fde6849ba5d7",
    CORE / "core.rtc": "c65d0c7bb6370ed6484c95e1fd5fa5578b95bf48248f5f6702b93a5d2b157e7d",
    CORE / "core.contracts": "1c65486f9bba885c082e73b63842f096c4d2332e2e6d719a3375f37004c2a183",
    CORE / "core.rto": "df28314feb9615c87d086a0181fdd4aea4c0e1a23b51af2c88d69b1fb1432ed1",
}
for path, expected in pins.items():
    if sha(path) != expected:
        raise RuntimeError(f"Unrecognised input {path.name}")

symbols = ["first_key", "beta25_num", "route_pos", "route_neg"]
exported = (HERE / "loop.rt").read_text()
Path("loop.rt").write_text(exported)
Path("Lib.antt").write_bytes((HERE / "Lib.antt").read_bytes())

logic = ["--checked-logic", TC / "checked_logic", "--logic-hashes", TC / "verdict.hashes"]
for name, _ in json.loads((TC / "logic_profile.json").read_text())["logic"]:
    logic += ["--logic", f"{name}={TC / 'logic_sources' / name}"]
logic += ["--logic", f"RattleLinuxHost={TC / 'host_logic'}"]
unit = ["--threads", "1", "--crate-name", "loop", "--library-crates", "core"]
interface = ["--interface", CORE / "core.rti"]
theory = [*unit, *interface, "--contracts", CORE / "core.contracts", *logic, "--antt", "Lib.antt=Lib.antt"]
release = ["-O3", "--no-fallback"]
verdict = [R, "verdict", "--stack-size", "2097152", "--table-space", "4194304", *release, *unit, *logic]
theorems = [CORE / "core.theorem", "loop.theorem"]
receipt = {"schema": "looped-moe-refs-v1", "target": "x86_64-linux",
           "compiler_commit": "8320c3e803ed242f4a8eadffd26fbbf10d64704d",
           "inputs": {p.name: val for p, val in pins.items()}, "stages": {}, "rejections": {}}


def run(stage, args, expect=0, reject=None):
    result = subprocess.run(args, capture_output=True, text=True, timeout=180)
    diag = result.stdout + result.stderr
    Path(stage + ".log").write_text(diag)
    if result.returncode != expect:
        raise RuntimeError(f"{stage} exited {result.returncode}: {diag[-2000:]}")
    if reject:
        if (f"`{reject}` has goals that its tactic" not in diag
                or Path(stage + ".theorem").exists()):
            raise RuntimeError(f"{stage} unexpected rejection: {diag[-2000:]}")
        receipt["rejections"][stage] = {"function": reject, "rc": expect, "theorem_emitted": False}
    else:
        measured = sha(stage + ".log")
        if "-O3" in args and any(q in diag.lower() for q in ("not optimized", "did not fit", "unproved", "fallback to")):
            raise RuntimeError(f"Unexpected {stage} diagnostic, inspect {stage}.log before proceeding")
        receipt["stages"][stage] = {"rc": expect, "output_bytes": len(diag.encode()),
                                     "log_sha256": measured}
    print("PASS", stage, flush=True)
    return result.stdout


run("theorem", [R, "theorem", *theory, "--output", "loop.theorem", "loop.rt"])
run("typing", [R, "typing", *theory, "--output", "loop.typing", "loop.theorem"])
run("verdict-O3-no-fallback", [*verdict, "--output", "loop.elf", *theorems])
run("self-test", ["./loop.elf"], 42)
run("bodies", [R, "bodies", *unit, *interface, "--codegen-interface", CORE / "core.rtc",
               "--output", "loop.rtb", "loop.rt"])
run("object-O3-no-fallback", [R, "object", *release, *unit, "--output", "loop.rto", "loop.rtb"])
run("imports", [R, "imports", "--library", "--crate-name", "loop", "--output",
                "loop.o", CORE / "core.rto", "loop.rto"])
run("link", ["cc", "-shared", "-Wl,-z,nodelete", "loop.o", "-pthread", "-o", "base.so"])
run("shared-verdict-O3-no-fallback", [*verdict, "--image", "base.so", "--output", "loop.so", *theorems])
sidecar = Path("loop.so.axioms").read_text()
for symbol in symbols:
    if f"export loop::{symbol}, as symbol `{symbol}`" not in sidecar:
        raise RuntimeError(f"Missing checked export {symbol}")
receipt["exports"] = symbols
receipt["scope"] = "Checked MIR contracts. Shared machine image and caller outside the theorem."
receipt["python"] = sys.version.split()[0]

for name, function, before, after in [
    ("bad_win", "first_key", "pos - 1023 }\n    else", "pos - 1022 }\n    else"),
    ("bad_beta", "beta25_num", "3 * (current as u32)", "2 * (current as u32)"),
    ("bad_state", "route_pos", "(w as u32) * (x as u32)", "(w as u32) * (prev as u32)"),
    ("bad_delta", "route_neg", "(d as u32) * (prev as u32)", "(d as u32) * (x as u32)"),
]:
    if exported.count(before) != 1:
        raise RuntimeError(name)
    Path(name + ".rt").write_text(exported.replace(before, after))
    run(name, [R, "theorem", *theory, "--output", name + ".theorem", name + ".rt"], 1, function)

receipt["artifacts"] = {p.name: sha(p) for p in sorted(OUT.glob("loop.*")) if p.is_file()}
for name in ("build.py", "loop.rt", "replay.py", "Lib.antt"):
    receipt["inputs"][name] = sha(HERE / name)
receipt["replay"] = json.loads(run("replay", [sys.executable, "-B", HERE / "replay.py", OUT / "loop.so"]))
Path("receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("Receipt", OUT / "receipt.json")
