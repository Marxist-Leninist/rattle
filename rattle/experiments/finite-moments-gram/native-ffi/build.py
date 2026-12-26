# SPDX-License-Identifier: Apache-2.0
"""Verify the original arithmetic again after C ABI export. Replay via the final image."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "native-qualification"
TC = Path(os.environ["RATTLE_TOOLCHAIN"]).resolve()
R = TC / "rattle-cdylib"
CORE = TC / "core_fma"
OUT = Path(tempfile.mkdtemp(prefix="moments-ffi-", dir=HERE))
print(OUT, flush=True)
os.chdir(OUT)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


pins = {
    SRC / "moments.rt": "078795f519d1938817ce8746173eb49465ce3b3617f784e1fc883322e782d040",
    SRC / "Lib.antt": "31adee7fe11ce58798586b5508951403d192663e6e832139ec6025833bd39700",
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

source = (SRC / "moments.rt").read_text()
symbols = re.findall(r"^pub fn (\w+)\(", source, re.M)
if len(set(symbols)) != 14 or source.count("pub fn ") != 14:
    raise RuntimeError("unexpected API")
symbols = ["ffi_" + name for name in symbols]
exported = source + (HERE / "exports.rt.inc").read_text()
Path("moments.rt").write_text(exported)
Path("Lib.antt").write_bytes((SRC / "Lib.antt").read_bytes())

logic = ["--checked-logic", TC / "checked_logic", "--logic-hashes", TC / "verdict.hashes"]
for name, _ in json.loads((TC / "logic_profile.json").read_text())["logic"]:
    logic += ["--logic", f"{name}={TC / 'logic_sources' / name}"]
logic += ["--logic", f"RattleLinuxHost={TC / 'host_logic'}"]
unit = ["--threads", "1", "--crate-name", "moments", "--library-crates", "core"]
interface = ["--interface", CORE / "core.rti"]
theory = [*unit, *interface, "--contracts", CORE / "core.contracts", *logic, "--antt", "Lib.antt=Lib.antt"]
release = ["-O3", "--no-fallback"]
verdict = [R, "verdict", "--stack-size", "2097152", "--table-space", "4194304", *release, *unit, *logic]
theorems = [CORE / "core.theorem", "moments.theorem"]
receipt = {"schema": "finite-moments-native-ffi-v1", "target": "x86_64-linux",
           "compiler_commit": "8320c3e803ed242f4a8eadffd26fbbf10d64704d",
           "source_commit": "493211f966bd158d3ebaade347a7d8746682cc2a",
           "inputs": {p.name: val for p, val in pins.items()}, "stages": {}, "rejections": {}}


# Fail on *any* unexpected diagnostic, even if the compiler exits successfully.
# These are exactly the resource note, specialization note, and the resource
# note plus the checked C-ABI sidecar, respectively. See README.md.
diagnostics = {
    "verdict-O3-no-fallback": "5644ef033d2090fc9d365a4a13989bc9e94942e989613ed888877e0bab07b5cd",
    "object-O3-no-fallback": "b1d0b6ebeb56fc29b0ffc56d94cae7c13a52916012370e313df09068673fe603",
    "shared-verdict-O3-no-fallback": "4ff6eda748b61fb69959d29ec3d6c9c7b7b12f58d5d12d7d711a7e75d6c6eaf7",
}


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
        if "-O3" in args and measured != diagnostics[stage]:
            raise RuntimeError(f"Unexpected {stage} diagnostic, inspect {stage}.log before proceeding")
        receipt["stages"][stage] = {"rc": expect, "output_bytes": len(diag.encode()),
                                     "log_sha256": measured}
    print("PASS", stage, flush=True)
    return result.stdout


run("theorem", [R, "theorem", *theory, "--output", "moments.theorem", "moments.rt"])
run("typing", [R, "typing", *theory, "--output", "moments.typing", "moments.theorem"])
run("verdict-O3-no-fallback", [*verdict, "--output", "moments.elf", *theorems])
run("self-test", ["./moments.elf"], 42)
run("bodies", [R, "bodies", *unit, *interface, "--codegen-interface", CORE / "core.rtc",
               "--output", "moments.rtb", "moments.rt"])
run("object-O3-no-fallback", [R, "object", *release, *unit, "--output", "moments.rto", "moments.rtb"])
run("imports", [R, "imports", "--library", "--crate-name", "moments", "--output",
                "moments.o", CORE / "core.rto", "moments.rto"])
run("link", ["cc", "-shared", "-Wl,-z,nodelete", "moments.o", "-pthread", "-o", "base.so"])
run("shared-verdict-O3-no-fallback", [*verdict, "--image", "base.so", "--output", "moments.so", *theorems])
sidecar = Path("moments.so.axioms").read_text()
for symbol in symbols:
    if f"export moments::{symbol}, as symbol `{symbol}`" not in sidecar:
        raise RuntimeError(f"Missing checked export {symbol}")
receipt["exports"] = symbols
receipt["scope"] = "Checked MIR contracts. Shared machine image and caller outside the theorem."
receipt["python"] = sys.version.split()[0]

for name, function, before, after in [
    ("bad_ffi_limit", "ffi_append_count", "if n <= 63 {", "if n < 63 {"),
    ("bad_square", "append_square_sum", "{ q + x * x }", "{ q + x }"),
    ("bad_scatter", "scatter_numerator", "{ n * q - s * s }", "{ n * q }"),
    ("bad_gram", "gram_psd_gate", "if c * c <= dx * dy", "if c * c < dx * dy"),
]:
    if exported.count(before) != 1:
        raise RuntimeError(name)
    Path(name + ".rt").write_text(exported.replace(before, after))
    run(name, [R, "theorem", *theory, "--output", name + ".theorem", name + ".rt"], 1, function)

receipt["artifacts"] = {p.name: sha(p) for p in sorted(OUT.glob("moments.*")) if p.is_file()}
for name in ("build.py", "binding.py", "replay.py", "exports.rt.inc"):
    receipt["inputs"][name] = sha(HERE / name)
receipt["replay"] = json.loads(run("replay", [sys.executable, "-B", HERE / "replay.py", OUT / "moments.so"]))
Path("receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("Receipt", OUT / "receipt.json")
