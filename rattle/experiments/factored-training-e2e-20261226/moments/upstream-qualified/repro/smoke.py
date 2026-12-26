# SPDX-License-Identifier: Apache-2.0
"""Check dynamic symbol set and run a C11 client against the final shared image."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]).resolve()
IMAGE = OUT / "moments.so"
receipt = json.loads((OUT / "receipt.json").read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


if sha(IMAGE) != receipt["artifacts"]["moments.so"]:
    raise RuntimeError("Receipt mismatch")
nm = subprocess.check_output(["nm", "-D", "--defined-only", IMAGE], text=True)
symbols = sorted(line.split()[-1] for line in nm.splitlines() if line.strip())
if symbols != sorted(receipt["exports"]):
    raise RuntimeError(f"Unexpected symbol table {symbols}")
with tempfile.TemporaryDirectory(dir=OUT) as tmp:
    exe = Path(tmp) / "client"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    HERE / "smoke.c", "./moments.so", "-o", exe], cwd=OUT, check=True)
    rc = subprocess.run([exe], check=True, cwd=OUT, timeout=5).returncode
report = {"client_rc": rc, "dynamic_exports": symbols, "moments.so": sha(IMAGE),
          "CC": subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
          "inputs": {s: sha(HERE / s) for s in ("smoke.py", "smoke.c", "moments.h")}}
(OUT / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")
print("PASS C ABI", OUT / "smoke.json")
