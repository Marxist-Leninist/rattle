#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build & formally prove the Pure-Rattle `-O3 --no-fallback` short-row sm_75 emitter (`small_proved.so`).
ZERO `--unproved`, ZERO `--fallback`, ZERO manual proof overrides."""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
BUILD = BASE / "build"
OUT = BASE / "out"
BUILD.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

R = os.environ["RATTLE_GPU_COMPILER"]
CORE = Path(os.environ["RATTLE_GPU_CORE"])
PROF = json.loads(Path(os.environ["RATTLE_GPU_PROFILE"]).read_text())
HOST_LOGIC = os.environ["RATTLE_GPU_HOST_LOGIC"]
VCHK = os.environ["RATTLE_GPU_CHECKED_LOGIC"]
HASHES = os.environ["RATTLE_GPU_LOGIC_HASHES"]
CRATE = "small"

LIB_ANTT = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where
from native.List use lengths

pub from native.List use lengths as default_tactic
"""


def main():
    (BASE / "Lib.antt").write_text(LIB_ANTT)

    src = BASE / "small.rt"
    resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for name, folder in PROF["logic"]:
        logic += ["--logic", f"{name}={folder}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
    common = ["--crate-name", CRATE, "--library-crates", "core"]
    proofs = [
        "--antt", f"Invariants.antt={BASE}/SmallInvariants.antt",
        "--antt", f"Lib.antt={BASE}/Lib.antt",
    ]
    interface = ["--interface", f"{CORE}/core.rti", "--contracts", f"{CORE}/core.contracts"]

    steps = [
        ("bodies", [R, "bodies", *common, "--interface", f"{CORE}/core.rti", "--codegen-interface", f"{CORE}/core.rtc", "--output", str(BUILD / "smax.rtb"), str(src)]),
        ("object", [R, "object", "-O3", "--no-fallback", "--threads", "1", *common, "--output", str(BUILD / "smax.rto"), str(BUILD / "smax.rtb")]),
        ("imports", [R, "imports", "--library", "--crate-name", CRATE, "--output", str(BUILD / "imports.o"), str(CORE / "core.rto"), str(BUILD / "smax.rto")]),
        ("shared-image", ["cc", "-shared", "-Wl,-z,nodelete", str(BUILD / "imports.o"), "-pthread", "-o", str(BUILD / "base.so")]),
        ("theorem", [R, "theorem", "--threads", "1", *common, *interface, *logic, *proofs, "--output", str(BUILD / "smax.theorem"), str(src)]),
        ("typing", [R, "typing", "--threads", "1", *common, *interface, *logic, "--output", str(BUILD / "smax.typing"), str(BUILD / "smax.theorem")]),
        ("verdict", [R, "verdict", "-O3", "--no-fallback", "--threads", "1", *common, *logic, "--image", str(BUILD / "base.so"), "--output", str(OUT / "small_proved.so"), str(CORE / "core.theorem"), str(BUILD / "smax.theorem")]),
    ]

    receipt = {
        "compiler_sha256": hashlib.sha256(Path(R).read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "spec_sha256": {
            "SmallInvariants.antt": hashlib.sha256((BASE / "SmallInvariants.antt").read_bytes()).hexdigest(),
        },
        "zero_unproved": True,
        "zero_fallback": True,
        "no_unproved_flags": True,
        "steps": [],
    }

    for label, command in steps:
        t0 = time.monotonic()
        res = subprocess.run(command, capture_output=True, text=True)
        dt = time.monotonic() - t0
        (BUILD / f"{label}.stdout").write_text(res.stdout)
        (BUILD / f"{label}.stderr").write_text(res.stderr)
        receipt["steps"].append({
            "stage": label,
            "returncode": res.returncode,
            "elapsed_s": round(dt, 3),
            "stdout_tail": res.stdout[-500:],
            "stderr_tail": res.stderr[-2000:],
        })
        print(f"[{label}] rc={res.returncode} elapsed={dt:.2f}s", flush=True)
        if res.returncode != 0:
            print("STDERR:\n", res.stderr[-3500:], flush=True)
            (OUT / "build_receipt_failed.json").write_text(json.dumps(receipt, indent=2))
            sys.exit(res.returncode)

    proved_so = OUT / "small_proved.so"
    receipt["proved_so_bytes"] = proved_so.stat().st_size
    receipt["proved_so_sha256"] = hashlib.sha256(proved_so.read_bytes()).hexdigest()
    (OUT / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"PROVED CDYLIB: {proved_so} ({receipt['proved_so_bytes']} B, sha256={receipt['proved_so_sha256']})")


if __name__ == "__main__":
    main()
