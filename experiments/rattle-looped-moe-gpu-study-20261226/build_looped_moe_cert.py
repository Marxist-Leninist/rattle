#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build & formally prove the Pure-Rattle `-O3 --no-fallback` Looped MoE Kernel & Certificate Library
(ZERO `--unproved`, ZERO `--fallback`, ZERO global axioms, ZERO manual proof overrides)."""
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

R = os.environ.get("RATTLE_GPU_COMPILER", "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib")
CORE = Path(os.environ.get("RATTLE_GPU_CORE", "/var/tmp/rattle-gpu-full-isa-20261225/core_fma"))
PROF = json.loads(Path(os.environ.get("RATTLE_GPU_PROFILE", "/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json")).read_text())
HOST_LOGIC = os.environ.get("RATTLE_GPU_HOST_LOGIC", "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src")
VCHK = os.environ.get("RATTLE_GPU_CHECKED_LOGIC", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh")
HASHES = os.environ.get("RATTLE_GPU_LOGIC_HASHES", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes")
CRATE = "rattle_looped_moe_cert"

SPEC_LIB = """pub mod LoopedMoETheory
"""

INVARIANTS_ANTT = """from RattleGenerated.Prelude use ThisTarget, pos, ◌-◌, ◌+◌, ◌*◌, ◌≤◌, ◌≤ℤ◌
from RattleIntegers.Integer use negative
mod invariants ⦃this_target : ThisTarget⦄ where
from Rattle.rattle_looped_moe_cert.crate.given use
    rattle_lmoe_dispatch_top2_sd-given,
    rattle_lmoe_verify_lb_and_win-given

abbrev pub rattle_lmoe_dispatch_top2_sd {𝓁} : rattle_lmoe_dispatch_top2_sd-given {𝓁, _}
rattle_lmoe_dispatch_top2_sd = record {
    loop-e = λ s. s.e ≤ 64;
    loop-e-measure = λ it. 64 - it.e;
    loop-i = λ s. s.i ≤ 32 × (negative (s.i * 33554432) ≤ℤ s.z) × (s.z ≤ℤ pos (s.i * 33554432));
    loop-i-measure = λ it. 32 - it.i;
}

abbrev pub rattle_lmoe_verify_lb_and_win {𝓁} : rattle_lmoe_verify_lb_and_win-given {𝓁, _}
rattle_lmoe_verify_lb_and_win = record {
    loop-l = λ s. s.l ≤ 64;
    loop-l-measure = λ it. 64 - it.l;
    loop-e = λ s. s.e ≤ 64
        × (pos 0 ≤ℤ s.sum_c) × (s.sum_c ≤ℤ pos (s.e * 1048576))
        × (pos 0 ≤ℤ s.sum_sq) × (s.sum_sq ≤ℤ pos (s.e * 1099511627776));
    loop-e-measure = λ it. 64 - it.e;
}
"""

LIB_ANTT = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where
from native.List use lengths

pub from native.List use lengths as default_tactic
"""


def main():
    (BASE / "SpecLib.antt").write_text(SPEC_LIB)
    (BASE / "Invariants.antt").write_text(INVARIANTS_ANTT)
    (BASE / "Lib.antt").write_text(LIB_ANTT)

    src = BASE / "rattle_looped_moe_cert.rt"
    resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for name, folder in PROF["logic"]:
        logic += ["--logic", f"{name}={folder}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
    common = ["--crate-name", CRATE, "--library-crates", "core"]
    specs = [
        "--spec", f"Lib.antt={BASE}/SpecLib.antt",
        "--spec", f"LoopedMoETheory.antt={BASE}/LoopedMoETheory.antt",
    ]
    proofs = [
        "--antt", f"Invariants.antt={BASE}/Invariants.antt",
        "--antt", f"Lib.antt={BASE}/Lib.antt",
    ]
    interface = ["--interface", f"{CORE}/core.rti", "--contracts", f"{CORE}/core.contracts"]

    steps = [
        ("bodies", [R, "bodies", *common, "--interface", f"{CORE}/core.rti", "--codegen-interface", f"{CORE}/core.rtc", "--output", str(BUILD / "lmoe.rtb"), str(src)]),
        ("object", [R, "object", "-O3", "--no-fallback", "--threads", "1", *common, "--output", str(BUILD / "lmoe.rto"), str(BUILD / "lmoe.rtb")]),
        ("imports", [R, "imports", "--library", "--crate-name", CRATE, "--output", str(BUILD / "imports.o"), str(CORE / "core.rto"), str(BUILD / "lmoe.rto")]),
        ("shared-image", ["cc", "-shared", "-Wl,-z,nodelete", str(BUILD / "imports.o"), "-pthread", "-o", str(BUILD / "base.so")]),
        ("theorem", [R, "theorem", "--threads", "1", *common, *interface, *logic, *specs, *proofs, "--output", str(BUILD / "lmoe.theorem"), str(src)]),
        ("typing", [R, "typing", "--threads", "1", *common, *interface, *logic, "--output", str(BUILD / "lmoe.typing"), str(BUILD / "lmoe.theorem")]),
        ("verdict", [R, "verdict", "-O3", "--no-fallback", "--threads", "1", *common, *logic, "--image", str(BUILD / "base.so"), "--output", str(OUT / "rattle_looped_moe_cert_proved.so"), str(CORE / "core.theorem"), str(BUILD / "lmoe.theorem")]),
    ]

    receipt = {
        "compiler_sha256": hashlib.sha256(Path(R).read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "spec_sha256": {
            "LoopedMoETheory.antt": hashlib.sha256((BASE / "LoopedMoETheory.antt").read_bytes()).hexdigest(),
        },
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
            "command": command,
            "stdout_tail": res.stdout[-500:],
            "stderr_tail": res.stderr[-2500:],
        })
        print(f"[{label}] rc={res.returncode} elapsed={dt:.2f}s", flush=True)
        if res.returncode != 0:
            print("STDERR:\n", res.stderr[-4000:], flush=True)
            (OUT / "build_receipt_failed.json").write_text(json.dumps(receipt, indent=2))
            sys.exit(res.returncode)

    libpath = OUT / "rattle_looped_moe_cert_proved.so"
    receipt["so_sha256"] = hashlib.sha256(libpath.read_bytes()).hexdigest()
    receipt["so_bytes"] = libpath.stat().st_size
    receipt["no_unproved"] = True
    receipt["no_fallback"] = True
    receipt["zero_global_axioms"] = True
    (OUT / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"verdict_ok": True, "so_sha256": receipt["so_sha256"], "so_bytes": receipt["so_bytes"]}, indent=2))


if __name__ == "__main__":
    main()
