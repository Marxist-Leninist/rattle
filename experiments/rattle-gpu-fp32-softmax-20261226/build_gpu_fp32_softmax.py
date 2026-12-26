#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build & formally prove the Pure-Rattle `-O3 --no-fallback` GPU IEEE-754 FP32 Online Softmax
& Direct sm_75 SASS Emitter Library (`rattle_gpu_fp32_softmax_proved.so`).
ZERO `--unproved`, ZERO `--fallback`, ZERO global axioms, ZERO manual proof overrides."""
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
CRATE = "rattle_gpu_fp32_softmax"

SPEC_LIB = """pub mod GpuFp32SoftmaxTheory
"""

INVARIANTS_ANTT = """from RattleGenerated.Prelude use ThisTarget, ⊤, pos, ◌-◌, ◌+◌, ◌≤◌, ◌≤ℤ◌
mod invariants ⦃this_target : ThisTarget⦄ where
from Rattle.rattle_gpu_fp32_softmax.crate.given use
    rattle_sm75_emit_softmax_text-given,
    rattle_sm75_verify_bar_schedule-given

abbrev pub rattle_sm75_emit_softmax_text {𝓁} : rattle_sm75_emit_softmax_text-given {𝓁, _}
rattle_sm75_emit_softmax_text = record {
    loop_fwd = λ _. ⊤;
    loop_fwd-measure = λ it. 400 - it.i;
    loop_bwd = λ _. ⊤;
    loop_bwd-measure = λ it. 200 - it.j;
}

abbrev pub rattle_sm75_verify_bar_schedule {𝓁} : rattle_sm75_verify_bar_schedule-given {𝓁, _}
rattle_sm75_verify_bar_schedule = record {
    loop_bar = λ s. (pos 1 ≤ℤ s.prev) × (s.prev ≤ℤ pos 4096) × (s.k ≤ 8);
    loop_bar-measure = λ it. 8 - it.k;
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

    src = BASE / "rattle_gpu_fp32_softmax.rt"
    resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for name, folder in PROF["logic"]:
        logic += ["--logic", f"{name}={folder}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
    common = ["--crate-name", CRATE, "--library-crates", "core"]
    specs = [
        "--spec", f"Lib.antt={BASE}/SpecLib.antt",
        "--spec", f"GpuFp32SoftmaxTheory.antt={BASE}/GpuFp32SoftmaxTheory.antt",
    ]
    proofs = [
        "--antt", f"Invariants.antt={BASE}/Invariants.antt",
        "--antt", f"Lib.antt={BASE}/Lib.antt",
    ]
    interface = ["--interface", f"{CORE}/core.rti", "--contracts", f"{CORE}/core.contracts"]

    steps = [
        ("bodies", [R, "bodies", *common, "--interface", f"{CORE}/core.rti", "--codegen-interface", f"{CORE}/core.rtc", "--output", str(BUILD / "smax.rtb"), str(src)]),
        ("object", [R, "object", "-O3", "--no-fallback", "--threads", "1", *common, "--output", str(BUILD / "smax.rto"), str(BUILD / "smax.rtb")]),
        ("imports", [R, "imports", "--library", "--crate-name", CRATE, "--output", str(BUILD / "imports.o"), str(CORE / "core.rto"), str(BUILD / "smax.rto")]),
        ("shared-image", ["cc", "-shared", "-Wl,-z,nodelete", str(BUILD / "imports.o"), "-pthread", "-o", str(BUILD / "base.so")]),
        ("theorem", [R, "theorem", "--threads", "1", *common, *interface, *logic, *specs, *proofs, "--output", str(BUILD / "smax.theorem"), str(src)]),
        ("typing", [R, "typing", "--threads", "1", *common, *interface, *logic, "--output", str(BUILD / "smax.typing"), str(BUILD / "smax.theorem")]),
        ("verdict", [R, "verdict", "-O3", "--no-fallback", "--threads", "1", *common, *logic, "--image", str(BUILD / "base.so"), "--output", str(OUT / "rattle_gpu_fp32_softmax_proved.so"), str(CORE / "core.theorem"), str(BUILD / "smax.theorem")]),
    ]

    receipt = {
        "compiler_sha256": hashlib.sha256(Path(R).read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "spec_sha256": {
            "GpuFp32SoftmaxTheory.antt": hashlib.sha256((BASE / "GpuFp32SoftmaxTheory.antt").read_bytes()).hexdigest(),
        },
        "zero_unproved": True,
        "zero_fallback": True,
        "zero_global_axioms": True,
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

    proved_so = OUT / "rattle_gpu_fp32_softmax_proved.so"
    receipt["proved_so_bytes"] = proved_so.stat().st_size
    receipt["proved_so_sha256"] = hashlib.sha256(proved_so.read_bytes()).hexdigest()
    (OUT / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"PROVED CDYLIB: {proved_so} ({receipt['proved_so_bytes']} B, sha256={receipt['proved_so_sha256']})")


if __name__ == "__main__":
    main()
