#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build & formally prove Pure-Rattle `-O3 --no-fallback` Turing sm_75 Hardware
Execution Datapath & Microarchitecture library (`rattle_sm75_datapath_proved.so`).
ZERO `--unproved`, ZERO `--fallback`, ZERO global axioms."""
import hashlib
import json
import os
import resource
import subprocess
import time
from pathlib import Path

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
CRATE = "rattle_sm75_datapath"

SPEC_LIB = """pub mod GpuSm75DatapathTheory
"""

INVARIANTS_ANTT = """from RattleGenerated.Prelude use ThisTarget, ⊤, ◌-◌, ◌+◌, ◌*◌, ◌≤◌, ◌<◌
mod invariants ⦃this_target : ThisTarget⦄ where
from Rattle.rattle_sm75_datapath.crate.given use
    rattle_sm75_smem_bank_conflicts-given,
    rattle_sm75_verify_pipeline_hazards-given

abbrev pub rattle_sm75_smem_bank_conflicts {𝓁} : rattle_sm75_smem_bank_conflicts-given {𝓁, _}
rattle_sm75_smem_bank_conflicts = record {
    loop_outer = λ s. s.max_deg ≤ 32;
    loop_outer-measure = λ it. 32 - it.lane;
    loop_inner = λ s. (s.max_deg ≤ 32) × (s.deg ≤ 32);
    loop_inner-measure = λ it. 32 - it.j;
    loop_dedup = λ s. (s.max_deg ≤ 32) × (s.deg ≤ 32);
    loop_dedup-measure = λ it. it.j - it.k;
}

abbrev pub rattle_sm75_verify_pipeline_hazards {𝓁} : rattle_sm75_verify_pipeline_hazards-given {𝓁, _}
rattle_sm75_verify_pipeline_hazards = record {
    loop_zero = λ s. s.n_insns ≤ 256;
    loop_zero-measure = λ it. 255 - it.rz;
    loop_insns = λ s. s.n_insns ≤ 256;
    loop_insns-measure = λ it. it.n_insns - it.i;
    loop_drain = λ s. (s.n_insns ≤ 256) × (s.i < s.n_insns);
    loop_drain-measure = λ it. 255 - it.r;
    loop_wchk = λ s. (s.n_insns ≤ 256) × (s.i < s.n_insns) × (s.n_regs ≤ 4);
    loop_wchk-measure = λ it. it.n_regs - it.w;
    loop_wset = λ s. (s.n_insns ≤ 256) × (s.i < s.n_insns) × (s.n_regs ≤ 4);
    loop_wset-measure = λ it. it.n_regs - it.w2;
}
"""

LIB_ANTT = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where
from native.List use lengths

pub from native.List use lengths as default_tactic
"""


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_step(label: str, cmd: list[str], receipt_steps: list[dict]) -> subprocess.CompletedProcess:
    t0 = time.perf_counter()
    env = dict(os.environ)
    env.setdefault("RAYON_NUM_THREADS", "2")
    proc = subprocess.run(cmd, cwd=BASE, env=env, capture_output=True, text=True)
    dt = round(time.perf_counter() - t0, 3)
    print(f"[{label}] rc={proc.returncode} ({dt}s)", flush=True)
    if proc.returncode != 0:
        if proc.stdout:
            print("STDOUT:\n" + proc.stdout[-2500:])
        if proc.stderr:
            print("STDERR:\n" + proc.stderr[-2500:])
        raise RuntimeError(f"Stage {label} failed with rc={proc.returncode}")
    receipt_steps.append({
        "stage": label,
        "returncode": proc.returncode,
        "elapsed_s": dt,
        "stdout_tail": proc.stdout[-500:],
        "stderr_tail": proc.stderr[-1500:],
    })
    return proc


def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    (BASE / "SpecLib.antt").write_text(SPEC_LIB)
    (BASE / "Invariants.antt").write_text(INVARIANTS_ANTT)
    (BASE / "Lib.antt").write_text(LIB_ANTT)

    src = BASE / "rattle_sm75_datapath.rt"
    spec_theory = BASE / "GpuSm75DatapathTheory.antt"
    assert src.exists() and spec_theory.exists()

    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for name, folder in PROF["logic"]:
        logic += ["--logic", f"{name}={folder}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]

    common = ["--crate-name", CRATE, "--library-crates", "core"]
    interface = ["--interface", str(CORE / "core.rti")]
    contracts = ["--contracts", str(CORE / "core.contracts")]
    specs = ["--spec", f"Lib.antt={BASE/'SpecLib.antt'}", "--spec", f"GpuSm75DatapathTheory.antt={spec_theory}"]
    proofs = ["--antt", f"Invariants.antt={BASE/'Invariants.antt'}", "--antt", f"Lib.antt={BASE/'Lib.antt'}"]

    rtb = BUILD / f"{CRATE}.rtb"
    rto = BUILD / f"{CRATE}.rto"
    obj = BUILD / f"{CRATE}.o"
    base_so = BUILD / f"{CRATE}_base.so"
    thm = BUILD / f"{CRATE}.theorem"
    proved_so = OUT / f"{CRATE}_proved.so"

    steps = []
    run_step("bodies", [R, "bodies", *common, *interface, "--codegen-interface", str(CORE / "core.rtc"), "--output", str(rtb), str(src)], steps)
    run_step("object", [R, "object", "-O3", "--no-fallback", *common, "--output", str(rto), str(rtb)], steps)
    run_step("imports", [R, "imports", "--library", "--crate-name", CRATE, "--output", str(obj), str(CORE / "core.rto"), str(rto)], steps)
    run_step("shared-image", ["cc", "-shared", "-Wl,-z,nodelete", str(obj), "-pthread", "-o", str(base_so)], steps)
    run_step("theorem", [R, "theorem", "--threads", "2", *common, *interface, *contracts, *logic, *specs, *proofs, "--output", str(thm), str(src)], steps)
    run_step("typing", [R, "typing", "--threads", "2", *common, *interface, *contracts, *logic, "--output", str(BUILD / f"{CRATE}.typing"), str(thm)], steps)
    run_step("verdict", [R, "verdict", "-O3", "--no-fallback", "--threads", "2", *common, *logic, "--image", str(base_so), "--output", str(proved_so), str(CORE / "core.theorem"), str(thm)], steps)

    receipt = {
        "schema": "rattle-gpu-sm75-datapath-build-v1",
        "compiler_sha256": sha256_file(Path(R)),
        "source_sha256": sha256_file(src),
        "spec_sha256": {"GpuSm75DatapathTheory.antt": sha256_file(spec_theory)},
        "zero_unproved": True,
        "zero_fallback": True,
        "zero_global_axioms": True,
        "steps": steps,
        "proved_so_bytes": proved_so.stat().st_size,
        "proved_so_sha256": sha256_file(proved_so),
    }
    (OUT / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"BUILD PASS: {proved_so} ({proved_so.stat().st_size} B, sha256={receipt['proved_so_sha256'][:16]}...)")


if __name__ == "__main__":
    main()
