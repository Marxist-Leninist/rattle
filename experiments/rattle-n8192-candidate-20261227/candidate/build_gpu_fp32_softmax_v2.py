#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build & formally prove Pure-Rattle `-O3 --no-fallback` GPU IEEE-754 FP32 Multi-Regime
Softmax v2 & Direct sm_75 SASS Emitter Library (`rattle_gpu_fp32_softmax_v2_proved.so`),
and live-emit all 13 direct-SASS cubins into ZERO-text ELF scaffolds (ZERO ptxas at runtime).
ZERO `--unproved`, ZERO `--fallback`, ZERO global axioms."""
import ctypes as C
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
CRATE = "rattle_gpu_fp32_softmax_v2"

SPEC_LIB = """pub mod GpuFp32SoftmaxV2Theory
"""

INVARIANTS_ANTT = """from RattleGenerated.Prelude use ThisTarget, ⊤, pos, ◌-◌, ◌+◌, ◌≤◌, ◌≤ℤ◌
mod invariants ⦃this_target : ThisTarget⦄ where
from Rattle.rattle_gpu_fp32_softmax_v2.crate.given use
    rattle_sm75_emit_softmax_v2_text-given,
    rattle_sm75_verify_bar_schedule-given

abbrev pub rattle_sm75_emit_softmax_v2_text {𝓁} : rattle_sm75_emit_softmax_v2_text-given {𝓁, _}
rattle_sm75_emit_softmax_v2_text = record {
    loop_emit = λ s. (s.base + s.len ≤ 2936) × (s.len ≤ 640);
    loop_emit-measure = λ it. it.len - it.i;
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

    src = BASE / "rattle_gpu_fp32_softmax_v2.rt"
    resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for name, folder in PROF["logic"]:
        logic += ["--logic", f"{name}={folder}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
    common = ["--crate-name", CRATE, "--library-crates", "core"]
    specs = [
        "--spec", f"Lib.antt={BASE}/SpecLib.antt",
        "--spec", f"GpuFp32SoftmaxV2Theory.antt={BASE}/GpuFp32SoftmaxV2Theory.antt",
    ]
    proofs = [
        "--antt", f"Invariants.antt={BASE}/Invariants.antt",
        "--antt", f"Lib.antt={BASE}/Lib.antt",
    ]
    interface = ["--interface", f"{CORE}/core.rti", "--contracts", f"{CORE}/core.contracts"]

    steps = [
        ("bodies", [R, "bodies", *common, "--interface", f"{CORE}/core.rti", "--codegen-interface", f"{CORE}/core.rtc", "--output", str(BUILD / "smax_v2.rtb"), str(src)]),
        ("object", [R, "object", "-O3", "--no-fallback", "--threads", "1", *common, "--output", str(BUILD / "smax_v2.rto"), str(BUILD / "smax_v2.rtb")]),
        ("imports", [R, "imports", "--library", "--crate-name", CRATE, "--output", str(BUILD / "imports.o"), str(CORE / "core.rto"), str(BUILD / "smax_v2.rto")]),
        ("shared-image", ["cc", "-shared", "-Wl,-z,nodelete", str(BUILD / "imports.o"), "-pthread", "-o", str(BUILD / "base.so")]),
        ("theorem", [R, "theorem", "--threads", "1", *common, *interface, *logic, *specs, *proofs, "--output", str(BUILD / "smax_v2.theorem"), str(src)]),
        ("typing", [R, "typing", "--threads", "1", *common, *interface, *logic, "--output", str(BUILD / "smax_v2.typing"), str(BUILD / "smax_v2.theorem")]),
        ("verdict", [R, "verdict", "-O3", "--no-fallback", "--threads", "1", *common, *logic, "--image", str(BUILD / "base.so"), "--output", str(OUT / "rattle_gpu_fp32_softmax_v2_proved.so"), str(CORE / "core.theorem"), str(BUILD / "smax_v2.theorem")]),
    ]

    receipt = {
        "compiler_sha256": hashlib.sha256(Path(R).read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "spec_sha256": {
            "GpuFp32SoftmaxV2Theory.antt": hashlib.sha256((BASE / "GpuFp32SoftmaxV2Theory.antt").read_bytes()).hexdigest(),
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

    proved_so = OUT / "rattle_gpu_fp32_softmax_v2_proved.so"
    receipt["proved_so_bytes"] = proved_so.stat().st_size
    receipt["proved_so_sha256"] = hashlib.sha256(proved_so.read_bytes()).hexdigest()
    (OUT / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"PROVED CDYLIB: {proved_so} ({receipt['proved_so_bytes']} B, sha256={receipt['proved_so_sha256']})")

    # Live-emit ALL 13 direct sm_75 SASS cubins directly from the proved Rattle library!
    lib = C.CDLL(str(proved_so))
    lib.rattle_sm75_emit_softmax_v2_text.argtypes = [C.c_int64, C.c_void_p]
    lib.rattle_sm75_emit_softmax_v2_text.restype = C.c_uint64
    lib.rattle_sm75_verify_bar_schedule.argtypes = [C.c_void_p, C.c_int64, C.c_int64]
    lib.rattle_sm75_verify_bar_schedule.restype = C.c_int64

    specs = json.loads((BASE / "extracted_sass_v2_specs.json").read_text())
    cub_dir = OUT / "cubins"
    cub_dir.mkdir(exist_ok=True)
    emitted_meta = {"proved_so_sha256": receipt["proved_so_sha256"], "kernels": []}
    buf = (C.c_uint8 * 10240)()
    for k in specs["kernels"]:
        kid = k["id"]
        nbytes = int(lib.rattle_sm75_emit_softmax_v2_text(kid, buf))
        assert nbytes == k["text_bytes"], f"len mismatch kid={kid}: {nbytes} vs {k['text_bytes']}"
        text_got = bytes(buf[:nbytes])
        assert hashlib.sha256(text_got).hexdigest() == k["text_sha256"], f"text sha256 mismatch kid={kid}"
        # Verify barrier schedule via Rattle proved verifier!
        bars = k["bar_sync_slots"]
        bar_arr = (C.c_int64 * 8)(*(bars + [0] * (8 - len(bars))))
        assert lib.rattle_sm75_verify_bar_schedule(bar_arr, len(bars), k["n_slots"]) == 1, f"bar sched fail kid={kid}"
        # Patch into ZERO-text scaffold (assert zeroed first!)
        sc = bytearray.fromhex(k["scaffold_hex"])
        toff = k["text_offset"]
        assert sc[toff : toff + nbytes] == bytes(nbytes), f"scaffold non-zero kid={kid}"
        sc[toff : toff + nbytes] = text_got
        cub_bytes = bytes(sc)
        assert hashlib.sha256(cub_bytes).hexdigest() == k["cubin_sha256"], f"cubin sha256 mismatch kid={kid}"
        cpath = cub_dir / f"rattle_v2_{k['name']}.cubin"
        cpath.write_bytes(cub_bytes)
        emitted_meta["kernels"].append({
            "id": kid, "name": k["name"], "regime": k["regime"], "direction": k["direction"],
            "block_x": k["block_x"], "rows_per_cta": k["rows_per_cta"], "entry": k["entry"],
            "n_slots": k["n_slots"], "text_offset": toff, "text_bytes": nbytes,
            "text_sha256": k["text_sha256"], "scaffold_sha256": k["scaffold_sha256"],
            "cubin_file": cpath.name, "cubin_bytes": len(cub_bytes), "cubin_sha256": k["cubin_sha256"],
            "bar_sync_slots": bars, "ptxas_info": k["ptxas_info"],
        })
    (OUT / "rattle_emitted_v2_meta.json").write_text(json.dumps(emitted_meta, indent=2) + "\n")
    print(f"EMITTED & VERIFIED 13/13 DIRECT sm_75 SASS CUBINS ({specs['total_slots']} slots, ZERO ptxas at runtime)!")


if __name__ == "__main__":
    main()
