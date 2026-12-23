#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check formal PTX/SIMT GPU execution proofs in Rattle (theorem + typing) and reject 3 mutants."""
from pathlib import Path
import hashlib, importlib.util, json, os, subprocess, sys, tempfile

sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
sg = Path(os.environ.get("RATTLE_HOME", "/opt/sg-private"))
compiler = sg / "rattle-toolchain-20261219/compiler"
base = Path(os.environ.get("RATTLE_CORE_CACHE", "/run/sg-rattle-lifecycle-proof-20261219"))
deps = base / "core"
spec = importlib.util.spec_from_file_location(
    "rattle_proof_tools",
    sg / "rattle-process/rattle/library/child_process/verification/rattle_lifecycle/verify.py",
)
proof_tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof_tools)

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run_check(spec_file: Path, proof_lib: Path, proof_ref: Path, src_file: Path, expect_ok: bool) -> dict:
    with tempfile.TemporaryDirectory(dir=here) as temp:
        w = Path(temp)
        logic = proof_tools.make_logic(sg / "rattle-lifecycle-proof-20261219/source", w)
        common = [
            "--crate-name", "gpu_exec_proof",
            "--library-crates", "core",
            "--threads", "1",
            "--checked-logic", str(base / "checked_logic"),
            "--interface", str(deps / "core.rti"),
            "--codegen-interface", str(deps / "core.rtc"),
            "--contracts", str(deps / "core.contracts"),
            *logic,
        ]
        thm = w / "gpu_exec_proof.theorem"
        typ = w / "gpu_exec_proof.typing"
        r1 = subprocess.run(
            [
                str(compiler), "theorem", *common,
                "--output", str(thm),
                "--spec", "Lib.antt=" + str(spec_file),
                "--antt", "Lib.antt=" + str(proof_lib),
                "--antt", "GpuRefinement.antt=" + str(proof_ref),
                str(src_file),
            ],
            cwd=w, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180,
        )
        if not expect_ok:
            return {"theorem_rc": r1.returncode, "output": r1.stdout[:600]}
        if r1.returncode != 0:
            raise RuntimeError(f"theorem failed (rc={r1.returncode}):\n{r1.stdout}")
        r2 = subprocess.run(
            [str(compiler), "typing", *common, "--output", str(typ), str(thm)],
            cwd=w, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180,
        )
        if r2.returncode != 0:
            raise RuntimeError(f"typing failed (rc={r2.returncode}):\n{r2.stdout}")
        return {
            "theorem_rc": r1.returncode,
            "typing_rc": r2.returncode,
            "theorem_sha256": sha256(thm),
            "typing_sha256": sha256(typ),
            "spec_sha256": sha256(spec_file),
            "refinement_sha256": sha256(proof_ref),
            "source_sha256": sha256(src_file),
        }

pos = run_check(
    here / "specs/Lib.antt",
    here / "proofs/Lib.antt",
    here / "proofs/GpuRefinement.antt",
    here / "src/lib.rt",
    expect_ok=True,
)
print("POSITIVE PASS:", json.dumps(pos, indent=2), flush=True)

spec_orig = (here / "specs/Lib.antt").read_text()

# Mutant 1: remove barrier epoch increment (simulate missing bar.sync release)
m1_spec = here / "out/mutant1_no_barrier.antt"
m1_spec.write_text(spec_orig.replace("epoch = sm.epoch + 1;", "epoch = sm.epoch;"))
assert m1_spec.read_text() != spec_orig
r_m1 = run_check(m1_spec, here / "proofs/Lib.antt", here / "proofs/GpuRefinement.antt", here / "src/lib.rt", expect_ok=False)
assert r_m1["theorem_rc"] != 0, "Mutant 1 (missing barrier) unexpectedly passed!"
print("MUTANT 1 (missing bar.sync) REJECTED rc=%d: %s" % (r_m1["theorem_rc"], r_m1["output"].strip().splitlines()[0]), flush=True)

# Mutant 2: shared-memory write-write race (all 4 warps write offset 0 via MulImm 4 3 0)
m2_spec = here / "out/mutant2_shared_race.antt"
m2_spec.write_text(spec_orig.replace("PtxInst.MulImm 4 3 4,", "PtxInst.MulImm 4 3 0,"))
assert m2_spec.read_text() != spec_orig
r_m2 = run_check(m2_spec, here / "proofs/Lib.antt", here / "proofs/GpuRefinement.antt", here / "src/lib.rt", expect_ok=False)
assert r_m2["theorem_rc"] != 0, "Mutant 2 (shared write-write race) unexpectedly passed!"
print("MUTANT 2 (shared write-write race) REJECTED rc=%d: %s" % (r_m2["theorem_rc"], r_m2["output"].strip().splitlines()[0]), flush=True)

# Mutant 3: drop warp-shuffle stage delta=4 in warp_reduce_32
m3_spec = here / "out/mutant3_bad_shfl.antt"
m3_spec.write_text(spec_orig.replace("shfl_down_step 4 (", "("))
assert m3_spec.read_text() != spec_orig
r_m3 = run_check(m3_spec, here / "proofs/Lib.antt", here / "proofs/GpuRefinement.antt", here / "src/lib.rt", expect_ok=False)
assert r_m3["theorem_rc"] != 0, "Mutant 3 (dropped shfl stage) unexpectedly passed!"
print("MUTANT 3 (dropped shfl.sync stage) REJECTED rc=%d: %s" % (r_m3["theorem_rc"], r_m3["output"].strip().splitlines()[0]), flush=True)
