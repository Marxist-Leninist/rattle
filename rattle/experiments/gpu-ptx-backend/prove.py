#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run Rattle theorem + typing verification on src/verify.rt and reject deliberate mutants."""
from pathlib import Path
import hashlib, importlib.util, json, os, subprocess, sys, tempfile

sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
(here / "out").mkdir(parents=True, exist_ok=True)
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

def run_check(src_file: Path, antt_file: Path, expect_ok: bool) -> dict:
    with tempfile.TemporaryDirectory(dir=here) as temp:
        w = Path(temp)
        logic = proof_tools.make_logic(sg / "rattle-lifecycle-proof-20261219/source", w)
        common = [
            "--crate-name", "gpu_ptx_verify",
            "--library-crates", "core",
            "--threads", "2",
            "--checked-logic", str(base / "checked_logic"),
            "--interface", str(deps / "core.rti"),
            "--codegen-interface", str(deps / "core.rtc"),
            "--contracts", str(deps / "core.contracts"),
            *logic,
        ]
        thm = w / "verify.theorem"
        typ = w / "verify.typing"
        r1 = subprocess.run(
            [str(compiler), "theorem", *common, "--output", str(thm), "--antt", "Lib.antt=" + str(antt_file), str(src_file)],
            cwd=w, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120,
        )
        if not expect_ok:
            return {"theorem_rc": r1.returncode, "output": r1.stdout[:800]}
        if r1.returncode != 0:
            raise RuntimeError(f"theorem failed (rc={r1.returncode}):\n{r1.stdout}")
        r2 = subprocess.run(
            [str(compiler), "typing", *common, "--output", str(typ), str(thm)],
            cwd=w, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120,
        )
        if r2.returncode != 0:
            raise RuntimeError(f"typing failed (rc={r2.returncode}):\n{r2.stdout}")
        return {
            "theorem_rc": r1.returncode,
            "typing_rc": r2.returncode,
            "theorem_sha256": sha256(thm),
            "typing_sha256": sha256(typ),
            "source_sha256": sha256(src_file),
            "proof_sha256": sha256(antt_file),
        }

src_text = (here / "src/verify.rt").read_text()
pos = run_check(here / "src/verify.rt", here / "proofs/Lib.antt", expect_ok=True)
print("POSITIVE PASS:", json.dumps(pos, indent=2), flush=True)

mutants = [
    ("grid_blocks_off_by_one", "((n - 1) / block_dim) + 1", "(n - 1) / block_dim"),
    ("tq1_0_byte_offset_qs_hi", "32 + ((r - 160) % 16)", "32 + ((r - 160) % 32)"),
    ("tq1_0_trit_u8_shift", "\n    (q * 3) / 256", "\n    (q * 3) / 128"),
    ("tq1_0_lane_b3_qh_base", "48 + ((lane - 16) % 4)", "47 + ((lane - 16) % 4)"),
    ("hadamard_block_zero", "\n    block_size == 1 ||", "\n    block_size == 0 || block_size == 1 ||"),
    ("hadamard_block_six", "\n    block_size == 1 ||", "\n    block_size == 6 || block_size == 1 ||"),
    ("gpu_width_512", "\n    // Same finite predicate as the uniform early-return launch guard in the emitter.\n    block_size == 1 ||", "\n    block_size == 512 || block_size == 1 ||"),
    ("warp_shfl_delta_wide", "delta == 16", "delta == 16 || delta == 32"),
]

results = []
for name, old, new in mutants:
    m_src = src_text.replace(old, new, 1)
    assert m_src != src_text, f"mutant {name} did not change source"
    m_file = here / "out" / f"verify_mutant_{name}.rt"
    m_file.write_text(m_src)
    neg = run_check(m_file, here / "proofs/Lib.antt", expect_ok=False)
    if neg["theorem_rc"] == 0:
        raise RuntimeError(f"Mutant {name} unexpectedly passed theorem check!")
    first_line = neg["output"].strip().splitlines()[0] if neg["output"].strip() else ""
    print(f"MUTANT REJECTED [{name}] (rc={neg['theorem_rc']}): {first_line}", flush=True)
    results.append({"mutant": name, "theorem_rc": neg["theorem_rc"]})

print(f"ALL {len(results)} MUTANTS REJECTED.", flush=True)
