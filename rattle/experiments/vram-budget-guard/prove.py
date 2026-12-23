#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run native Rattle theorem + typing verification on src/verify.rt and reject negative mutants."""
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
            "--crate-name", "vram_budget_guard_verify",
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
    ("weaken_headroom_drop_reserve", "\n    used_mib + reserve_mib <= free_mib", "\n    used_mib <= free_mib"),
    ("weaken_min_reserve_to_27", "&& reserve_mib >= 384", "&& reserve_mib >= 27"),
    ("weaken_layer_bound_off_by_one", "&& gpu_layers <= total_layers", "&& gpu_layers <= total_layers + 1"),
    ("weaken_parallel_slots_allow_zero", "&& parallel_slots >= 1", "&& parallel_slots >= 0"),
    ("weaken_safe_layers_off_by_one", "let fit = avail / layer_mib;", "let fit = (avail / layer_mib) + 1;"),
    ("invert_monotone_check", "lo <= hi", "hi <= lo"),
    ("weaken_free_within_total", "\n    free_mib <= total_vram_mib", "\n    free_mib <= total_vram_mib + 1"),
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
    results.append({"mutant": name, "theorem_rc": neg["theorem_rc"], "reason": first_line})

(here / "out" / "proof_receipt.json").write_text(json.dumps({"positive": pos, "mutants": results}, indent=2) + "\n")
print(f"ALL {len(results)} MUTANTS REJECTED.", flush=True)
