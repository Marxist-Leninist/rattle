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
            "--crate-name", "self_calibrating_selector_verify",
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
            cwd=w, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180,
        )
        if not expect_ok:
            return {"theorem_rc": r1.returncode, "output": r1.stdout[:800]}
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
            "source_sha256": sha256(src_file),
            "proof_sha256": sha256(antt_file),
        }


src_text = (here / "src/verify.rt").read_text()
pos = run_check(here / "src/verify.rt", here / "proofs/Lib.antt", expect_ok=True)
print("POSITIVE PASS:", json.dumps(pos, indent=2), flush=True)

mutants = [
    (
        "select_incorrect_faster_candidate",
        "if correct == 1 && peak_ram_kib <= ram_budget_kib && peak_vram_kib <= vram_budget_kib {",
        "if peak_ram_kib <= ram_budget_kib && peak_vram_kib <= vram_budget_kib {",
    ),
    (
        "select_over_budget_ram_candidate",
        "if correct == 1 && peak_ram_kib <= ram_budget_kib && peak_vram_kib <= vram_budget_kib {",
        "if correct == 1 && peak_vram_kib <= vram_budget_kib {",
    ),
    (
        "select_over_budget_vram_candidate",
        "if correct == 1 && peak_ram_kib <= ram_budget_kib && peak_vram_kib <= vram_budget_kib {",
        "if correct == 1 && peak_ram_kib <= ram_budget_kib {",
    ),
    (
        "skip_recal_on_hw_fingerprint_change",
        "    if hw_fingerprint_changed(\n        old_ram_kib, old_vram_kib, old_disk_score,\n        new_ram_kib, new_vram_kib, new_disk_score,\n    ) == 1\n        || workload_shape_drifted(",
        "    if workload_shape_drifted(",
    ),
    (
        "drop_storage_bound_branch",
        "    if storage_wait_us >= compute_us && storage_wait_us >= mem_bw_us {\n        3\n    } else if mem_bw_us >= compute_us {",
        "    if mem_bw_us >= compute_us {",
    ),
    (
        "hardcode_8gib_ram_cap",
        "    if total_ram_kib > os_reserve_kib {\n        total_ram_kib - os_reserve_kib\n    } else {",
        "    if total_ram_kib > os_reserve_kib {\n        if total_ram_kib - os_reserve_kib > 8388608 { 8388608 } else { total_ram_kib - os_reserve_kib }\n    } else {",
    ),
]

mutant_results = []
all_rejected = True
for name, old, new in mutants:
    if old not in src_text:
        raise RuntimeError(f"mutant anchor missing for {name}")
    mutated = src_text.replace(old, new, 1)
    with tempfile.NamedTemporaryFile("w", suffix=".rt", dir=here, delete=False) as tf:
        tf.write(mutated)
        mp = Path(tf.name)
    try:
        res = run_check(mp, here / "proofs/Lib.antt", expect_ok=False)
    finally:
        mp.unlink(missing_ok=True)
    rejected = res["theorem_rc"] != 0
    if not rejected:
        all_rejected = False
    print(f"MUTANT {name}: rc={res['theorem_rc']} rejected={rejected}", flush=True)
    mutant_results.append({"name": name, "theorem_rc": res["theorem_rc"], "rejected": rejected})

receipt = {
    "positive": pos,
    "mutants": mutant_results,
    "mutants_rejected": sum(1 for m in mutant_results if m["rejected"]),
    "mutants_total": len(mutant_results),
    "all_rejected": all_rejected,
}
(here / "out/proof_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
if not all_rejected:
    raise SystemExit(1)
print(f"ALL {len(mutant_results)}/{len(mutant_results)} MUTANTS REJECTED", flush=True)
