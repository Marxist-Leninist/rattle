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
            "--crate-name", "backward_compute_opt_verify",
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
    ("skip_active_expert", "routed_tokens > 0", "routed_tokens > 1"),
    ("drop_layer_from_conservation", "total_layers - stored", "if total_layers > stored { total_layers - stored - 1 } else { 0 }"),
    ("exceed_memory_reserve", "total - reserve_bytes", "total"),
    ("break_token_conservation", "full * micro_tokens + rem == target_tokens && rem < micro_tokens", "full * micro_tokens == target_tokens"),
    ("invert_checkpoint_monotonicity", "s_lo <= s_hi && r_hi <= r_lo", "s_lo > s_hi && r_hi > r_lo"),
    ("zero_expert_claims_one_token_zero_grad", "routed_tokens == 0", "routed_tokens <= 1"),
    ("understate_step_time_fixed", "{\n    fixed_ns + tokens * per_tok_ns\n}", "{\n    tokens * per_tok_ns\n}"),
]

results = []
for name, old, new in mutants:
    if old not in src_text:
        raise RuntimeError(f"mutant anchor not found: {name}: {old!r}")
    mut_src = src_text.replace(old, new, 1)
    with tempfile.NamedTemporaryFile("w", suffix=".rt", dir=here, delete=False) as tf:
        tf.write(mut_src)
        mut_path = Path(tf.name)
    try:
        res = run_check(mut_path, here / "proofs/Lib.antt", expect_ok=False)
    finally:
        mut_path.unlink(missing_ok=True)
    ok = res["theorem_rc"] != 0
    print(f"MUTANT {name}: rc={res['theorem_rc']} rejected={ok}", flush=True)
    results.append({"name": name, "theorem_rc": res["theorem_rc"], "rejected": ok})
    if not ok:
        raise RuntimeError(f"MUTANT WAS NOT REJECTED: {name}")

receipt = {
    "positive": pos,
    "mutants_tested": len(results),
    "mutants_rejected": sum(1 for r in results if r["rejected"]),
    "mutants": results,
}
out_file = here / "out/proof_receipt.json"
out_file.write_text(json.dumps(receipt, indent=2) + "\n")
print("RECEIPT WRITTEN:", out_file)
