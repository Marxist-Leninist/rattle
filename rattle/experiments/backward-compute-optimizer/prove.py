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
            "--crate-name", "backward_compute_optimizer_verify",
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
    ("drop_dw_flops_factor2", "2 * m * n * k\n}", "m * n * k\n}"),
    ("under_shift_fp16_exp", "max_exp_biased - target_exp_biased", "max_exp_biased - target_exp_biased - 1"),
    ("weaken_fp16_safe_bound", "max_exp_biased <= shift + fp16_max_biased", "max_exp_biased <= shift + fp16_max_biased + 1"),
    ("weaken_unscale_finite_bound", "shift_a + shift_b <= 126", "shift_a + shift_b <= 127"),
    ("allow_nonfinite_tc_mode", "if finite_ok == 0 || tc_enabled == 0 || has_tensor_cores == 0 {", "if tc_enabled == 0 || has_tensor_cores == 0 {"),
    ("allow_non_tc_tu116", "if finite_ok == 0 || tc_enabled == 0 || has_tensor_cores == 0 {", "if finite_ok == 0 || tc_enabled == 0 {"),
    ("allow_pre_turing_sm70", "if sm_major < 7 || (sm_major == 7 && sm_minor < 5) {", "if sm_major < 7 {"),
    ("drop_dw_8align_check", "if (m % 8) != 0 || (n % 8) != 0 || (k % 8) != 0 {", "if (m % 8) != 0 || (n % 8) != 0 {"),
    ("drop_dw_workspace_reserve", "stage_bytes + accum_bytes + reserve_bytes <= vram_free_bytes", "stage_bytes + accum_bytes <= vram_free_bytes"),
    ("drop_expert_chunk_ceil", "((total_tokens - 1) / chunk) + 1", "total_tokens / chunk"),
    ("invert_expert_chunk_monotone", "expert_chunk_passes(total_tokens, chunk_hi) <= expert_chunk_passes(total_tokens, chunk_lo)", "expert_chunk_passes(total_tokens, chunk_lo) <= expert_chunk_passes(total_tokens, chunk_hi)"),
    ("miscount_accum_rmw_first_pass", "        (2 * passes - 1) * accum_bytes\n    }", "        2 * passes * accum_bytes\n    }"),
    ("drop_chunk_128_alignment", "if chunk < 128 || (chunk % 128) != 0 {", "if chunk < 128 {"),
    ("allow_excess_gpu_cache_slots", "if slots < 1 || slots > 8 {", "if slots < 1 || slots > 9 {"),
    ("drop_pair_reupload_cost", "    if cache_slots == 1 {\n        num_pairs * (2 * first_bytes + second_bytes)\n    }", "    if cache_slots == 1 {\n        num_pairs * (first_bytes + second_bytes)\n    }"),
    ("drop_906b_expert_pcie_savings", "        attn_layers * qkv_bytes + expert_count * up_bytes\n    }", "        attn_layers * qkv_bytes\n    }"),
    ("drop_ckpt_ram_reserve", "let usable = avail_ram_bytes - ram_reserve_bytes;", "let usable = avail_ram_bytes;"),
    ("drop_ckpt_disk_safety", "ram_ok && disk_ok", "ram_ok"),
    ("miscount_seg1_expert_recompute", "layers - segs\n}", "layers\n}"),
    ("miscount_lctx_mask_saved", "layers * windows * passes_per_step - 1", "layers * windows * passes_per_step"),
    ("bypass_composite_finite_gate", "dw_ok && chunk_ok && cache_ok && ckpt_ok && attn_ok && finite_ok", "dw_ok && chunk_ok && cache_ok && ckpt_ok && attn_ok"),
    ("corrupt_rmw_savings_off_by_one", "    old_rw - new_rw\n}", "    old_rw - new_rw + 1\n}"),
    ("weaken_ckpt_ram_maximality", "if fit <= total_boundaries { fit } else { total_boundaries }", "if fit <= total_boundaries { if fit > 0 { fit - 1 } else { 0 } } else { total_boundaries }"),
]

results = []
for name, old, new in mutants:
    if old not in src_text:
        raise RuntimeError(f"mutant anchor not found: {name}")
    if src_text.count(old) != 1:
        raise RuntimeError(f"mutant anchor not unique ({src_text.count(old)}): {name}")
    with tempfile.NamedTemporaryFile("w", suffix=".rt", dir=here, delete=False) as tf:
        tf.write(src_text.replace(old, new, 1))
        mpath = Path(tf.name)
    try:
        res = run_check(mpath, here / "proofs/Lib.antt", expect_ok=False)
    finally:
        mpath.unlink(missing_ok=True)
    ok_rejected = res["theorem_rc"] != 0
    results.append({"name": name, "rejected": ok_rejected, "theorem_rc": res["theorem_rc"]})
    print(f"MUTANT {name}: rejected={ok_rejected} rc={res['theorem_rc']}", flush=True)
    if not ok_rejected:
        raise RuntimeError(f"MUTANT NOT REJECTED: {name}")

report = {
    "positive": pos,
    "mutants_rejected": sum(1 for r in results if r["rejected"]),
    "mutants_total": len(results),
    "mutants": results,
}
(here / "out/proof_report.json").write_text(json.dumps(report, indent=2) + "\n")
print(f"ALL_PROOFS_AND_{len(results)}_MUTANTS_VERIFIED", flush=True)
