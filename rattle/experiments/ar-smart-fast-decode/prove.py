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
            "--crate-name", "ar_smart_fast_decode_verify",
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
        "rep_penalty_wrong_sign",
        "    let drop = (raw_score * eff_bps) / 10000;\n    raw_score - drop",
        "    let drop = (raw_score * eff_bps) / 10000;\n    raw_score + drop",
    ),
    (
        "ngram_blocks_last_fallback",
        "    streak_len >= max_repeat && valid_candidates >= 2",
        "    streak_len >= max_repeat && valid_candidates >= 1",
    ),
    (
        "align_drops_tail_tokens",
        "    full * k + tail",
        "    full * k",
    ),
    (
        "align_passes_misses_tail",
        "    if tail > 0 { full + 1 } else { full }",
        "    full",
    ),
    (
        "breakeven_allows_low_conf_spec",
        "    if planned_k >= 2\n        && conf_bps >= min_conf_bps\n        && draft_overhead_ns <= (planned_k - 1) * ar_pass_ns\n        && draft_bytes <= (planned_k - 1) * ar_bytes\n    {\n        planned_k\n    } else {\n        1\n    }",
        "    planned_k",
    ),
    (
        "breakeven_pays_overhead_on_fallback",
        "    if speculation_active {\n        (ar_pass_ns + draft_overhead_ns) / committed_k\n    } else {\n        ar_pass_ns\n    }",
        "    if speculation_active {\n        (ar_pass_ns + draft_overhead_ns) / committed_k\n    } else {\n        ar_pass_ns + draft_overhead_ns\n    }",
    ),
    (
        "block_recall_exemption_removed",
        "    block_len < min_block_len\n        || gap_blocks > max_loop_gap\n        || overlap_permille < min_overlap_permille",
        "    false",
    ),
    (
        "block_repeat_gate_removed",
        "    block_len >= min_block_len\n        && gap_blocks <= max_loop_gap\n        && overlap_permille >= min_overlap_permille\n        && repeat_count >= min_repeat_count",
        "    block_len >= min_block_len\n        && gap_blocks <= max_loop_gap",
    ),
    (
        "block_last_fallback_blocked",
        "    loop_detected && valid_candidates >= 2",
        "    loop_detected && valid_candidates >= 1",
    ),
]

mut_results = []
for name, old, new in mutants:
    assert src_text.count(old) == 1, f"mutant {name} anchor count != 1 (got {src_text.count(old)})"
    with tempfile.NamedTemporaryFile("w", suffix=".rt", dir=here, delete=False) as tf:
        tf.write(src_text.replace(old, new, 1))
        mp = Path(tf.name)
    try:
        res = run_check(mp, here / "proofs/Lib.antt", expect_ok=False)
    finally:
        mp.unlink(missing_ok=True)
    if res["theorem_rc"] == 0:
        raise RuntimeError(f"mutant {name} unexpectedly passed theorem check!")
    print(f"MUTANT REJECTED [{name}] rc={res['theorem_rc']}", flush=True)
    mut_results.append({"name": name, "theorem_rc": res["theorem_rc"]})

summary = {
    "positive": pos,
    "mutants_rejected": len(mut_results),
    "mutants_total": len(mut_results),
    "mutants": mut_results,
}
(here / "out/proof_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("ALL PROOFS & MUTANTS OK", flush=True)
