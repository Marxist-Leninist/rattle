#!/usr/bin/env python3
"""Fail-closed 10-mutant adversarial test suite for edm_ce_collapse_proof."""
import json, os, pathlib, subprocess

W = pathlib.Path(os.environ.get("PROOF_DIR", str(pathlib.Path(__file__).resolve().parent)))
M = W / "mutants_out"
M.mkdir(exist_ok=True)
orig = (W / "src/main.rt").read_text()
largs = pathlib.Path(os.environ["RATTLE_LOGIC_ARGS"]).read_text().splitlines()
C = os.environ["RATTLE_COMPILER"]
V = os.environ["RATTLE_VERDICT_BUNDLE"]

mutants = [
    ("m01_edm_weight_drops_inv_s2",
     "(4u64 * s2_u6 + 1000000u64) / s2_u6",
     "(4u64 * s2_u6) / s2_u6", 1),
    ("m02_blowup_detector_inverted",
     "if w_edm > w_safe_max { 1u64 } else { 0u64 }",
     "if w_edm > w_safe_max { 0u64 } else { 1u64 }", 1),
    ("m03_cskip_swapped_num",
     "(sd2 * 1000000u64) / den",
     "(s2 * 1000000u64) / den", 1),
    ("m04_inv_edm_unbounded_one",
     "(s2 * 1000000u64) / den",
     "1000000u64", 1),
    ("m05_min_snr_uncapped",
     "if prod >= sd2 {\n        1000000u64\n    } else {\n        (prod * 1000000u64) / sd2\n    }",
     "(prod * 1000000u64) / sd2", 1),
    ("m06_leakage_gate_bypassed",
     "if leak > max_cskip_ppm {\n        0u64\n    } else {\n        inv_edm_weight_ppm(s2, sd2)\n    }",
     "inv_edm_weight_ppm(s2, sd2)", 1),
    ("m07_cosine_scale_no_hi_clamp",
     "else if g_milli > g_max_milli {\n        g_max_milli\n    }",
     "else if g_milli > g_max_milli {\n        g_milli\n    }", 1),
    ("m08_m1_ceiling_drops_2g",
     "5546u64 + 2u64 * g",
     "5546u64 + g", 1),
    ("m09_cs_lagrange_wrong_sign",
     "let diff = if p >= q { p - q } else { q - p };",
     "let diff = if p >= q { p + q } else { q - p };", 1),
    ("m10_fp32_exp_overflows_255",
     "(e_dot - 127u64) + (e_g - 127u64) + 127u64",
     "(e_dot - 127u64) + (e_g - 127u64) + 250u64", 1),
]

results = []
for name, old, new, cnt in mutants:
    assert old in orig, f"pattern not found for {name}"
    src = orig.replace(old, new, cnt)
    mdir = M / name
    mdir.mkdir(exist_ok=True)
    rt_path = mdir / "main.rt"
    rt_path.write_text(src)
    out_path = mdir / f"{name}.theorem"
    cmd = [
        C, "theorem", str(rt_path),
        "--crate-name", "edm_ce_collapse_proof",
        "--interface", f"{V}/core.rti",
        "--contracts", f"{V}/core.contracts",
        "--checked-logic", f"{V}/vchk_fresh",
        "--logic-hashes", f"{V}/verdict.hashes",
        *largs,
        "--antt", f"Lib.antt={W}/proofs/Lib.antt",
        "--antt", f"EdmDiscreteCeCollapse.antt={W}/proofs/EdmDiscreteCeCollapse.antt",
        "--output", str(out_path),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    emitted = out_path.exists()
    results.append({"mutant": name, "rc": p.returncode, "rejected": (p.returncode != 0 and not emitted)})
    print(f"{name}: rc={p.returncode} rejected={p.returncode != 0 and not emitted}")

assert all(r["rejected"] for r in results)
print(f"MUTANTS_REJECTED={len(results)}/{len(results)}")
