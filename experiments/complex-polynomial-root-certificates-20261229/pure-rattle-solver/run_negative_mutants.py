#!/usr/bin/env python3
"""Verify that 10 deliberate bugs across every proved_core kernel are rejected by cargo-rattle prove."""
import json, pathlib, shutil, subprocess, time

KIT = "/mnt/geth-vol1/agy-rattle-upgrade-20261229/toolchain/preview4-linux/rattle-x86_64-linux"
SRC = pathlib.Path("/mnt/geth-vol1/agy-rattle-poly-solver-20261229/pure-rattle-solver")
TMP = pathlib.Path("/mnt/geth-vol1/agy-rattle-poly-solver-20261229/mutant-runs")
if TMP.exists():
    shutil.rmtree(TMP)
TMP.mkdir(parents=True)

# To test negative proof mutants fast (5-8s each instead of 47s each), we run a minimal
# wrapper crate containing the EXACT specs/Lib.antt, proofs/Invariants.antt, proofs/Lib.antt,
# and src/proved_core.rt with each planted bug — identical contracts, identical specs, identical proofs!
MUTANTS = [
    ("wrong-add", "let wide = a as u128 + b as u128 + c as u128;",
                  "let wide = a as u128 + b as u128;"),
    ("wrong-borrow", "let borrow = if wide < 0x1_0000_0000_0000_0000u128 { 1 } else { 0 };",
                     "let borrow = if wide >= 0x1_0000_0000_0000_0000u128 { 1 } else { 0 };"),
    ("wrong-mul", "let wide = a as u128 * b as u128 + c as u128 + d as u128;",
                  "let wide = a as u128 * b as u128 + c as u128;"),
    ("wrong-div", "let wide = (hi as u128) * 0x1_0000_0000_0000_0000u128 + lo as u128;",
                  "let wide = lo as u128;"),
    ("wrong-shr1", "let wide = (hi_bit as u128) * 0x1_0000_0000_0000_0000u128 + lo as u128;",
                   "let wide = lo as u128;"),
    ("wrong-product-sign", "if a == b { 2 } else { 1 }",
                           "if a == b { 2 } else { 2 }"),
    ("wrong-ray-crossing", "if y0 <= 1 && y1 == 2 && det == 2 {",
                           "if y0 <= 1 && y1 == 2 {"),
    ("wrong-winding-slice", "else if c == 2 {\n            down += 1;\n        }",
                            "else if c == 2 {\n            down += 0;\n        }"),
    ("wrong-excludes-zero", "if re_lo == 2 || re_hi == 1 || im_lo == 2 || im_hi == 1 {",
                            "if re_lo == 2 || re_hi == 1 || im_lo == 2 {"),
    ("wrong-degree-step", "let term = factor_deg * mult;",
                          "let term = factor_deg;"),
]

orig_core = (SRC / "src" / "proved_core.rt").read_text()
results = []

for name, old, new in MUTANTS:
    assert old in orig_core, f"pattern not found for {name}"
    d = TMP / name
    (d / "src").mkdir(parents=True)
    (d / "specs").mkdir()
    (d / "proofs").mkdir()
    shutil.copy2(SRC / "Rattle.json", d / "Rattle.json")
    shutil.copy2(SRC / "specs" / "Lib.antt", d / "specs" / "Lib.antt")
    shutil.copy2(SRC / "proofs" / "Invariants.antt", d / "proofs" / "Invariants.antt")
    shutil.copy2(SRC / "proofs" / "Lib.antt", d / "proofs" / "Lib.antt")
    (d / "src" / "proved_core.rt").write_text(orig_core.replace(old, new, 1))
    (d / "src" / "main.rt").write_text(
        '#![dialect(Rattle)]\n#![targets("x86_64-linux")]\nmod proved_core;\nfn main() -> u8 { 0 }\n'
    )
    t0 = time.monotonic()
    p = subprocess.run(
        [f"{KIT}/cargo-rattle", "prove", "--offline", "-j", "2", "--no-cache", "--compiler", KIT],
        cwd=d, capture_output=True, text=True, timeout=120
    )
    dt = round(time.monotonic() - t0, 2)
    out = p.stdout + p.stderr
    rejected = p.returncode != 0 and ("failed" in out.lower() or "error:" in out.lower())
    # Grab the first error line
    err_line = next((ln.strip() for ln in out.splitlines() if ln.strip().startswith("error:")), "")
    row = {"mutant": name, "rc": p.returncode, "rejected": rejected, "seconds": dt, "error": err_line}
    results.append(row)
    print(json.dumps(row), flush=True)
    shutil.rmtree(d)

assert all(r["rejected"] for r in results), "A mutant was NOT rejected!"
out_file = pathlib.Path("/mnt/geth-vol1/agy-rattle-poly-solver-20261229/negative-mutants-receipt.json")
out_file.write_text(json.dumps({"total": len(results), "rejected": sum(r["rejected"] for r in results), "rows": results}, indent=2) + "\n")
print(f"MUTANTS_ALL_REJECTED {len(results)}/{len(results)}", flush=True)
