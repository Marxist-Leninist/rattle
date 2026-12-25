#!/usr/bin/env python3
"""Run 10 targeted adversarial negative-control mutants against `rattle theorem`.

All 10 mutants inject concrete x86-64 -> WebAssembly translator defects (including
OpenRattle's real Bug #1 non-wrapping memarg.offset addition) and must be rejected
with non-zero exit code by their named proof contracts.

Required environment variables:
  RATTLE_COMPILER  - path to the pinned `rattle` compiler binary
  RATTLE_BUNDLE    - directory containing core.rti, core.contracts, vchk_fresh, verdict.hashes
  LOGIC_ARGS_FILE  - newline-separated `--logic NAME=PATH` arguments file
  PROOF_DIR        - directory containing src/main.rt and proofs/{Lib,OpenRattleWasmSemantics}.antt
  MUTANT_OUT_DIR   - temporary output directory for mutant logs/artifacts
"""
import json
import os
import pathlib
import subprocess

C = os.environ["RATTLE_COMPILER"]
V = os.environ["RATTLE_BUNDLE"]
W = pathlib.Path(os.environ.get("PROOF_DIR", "."))
M = pathlib.Path(os.environ.get("MUTANT_OUT_DIR", "mutants_out"))
largs = pathlib.Path(os.environ["LOGIC_ARGS_FILE"]).read_text().splitlines()

M.mkdir(parents=True, exist_ok=True)
orig = (W / "src/main.rt").read_text()

MUTANTS = [
    ("m01_adc_missing_eq_carry",
     "if r < a { 1 } else if r == a && c == 1 { 1 } else { 0 }",
     "if r < a { 1 } else { 0 }", 1),
    ("m02_sbb_missing_eq_borrow",
     "if a < b { 1 } else if a == b && c == 1 { 1 } else { 0 }",
     "if a < b { 1 } else { 0 }", 1),
    ("m03_add_of_wrong_xor",
     "if sa != sr && sb != sr { 1 } else { 0 }",
     "if sa != sb && sa != sr { 1 } else { 0 }", 1),
    ("m04_sub_less_drops_of",
     "let of = wasm_sub32_of(a, b, c);\n    let sf = if r >= 2147483648 { 1u64 } else { 0u64 };\n    if of != sf { 1 } else { 0 }",
     "let _of = wasm_sub32_of(a, b, c);\n    let sf = if r >= 2147483648 { 1u64 } else { 0u64 };\n    sf", 1),
    ("m05_cond_inverted_ne",
     "if cc % 2 == 1 { 1 - base } else { base }",
     "base", 1),
    ("m06_mulhu_dropped_carry",
     "a1 * b1 + (t2 / 4294967296) + (t3 / 4294967296)",
     "a1 * b1 + (t2 / 4294967296)", 1),
    ("m07_mulhs_wrong_sign_corr",
     "let cb = if b >= 9223372036854775808 { a } else { 0 };",
     "let cb = 0u64;", 1),
    ("m08_reg32_preserves_upper",
     "pub fn wasm_write_reg32(_old: u64, val: u64) -> u64\n    ensures exact { result ≡ val % 4294967296 }\n    ensures upper_zero { result < 4294967296 }\n{\n    val % 4294967296\n}",
     "pub fn wasm_write_reg32(_old: u64, val: u64) -> u64\n    ensures exact { result ≡ val % 4294967296 }\n    ensures upper_zero { result < 4294967296 }\n{\n    (_old / 4294967296) * 4294967296 + (val % 4294967296)\n}", 1),
    ("m09_addr_bug1_unwrapped",
     "(b32 + (i32v * scale_bytes) % 4294967296 + d32) % 4294967296",
     "(b32 + (i32v * scale_bytes) % 4294967296) % 4294967296 + d32", 1),
    ("m10_markflags_varshift_kills",
     "if uses == 1 { 1 } else if kills == 0 { live_out } else { 0 }",
     "if uses == 1 { 1 } else { 0 }", 1),
]

results = []
for name, old, new, cnt in MUTANTS:
    assert old in orig, f"pattern not found for {name}"
    src = orig.replace(old, new, cnt)
    assert src != orig
    mdir = M / name
    mdir.mkdir(exist_ok=True)
    rt_path = mdir / "main.rt"
    rt_path.write_text(src)
    out_path = mdir / f"{name}.theorem"
    cmd = [
        C, "theorem", str(rt_path),
        "--crate-name", "openrattle_wasm_proof",
        "--interface", f"{V}/core.rti",
        "--contracts", f"{V}/core.contracts",
        "--checked-logic", f"{V}/vchk_fresh",
        "--logic-hashes", f"{V}/verdict.hashes",
        *largs,
        "--antt", f"Lib.antt={W}/proofs/Lib.antt",
        "--antt", f"OpenRattleWasmSemantics.antt={W}/proofs/OpenRattleWasmSemantics.antt",
        "--output", str(out_path),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    log = (p.stdout + "\n" + p.stderr).strip()
    (mdir / "check.log").write_text(log)
    first_err = next((ln for ln in log.splitlines() if ln.startswith("error:") or "goal " in ln), log[:160])
    results.append({"mutant": name, "rc": p.returncode, "rejected": p.returncode != 0, "summary": first_err})
    print(f"{name}: rc={p.returncode} rejected={p.returncode != 0} | {first_err}", flush=True)

(M / "mutants_summary.json").write_text(json.dumps(results, indent=2))
passed = sum(1 for r in results if r["rejected"])
print(f"MUTANTS_REJECTED={passed}/{len(results)}")
assert passed == len(results), "NOT ALL MUTANTS REJECTED!"
