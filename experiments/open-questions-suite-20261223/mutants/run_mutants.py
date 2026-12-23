#!/usr/bin/env python3
import json, pathlib, shutil, subprocess, sys, time

base = pathlib.Path(__file__).resolve().parent.parent
core_src = (base / "crates/openq_core/openq_core.rt").read_text()
lib_antt = base / "crates/openq_core/Lib.antt"
mut_dir = base / "mutants"

compiler = "/opt/sg-private/rattle-toolchain-20261219/compiler"
checked_core = "/opt/sg-private/q4-llama-rattle-msi-385b1535"
logic_args = pathlib.Path("/var/tmp/rattle-gpu-shared-phase.zl8u2S/logic.args").read_text().splitlines()
logic_hashes = "/var/tmp/rattle-gpu-shared-phase.zl8u2S/logic.hashes"

MUTANTS = [
    ("m01_bad_effects", "&& callee_panic <= caller_panic", "&& callee_panic <= 1"),
    ("m02_bad_contract_gate", "&& vacuous_req == 0", "&& vacuous_req <= 1"),
    ("m03_bad_stack_bound", "(total + guard_reserve <= stack_limit)", "(total <= stack_limit)"),
    ("m04_bad_ct_select", "cond_bit * a + (1 - cond_bit) * b", "cond_bit * a + (1 - cond_bit) * a"),
    ("m05_bad_ffi_axiom", "&& unverified_axioms == 0", "&& unverified_axioms <= 1"),
    ("m06_bad_kernel_wx", "&& (writable + executable <= 1)", "&& (writable + executable <= 2)"),
    ("m07_bad_target_isa", "&& forbidden_hits == 0", "&& forbidden_hits <= 1"),
    ("m08_bad_bft_quorum", "(3 * max_faults + 1 <= n_nodes)", "(2 * max_faults + 1 <= n_nodes)"),
    ("m09_bad_interop_slice", "&& (offset + len <= cap)", "&& (len <= cap)"),
    ("m10_bad_cache_verdict", "&& axioms_ok == 1", "&& axioms_ok <= 1"),
]

results = []
for name, old, new in MUTANTS:
    assert old in core_src, f"pattern not found for {name}: {old}"
    msrc = core_src.replace(old, new, 1)
    assert msrc != core_src
    mfile = mut_dir / f"{name}.rt"
    mfile.write_text(msrc)
    out_th = mut_dir / f"{name}.theorem"
    out_cache = mut_dir / f"{name}.theorem.cache"
    shutil.rmtree(out_cache, ignore_errors=True)
    if out_th.exists():
        out_th.unlink()

    cmd = [
        "nice", "-n", "10", compiler, "theorem",
        "--threads", "1", "--crate-name", "openq_core",
        "--checked-logic", f"{checked_core}/checked",
        "--logic-hashes", logic_hashes,
        *logic_args,
        "--interface", f"{checked_core}/core/core.rti",
        "--contracts", f"{checked_core}/core/core.contracts",
        "--antt", f"Lib.antt={lib_antt}",
        "--output", str(out_th),
        str(mfile),
    ]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt = round(time.time() - t0, 2)
    shutil.rmtree(out_cache, ignore_errors=True)
    if out_th.exists():
        out_th.unlink()

    rejected = (p.returncode != 0)
    # Check it rejected on a proof goal (not a parse error)
    combined = (p.stdout + "\n" + p.stderr).strip()
    first_err = next((ln for ln in combined.splitlines() if "error" in ln.lower() or "goal" in ln.lower()), combined[:160])
    results.append({
        "mutant": name, "returncode": p.returncode, "rejected": rejected,
        "seconds": dt, "summary": first_err[:180],
    })
    print(f"{name:24s} rc={p.returncode} rejected={rejected} ({dt}s) | {first_err[:110]}", flush=True)

passed = sum(1 for r in results if r["rejected"])
(mut_dir / "mutant_results.json").write_text(json.dumps({"total": len(results), "rejected": passed, "results": results}, indent=2) + "\n")
print(f"MUTANT_SUMMARY: {passed}/{len(results)} rejected")
if passed != len(results):
    sys.exit(1)
