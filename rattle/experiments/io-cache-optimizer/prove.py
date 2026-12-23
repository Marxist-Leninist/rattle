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
            "--crate-name", "io_cache_optimizer_verify",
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
    ("drop_wal_byte_conservation_tail", "shard_a + shard_b + tail", "shard_a + shard_b"),
    ("weaken_coalesce_drop_ceiling", "((total_bytes - 1) / slab_bytes) + 1", "total_bytes / slab_bytes"),
    ("weaken_wal_files_bound_off_by_one", "coalesce_wal_files(total_bytes, slab_bytes) <= max_wal_files", "coalesce_wal_files(total_bytes, slab_bytes) <= max_wal_files + 1"),
    ("weaken_ram_pin_budget", "\n    pinned_bytes <= ram_budget_bytes", "\n    pinned_bytes <= ram_budget_bytes + 1"),
    ("invert_wal_monotone_check", "count_hi <= count_lo", "count_lo <= count_hi"),
    ("weaken_cache_budget_drop_pinned", "\n    resident_bytes + pinned_bytes <= cache_budget_bytes", "\n    resident_bytes <= cache_budget_bytes"),
    ("weaken_eviction_allow_pinned", "!is_pinned && !is_active && victim_score < incoming_score", "!is_active && victim_score < incoming_score"),
    ("weaken_eviction_allow_active", "!is_pinned && !is_active && victim_score < incoming_score", "!is_pinned && victim_score < incoming_score"),
    ("weaken_eviction_allow_equal_score", "!is_pinned && !is_active && victim_score < incoming_score", "!is_pinned && !is_active && victim_score <= incoming_score"),
    ("weaken_access_conservation", "\n    hits + misses == total_accesses", "\n    hits + misses <= total_accesses"),
    ("weaken_pcie_upload_bound", "\n    uploaded_bytes + matrix_bytes <= max_upload_bytes", "\n    uploaded_bytes <= max_upload_bytes"),
    ("drop_os_reserve_in_dynamic_ram", "\n    let usable = available_ram_bytes - os_reserve_bytes;", "\n    let usable = available_ram_bytes;"),
    ("hardcode_8g_cap_in_dynamic_ram", "\n    let usable = available_ram_bytes - os_reserve_bytes;", "\n    let usable = 8589934592;"),
    ("ignore_body_bound_in_dynamic_ram", "if capped < body_bytes {\n        capped\n    } else {\n        body_bytes\n    }", "capped"),
    ("allow_reload_during_wal_commit", "\n    phase == 4\n}", "\n    phase == 4 || phase == 3\n}"),
    ("allow_layer_regression_on_rollback", "\n    prev_layers <= next_layers && prev_wal_segments <= next_wal_segments", "\n    prev_wal_segments <= next_wal_segments"),
    ("accept_unvalidated_ram_budget_midstep", "\n    new_budget + os_reserve_bytes <= available_ram_bytes && new_budget <= body_bytes", "\n    new_budget <= body_bytes"),
    ("unload_handle_with_active_refcount", "\n    phase == 4 && active_refcount == 0 && swap_committed == 1", "\n    phase == 4 && swap_committed == 1"),
    ("hotload_unverified_or_abi_mismatch", "\n    phase == 4 && candidate_abi == active_abi && verified == 1 && smoke_ok == 1", "\n    phase == 4 && verified == 1 && smoke_ok == 1"),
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
