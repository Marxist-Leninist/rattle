#!/usr/bin/env python3
"""Check the finite interval-union algebra given receipt-bound core contracts.

This is a source/MIR theorem and typing check, not a native, libc, or Linux
termination theorem. All input bindings are before/after observations.
"""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import re
import shutil
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
FILES = ("core.rti", "core.rtc", "core.contracts", "core.contracts.below",
         "core.contracts.layouts", "core.contracts.records")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1048576), b""):
            h.update(data)
    return h.hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("compiler", "source-root", "checked-logic", "core-artifacts",
                 "preparation-receipt", "input-helper", "receipt-helper", "work-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--step-timeout", type=int, default=180)
    a = p.parse_args()
    if a.step_timeout <= 0:
        raise RuntimeError("Positive timeout required")
    for key in vars(a):
        if key not in ("work_dir", "step_timeout"):
            setattr(a, key, getattr(a, key).resolve(strict=True))
    work = a.work_dir.resolve()
    if work.exists():
        raise RuntimeError("A new work directory is required")
    work.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(work.parent).free < 1024**3:
        raise RuntimeError("Less than 1 GiB free for bounded proof outputs")
    work.mkdir(mode=0o700)
    here = Path(__file__).resolve().parent
    renderer = module(here / "write_cases.py", "union_case_renderer")
    expected_cases, expected_binding = renderer.render((here / "inputs/snapshot-manifest.json").read_bytes())
    if (here / "proofs/Cases.antt").read_text() != expected_cases:
        raise RuntimeError("Concrete AnTT cases differ from pinned manifest rendering")
    if json.loads((here / "inputs/snapshot-binding.json").read_text()) != expected_binding:
        raise RuntimeError("Concrete case binding differs from pinned manifest")
    input_hash = digest(a.input_helper)
    receipt_helper_hash = digest(a.receipt_helper)
    helper = module(a.input_helper, "union_input_helper")
    receipt_helper = module(a.receipt_helper, "union_receipt_helper")
    prior, prior_hash = receipt_helper.load_prepared_receipt(a.preparation_receipt)
    helper.require_same("input helper import", input_hash, digest(a.input_helper))
    helper.require_same("receipt helper import", receipt_helper_hash, digest(a.receipt_helper))
    core = a.source_root / "rattle/library/core"

    def core_sources():
        return {name: ({"missing": True} if not (core / name).exists()
                       and not (core / name).is_symlink()
                       else helper.tree_fingerprint(core / name))
                for name in ("src", "specs", "lemmas", "proofs")}

    def fixed():
        paths = [Path(__file__).resolve(), here / "write_cases.py",
                 *sorted((here / "inputs").glob("*.json")), a.compiler, a.input_helper,
                 a.receipt_helper, a.preparation_receipt,
                 *sorted((here / "src").glob("*.rt")),
                 *sorted((here / "proofs").glob("*.antt"))]
        lock = a.source_root / "rattle/logic/linux/table/model.lock"
        return {
            "files": {str(path): digest(path) for path in paths},
            "core_sources": core_sources(),
            "core_artifacts": {name: digest(a.core_artifacts / name) for name in FILES},
            "checked_logic": helper.tree_fingerprint(a.checked_logic),
            "build_manifest": digest(a.source_root / "rattle/bazel/BUILD.bazel"),
            "call_table_lock": digest(lock),
            "call_table_sources": {
                line.split()[1]: digest(a.source_root / "x86-model" / line.split()[1])
                for line in lock.read_text().splitlines()},
        }

    initial = fixed()
    helper.require_same("preparation receipt", prior_hash, digest(a.preparation_receipt))
    helper.require_same("compiler", prior["compiler_sha256"], digest(a.compiler))
    helper.require_same("input helper", prior["input_fingerprints"]["input_helper"], input_hash)
    for key in ("core_sources", "core_artifacts", "checked_logic"):
        helper.require_same("prepared " + key, prior["dependency_provenance"][key], initial[key])
    logic = helper.make_logic(a.source_root, work)
    logic_hash = digest(work / "logic.hashes")
    logic_sources = helper.logic_inputs(logic, work / "logic.hashes")
    helper.require_same("logic manifest", prior["logic_hashes_sha256"], logic_hash)
    helper.require_same("logic sources", prior["logic_sources"], logic_sources)
    generated = {}
    protected = {}
    receipt = {
        "status": "running", "scope": "finite_interval_normalization_algebra_given_core_contracts",
        "core_theorem_checked": False,
        "algebra_direct_libraries": ["Prim.Native.Nat", "native.Bool", "std.Bool", "std.List", "std.Path"],
        "snapshot_manifest_sha256": expected_binding["manifest_sha256"],
        "named_facts": {
            name: re.findall(r"^pub ([a-z][a-z0-9-]*) :", (here / "proofs" / name).read_text(), re.M)
            for name in ("Algebra.antt", "Cases.antt")}, "foreign_contract_axioms_added": [],
        "linked_executable_verdict": False, "kernel_termination_proved": False,
        "python_implementation_refinement_proved": False,
        "normalization_algorithm": "structurally recursive insertion over arbitrary finite lists",
        "input_binding_scope": "before/after observations, not immutable snapshots",
        "interval_convention": "nonempty half-open ranges over natural-number offsets",
        "preparation_receipt_sha256": prior_hash,
        "input_fingerprints": initial, "logic_hashes_sha256": logic_hash,
        "logic_source_fingerprints": logic_sources,
        "resource_limits": {"compiler_threads": 1, "address_space_bytes": 3 * 1024**3, "rss_bytes": 1024**3,
                            "output_file_bytes": 256 * 1024**2,
                            "step_timeout_seconds": a.step_timeout,
                            "parent_death_signal": "SIGKILL (direct compiler only)"},
        "steps": [],
    }

    def save():
        (work / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def check():
        helper.require_same("fixed inputs", initial, fixed())
        helper.require_same("logic manifest", logic_hash, digest(work / "logic.hashes"))
        helper.require_same("logic sources", logic_sources,
                            helper.logic_inputs(logic, work / "logic.hashes"))
        for path, value in generated.items():
            helper.require_same("generated source", value, digest(path))
        for path, value in protected.items():
            helper.require_same("prior proof output", value, digest(path))

    def run(name, words, rejected_goal=None, rejection_pattern=None):
        check()
        command = [str(a.compiler), *map(str, words)]
        receipt_helper.strict(command)
        log = work / (name + ".log")
        parent_pid = os.getpid()

        def limits():
            resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
            resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024**2, 256 * 1024**2))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_CPU, (a.step_timeout, a.step_timeout + 1))
            receipt_helper.parent_death_sigkill(parent_pid)

        start = time.monotonic()
        timed_out = False
        with log.open("w") as stream:
            proc = subprocess.Popen(command, cwd=work, stdout=stream, stderr=subprocess.STDOUT,
                                    preexec_fn=limits, start_new_session=True)
            memory_stopped = False
            sampled_peak = 0
            while os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
                try:
                    status = Path("/proc/" + str(proc.pid) + "/status").read_text()
                    rss = int(next(x.split()[1] for x in status.splitlines() if x.startswith("VmRSS:"))) * 1024
                except (FileNotFoundError, StopIteration):
                    rss = 0
                sampled_peak = max(sampled_peak, rss)
                if rss > 1024**3:
                    memory_stopped = True
                    break
                if time.monotonic() - start > a.step_timeout:
                    timed_out = True
                    break
                time.sleep(0.05)
            code = receipt_helper.stop_owned_group(proc)
        check()
        text = log.read_text()
        accepted = not timed_out and not memory_stopped and (code == 0 if rejected_goal is None else (
            code == 1 and rejected_goal in text
            and "error:" in text and rejection_pattern in text))
        row = {"name": name, "command": command, "returncode": code,
               "timed_out": timed_out, "memory_stopped": memory_stopped,
               "sampled_peak_rss_bytes": sampled_peak, "accepted": accepted,
               "expected_rejection": rejected_goal is not None,
               "seconds": round(time.monotonic() - start, 3),
               "log": str(log), "log_sha256": digest(log),
               "cumulative_child_peak_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}
        receipt["steps"].append(row)
        save()
        print(json.dumps({k: row[k] for k in ("name", "returncode", "accepted", "seconds")}), flush=True)
        if not accepted:
            raise RuntimeError("Unexpected checker result: " + str(log))

    save()
    try:
        common = ["--crate-name", "interval_union", "--library-crates", "core", "--threads", "1",
                  "--search-depth", "128", "--max-type-depth", "128",
                  "--interface", a.core_artifacts / "core.rti",
                  "--codegen-interface", a.core_artifacts / "core.rtc",
                  "--contracts", a.core_artifacts / "core.contracts", *logic,
                  "--checked-logic", a.checked_logic]
        proofs = ["--antt", "Lib.antt=" + str(here / "proofs/Lib.antt"),
                  "--antt", "Algebra.antt=" + str(here / "proofs/Algebra.antt"),
                  "--antt", "Cases.antt=" + str(here / "proofs/Cases.antt")]
        theorem, typing = work / "union.theorem", work / "union.typing"
        run("union_theorem", ["theorem", *common, "--output", theorem, *proofs, here / "src/lib.rt"])
        if not theorem.is_file() or not theorem.stat().st_size:
            raise RuntimeError("Missing nonempty theorem")
        protected[theorem] = digest(theorem)
        run("union_typing", ["typing", *common, "--output", typing, theorem])
        if not typing.is_file() or not typing.stat().st_size:
            raise RuntimeError("Missing nonempty typing proof")
        protected[typing] = digest(typing)
        for name, target, before, after, expected, pattern in (
            ("kept_overlap", "Algebra.antt", "(insert (join s t) ts))", "(s ∷ t ∷ ts))", "separated-insert", "`grind` found no proof"),
            ("closed_right_endpoint", "Algebra.antt", "leb s.lo p && ltb p s.hi", "leb s.lo p && leb p s.hi", "count-span", "`grind` found no proof"),
            ("incorrect_snapshot_count", "Cases.antt", "measure (normalize c-bridge) ≡ 161", "measure (normalize c-bridge) ≡ 162", "c-bridge-count", "expected type"),
        ):
            broken = work / name
            broken.mkdir()
            raw = (here / "proofs" / target).read_text()
            if raw.count(before) != 1:
                raise RuntimeError("Each mutant needs a unique substitution")
            for filename in ("Lib.antt", "Algebra.antt", "Cases.antt"):
                (broken / filename).write_bytes((here / "proofs" / filename).read_bytes())
            (broken / target).write_text(raw.replace(before, after))
            for path in broken.glob("*.antt"):
                generated[path] = digest(path)
            mutant_proofs = ["--antt", "Lib.antt=" + str(broken / "Lib.antt"),
                             "--antt", "Algebra.antt=" + str(broken / "Algebra.antt"),
                             "--antt", "Cases.antt=" + str(broken / "Cases.antt")]
            run(name, ["theorem", *common, "--output", broken / "rejected.theorem",
                       *mutant_proofs, here / "src/lib.rt"], expected, pattern)
        check()
        receipt.update(status="passed", proof_inputs_unchanged=True,
                       generated_source_hashes={str(k): v for k, v in generated.items()},
                       output_hashes={str(k): v for k, v in protected.items()})
        save()
    except BaseException as error:
        receipt.update(status="failed", error=type(error).__name__ + ": " + str(error))
        save()
        raise


if __name__ == "__main__":
    main()
