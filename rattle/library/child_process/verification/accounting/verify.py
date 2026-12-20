#!/usr/bin/env python3
"""Check the complete interval consumer fold and policies given receipt-bound core contracts.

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


SUPERVISOR_SHA256 = "618af47909f01a300b38ba0964a87ba011f54fab106e719a91b927852e6737ed"


def worker(command, metrics, supervisor_path):
    if digest(supervisor_path) != SUPERVISOR_SHA256:
        raise RuntimeError("Reviewed supervision helper changed")
    supervisor = module(Path(supervisor_path), "interval_worker_supervisor")
    supervisor.RSS_THRESHOLD = 2 * 1024**3
    supervisor.HOST_MEMORY_FLOOR = 1024**3
    supervisor.DISK_FREE_FLOOR = 1024**3
    supervisor.SUPERVISED_ADDRESS_SPACE_MAX = 8 * 1024**3
    supervisor.POLL_SECONDS = 0.05
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024**2, 256 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return supervisor.worker(command, metrics, "rlimit-as-supervised")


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
    input_hash = digest(a.input_helper)
    receipt_helper_hash = digest(a.receipt_helper)
    helper = module(a.input_helper, "ledger_input_helper")
    receipt_helper = module(a.receipt_helper, "ledger_receipt_helper")
    prior, prior_hash = receipt_helper.load_prepared_receipt(a.preparation_receipt)
    helper.require_same("input helper import", input_hash, digest(a.input_helper))
    helper.require_same("receipt helper import", receipt_helper_hash, digest(a.receipt_helper))
    if receipt_helper_hash != SUPERVISOR_SHA256:
        raise RuntimeError("The reviewed resource helper is required as --receipt-helper")
    initial_resources = receipt_helper.system_observation(work)
    if initial_resources["host_mem_available_bytes"] < 4 * 1024**3:
        raise RuntimeError("Less than 4 GiB MemAvailable before proof start")
    core = a.source_root / "rattle/library/core"

    def core_sources():
        return {name: ({"missing": True} if not (core / name).exists()
                       and not (core / name).is_symlink()
                       else helper.tree_fingerprint(core / name))
                for name in ("src", "specs", "lemmas", "proofs")}

    def fixed():
        paths = [Path(__file__).resolve(), a.compiler, a.input_helper,
                 a.receipt_helper, a.preparation_receipt,
                 *sorted((here / "src").rglob("*.rt")),
                 *sorted((here / "specs").rglob("*.antt")),
                 *sorted((here / "proofs").rglob("*.antt"))]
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
        "status": "running", "scope": "complete_ordered_interval_fold_and_decisions_given_core_contracts",
        "core_theorem_checked": False, "foreign_contract_axioms_added": [],
        "linked_executable_verdict": False, "kernel_termination_proved": False,
        "input_binding_scope": "before/after observations, not immutable snapshots",
        "preparation_receipt_sha256": prior_hash,
        "input_fingerprints": initial, "logic_hashes_sha256": logic_hash,
        "logic_source_fingerprints": logic_sources,
        "resource_limits": {"compiler_threads": 1, "address_space_bytes": 8 * 1024**3,
                            "sampled_compiler_rss_threshold_bytes": 2 * 1024**3,
                            "host_memory_floor_bytes": 1024**3,
                            "disk_available_floor_bytes": 1024**3,
                            "initial_host_memory_gate_bytes": 4 * 1024**3,
                            "poll_interval_seconds": 0.05,
                            "rss_limit_scope": "sampled software supervision, not a hard RSS or cgroup cap",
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

    def run(name, words, rejected_goal=None):
        check()
        command = [str(a.compiler), *map(str, words)]
        receipt_helper.strict(command)
        log = work / (name + ".log")
        observation = receipt_helper.system_observation(work)
        if observation["host_mem_available_bytes"] < 4 * 1024**3:
            raise RuntimeError("Less than 4 GiB MemAvailable before compiler start")
        command_path = work / (name + ".command.json")
        metrics_path = work / (name + ".metrics.json")
        command_path.write_text(json.dumps(command, indent=2) + "\n")
        command_hash = digest(command_path)
        start = time.monotonic()
        timed_out = False
        with log.open("w") as stream:
            proc = receipt_helper.launch_worker(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                 str(command_path), str(metrics_path), str(a.receipt_helper)], stream,
                "rlimit-as-supervised")
            try:
                code = proc.wait(timeout=a.step_timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                receipt_helper.terminate_supervised_worker(proc, Path(str(metrics_path) + ".live.json"))
                code = proc.returncode
        helper.require_same("compiler command", command_hash, digest(command_path))
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {"missing": True}
        supervised = metrics.get("supervision", {}).get("status") == "completed"
        check()
        text = log.read_text()
        accepted = not timed_out and supervised and (code == 0 if rejected_goal is None else (
            code == 1 and rejected_goal in text
            and "has goals that its tactic doesn't prove" in text))
        row = {"name": name, "command": command, "returncode": code,
               "timed_out": timed_out, "accepted": accepted,
               "expected_rejection": rejected_goal is not None,
               "seconds": round(time.monotonic() - start, 3),
               "log": str(log), "log_sha256": digest(log),
               "metrics": metrics, "preflight": observation}
        receipt["steps"].append(row)
        save()
        print(json.dumps({k: row[k] for k in ("name", "returncode", "accepted", "seconds")}), flush=True)
        if not accepted:
            raise RuntimeError("Unexpected checker result: " + str(log))

    save()
    try:
        common = ["--crate-name", "child_ledger", "--library-crates", "core", "--threads", "1",
                  "--search-depth", "128", "--max-type-depth", "128",
                  "--interface", a.core_artifacts / "core.rti",
                  "--codegen-interface", a.core_artifacts / "core.rtc",
                  "--contracts", a.core_artifacts / "core.contracts", *logic,
                  "--checked-logic", a.checked_logic]
        proofs = []
        for path in sorted((here / "proofs").rglob("*.antt")):
            proofs += ["--antt", path.relative_to(here / "proofs").as_posix() + "=" + str(path)]
        for path in sorted((here / "specs").rglob("*.antt")):
            proofs += ["--spec", path.relative_to(here / "specs").as_posix() + "=" + str(path)]
        theorem, typing = work / "ledger.theorem", work / "ledger.typing"
        run("ledger_theorem", ["theorem", *common, "--output", theorem, *proofs, here / "src/lib.rt"])
        if not theorem.is_file() or not theorem.stat().st_size:
            raise RuntimeError("Missing nonempty theorem")
        protected[theorem] = digest(theorem)
        run("ledger_typing", ["typing", *common, "--output", typing, theorem])
        if not typing.is_file() or not typing.stat().st_size:
            raise RuntimeError("Missing nonempty typing proof")
        protected[typing] = digest(typing)
        for name, before, after, goal in (
            ("double_count", "hi - last", "hi - lo", "extend"),
            ("different_bytes", "if !equal { return false; }", "if !equal { return true; }", "admit"),
            ("margin", "charge <= room - used", "charge <= room", "fits"),
            ("discard_accumulator", "total += extend(&mut high, lo, hi);",
             "total = extend(&mut high, lo, hi);", "union_ordered"),
            ("ignore_descending", "if lo < previous || hi < lo { return None; }",
             "if hi < lo { return None; }", "union_ordered"),
        ):
            broken = work / name
            broken.mkdir()
            raw = (here / "src/ledger.rt").read_text()
            if raw.count(before) != 1:
                raise RuntimeError("Each mutant needs a unique substitution")
            (broken / "lib.rt").write_bytes((here / "src/lib.rt").read_bytes())
            (broken / "ledger.rt").write_text(raw.replace(before, after))
            for path in broken.glob("*.rt"):
                generated[path] = digest(path)
            run(name, ["theorem", *common, "--output", broken / "rejected.theorem",
                       *proofs, broken / "lib.rt"], "ledger-" + goal)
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
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        raise SystemExit(worker(sys.argv[2], sys.argv[3], sys.argv[4]))
    main()
