#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare fresh local core interfaces/contracts, reusing only receipt-bound logic.

The distinct receipt establishes dependency generation, not core's theorem.
Upstream core is proved at minimum type depth 2. Interface and final typing use
depth 128. No module exclusions, selection flags, or new axioms are permitted.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import verify


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compiler", "source", "checked-logic", "reuse-receipt", "input-helper", "work-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--step-timeout", type=int, default=7200)
    parser.add_argument("--resource-backend", choices=("systemd", "rlimit-as", "rlimit-as-supervised"), default="systemd")
    parser.add_argument("--prepared-depth", type=int, choices=(2,128), default=2,
                        help="Exact minimum type depth for contracts and theorem")
    return parser.parse_args()


def main():
    args = arguments()
    if args.step_timeout < 1:
        raise ValueError("Timeout must be positive")
    for name in ("compiler", "source", "checked_logic", "reuse_receipt", "input_helper"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    work = args.work_dir.resolve()
    if work.exists():
        raise RuntimeError("Use a new preparation directory; existing inputs are never overwritten")
    work.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(work.parent).free < 2 * 1024**3:
        raise RuntimeError("Less than 2 GiB free for fresh core dependency outputs")
    work.mkdir(mode=0o700)
    receipt_path = work / "receipt.json"
    receipt = {
        "status": "running", "scope": verify.PREPARED_SCOPE,
        "contracts_checked": False, "full_core_proved": False,
        "compiler_native_correctness_proved": False, "ffi_or_linux_proved": False,
        "axioms_added": [], "excluded_modules": [], "sliced": False,
        "compiler_threads": 1, "resource_backend": args.resource_backend,
        "input_binding_scope": "before/after byte observations, not an immutable execution snapshot",
        "configuration": {"interface_max_type_depth": 128, "contracts_max_type_depth": args.prepared_depth,
                          "theorem_minimum_type_depth": args.prepared_depth, "typing_max_type_depth": 128,
                          "search_depth": 128},
        "steps": [],
    }
    verify.dump(receipt_path, receipt)
    try:
        runner_path = Path(verify.__file__).resolve()
        runner_hash = verify.sha256(runner_path)
        prepare_hash = verify.sha256(__file__)
        helper_hash = verify.sha256(args.input_helper)
        spec = importlib.util.spec_from_file_location("lifecycle_proof_inputs", args.input_helper)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        helper.require_same("input helper at import", helper_hash, verify.sha256(args.input_helper))
        prior, prior_hash = helper.load_reuse_receipt(args.reuse_receipt)
        receipt["reuse_receipt"] = {"path": str(args.reuse_receipt), "sha256": prior_hash,
                                    "scope": "checked_logic_only"}
        core = args.source / "rattle/library/core"

        def fixed():
            lock = args.source / "rattle/logic/linux/table/model.lock"
            return {
                "compiler": verify.sha256(args.compiler), "preparer": verify.sha256(__file__),
                "resource_runner": verify.sha256(runner_path),
                "input_helper": verify.sha256(args.input_helper),
                "reuse_receipt": verify.sha256(args.reuse_receipt),
                "build_manifest": verify.sha256(args.source / "rattle/bazel/BUILD.bazel"),
                "call_table_lock": verify.sha256(lock),
                "call_table_sources": {
                    line.split()[1]: verify.sha256(args.source / "x86-model" / line.split()[1])
                    for line in lock.read_text().splitlines()
                },
                "core_sources": verify.core_sources(helper, core),
            }

        initial = fixed()
        helper.require_same("resource runner at import", runner_hash, initial["resource_runner"])
        helper.require_same("preparer at import", prepare_hash, initial["preparer"])
        helper.require_same("loaded input helper", helper_hash, initial["input_helper"])
        helper.require_same("original restored core source bytes",
                            prior["dependency_provenance"]["core_sources"], initial["core_sources"])
        # These mappings are checked here and again by the unsliced theorem run.
        # The contracts command itself still consumes only the specification inputs.
        proof_inputs = verify.stage_complete_proofs(helper, core, work)
        receipt["proof_files"] = proof_inputs[1]
        receipt["strict_root_sha256"] = proof_inputs[1]["Lib.antt"]
        specs = helper.core_specs(core)
        if not specs or not (core / "specs/Lib.antt").is_file() or not (core / "proofs/Lib.antt").is_file():
            raise RuntimeError("Missing complete core source/spec/proof trees")
        logic = helper.make_logic(args.source, work)
        manifest = work / "logic.hashes"
        manifest_hash = verify.sha256(manifest)
        logic_sources = helper.logic_inputs(logic, manifest)
        cache = helper.tree_fingerprint(args.checked_logic)
        helper.check_reuse(prior, compiler=initial["compiler"], manifest=manifest_hash, checked_logic=cache)
        receipt.update(compiler_sha256=initial["compiler"], input_fingerprints=initial,
                       logic_hashes_sha256=manifest_hash, logic_sources=logic_sources,
                       contract_source_mappings=specs, contract_source_file_count=len(specs)//2)
        generated = {}
        protected_outputs = {}

        def check_inputs():
            helper.require_same("fixed preparation inputs", initial, fixed())
            helper.require_same("complete contract source mappings", specs, helper.core_specs(core))
            helper.require_same("complete strict proof inputs", proof_inputs,
                                verify.complete_proofs(helper, core, work / "strict-Lib.antt"))
            helper.require_same("logic manifest", manifest_hash, verify.sha256(manifest))
            helper.require_same("logic sources", logic_sources, helper.logic_inputs(logic, manifest))
            helper.require_same("receipt-bound checked logic", cache, helper.tree_fingerprint(args.checked_logic))
            for path, wanted in generated.items():
                helper.require_same("generated compiler command", wanted, path.read_bytes())
            for path, wanted in protected_outputs.items():
                helper.require_same("previously generated dependency", wanted, verify.sha256(path))

        def run(label, command, outputs):
            verify.strict(command)
            command_path = work / (label + ".command.json")
            verify.dump(command_path, command)
            generated[command_path] = command_path.read_bytes()
            check_inputs()
            unit = "rattle-core-prepare-" + label.replace("_", "-") + "-" + str(os.getpid())
            metrics_path = work / (label + ".metrics.json")
            invocation = [sys.executable, str(runner_path), "_worker", str(command_path),
                          str(metrics_path), args.resource_backend]
            if args.resource_backend == "systemd":
                invocation = ["systemd-run", "--scope", "--quiet", "--unit", unit,
                              "--property", "MemoryMax=" + str(verify.MEMORY_MAX),
                              "--property", "MemorySwapMax=0", "--property", "MemoryAccounting=yes",
                              "nice", "-n", "10", *invocation]
            row = {"name": label, "status": "running", "accepted": False, "command": command,
                   "invocation": invocation, "resource_backend": args.resource_backend, "log": label + ".log"}
            if args.resource_backend == "systemd":
                row["unit"] = unit + ".scope"
            receipt["steps"].append(row)
            verify.dump(receipt_path, receipt)
            start = time.monotonic()
            timed_out = False
            peak = 0
            cgroup = Path("/sys/fs/cgroup/system.slice") / (unit + ".scope")
            with (work / row["log"]).open("w") as log:
                process = verify.launch_worker(invocation, log, args.resource_backend)
                if args.resource_backend == "rlimit-as-supervised":
                    row["worker_parent_death_signal_checked_before_exec"] = signal.SIGKILL
                while process.poll() is None:
                    if args.resource_backend == "systemd":
                        try:
                            peak = max(peak, int((cgroup / "memory.peak").read_text()))
                        except (FileNotFoundError, ValueError):
                            pass
                    if time.monotonic() - start > args.step_timeout:
                        timed_out = True
                        if args.resource_backend == "systemd":
                            subprocess.run(["systemctl", "kill", "--kill-whom=all", "--signal=KILL",
                                            unit + ".scope"], check=False, stdout=log, stderr=log)
                        elif args.resource_backend == "rlimit-as-supervised":
                            verify.terminate_supervised_worker(process, Path(str(metrics_path) + ".live.json"))
                        else:
                            os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=30)
                        break
                    time.sleep(0.2)
            row.update(returncode=process.returncode, seconds=time.monotonic() - start, timed_out=timed_out)
            if args.resource_backend == "systemd":
                row["sampled_scope_peak_bytes"] = peak
            if metrics_path.exists():
                row["metrics"] = json.loads(metrics_path.read_text())
            check_inputs()
            row["accepted"] = (not timed_out and process.returncode == 0
                and row.get("metrics", {}).get("compiler_returncode") == 0
                and row.get("metrics", {}).get("resource_backend") == args.resource_backend
                and (args.resource_backend != "rlimit-as-supervised"
                     or row.get("metrics", {}).get("supervision", {}).get("status") == "completed")
                and all(path.is_file() and path.stat().st_size > 0 for path in outputs))
            row["status"] = "passed" if row["accepted"] else "failed"
            verify.dump(receipt_path, receipt)
            print(label + ": " + row["status"], flush=True)
            if not row["accepted"]:
                raise RuntimeError("Fresh core dependency generation failed; inspect " + str(work / row["log"]))
            for path in outputs:
                protected_outputs[path] = verify.sha256(path)
            row["output_hashes"] = {path.name: protected_outputs[path] for path in outputs}

        deps = work / "core"
        deps.mkdir()
        common = [str(args.compiler), "--crate-name", "core", "--library-crates", "core",
                  "--threads", "1", "--search-depth", "128"]
        run("core_interface", [common[0], "interface", *common[1:], "--max-type-depth", "128",
                               "--output", str(deps / "core.rti"),
                               "--codegen-output", str(deps / "core.rtc"), str(core / "src/lib.rt")],
            [deps / "core.rti", deps / "core.rtc"])
        run("core_contracts", [common[0], "contracts", *common[1:], "--max-type-depth", str(args.prepared_depth),
                               "--output", str(deps / "core.contracts"), *logic,
                               "--checked-logic", str(args.checked_logic), *specs, str(core / "src/lib.rt")],
            [deps / name for name in verify.CORE_FILES if name not in ("core.rti", "core.rtc")])
        check_inputs()
        receipt.update(status="passed", contracts_checked=True, proof_inputs_unchanged=True,
                       dependency_provenance={"version": 1, "checked_logic": cache,
                           "core_artifacts": {name: verify.sha256(deps / name) for name in verify.CORE_FILES},
                           "core_sources": initial["core_sources"]})
        verify.dump(receipt_path, receipt)
        verify.load_prepared_receipt(receipt_path, expected_depth=args.prepared_depth)
        print("fresh core dependencies: passed", flush=True)
    except BaseException as error:
        receipt.update(status="failed", contracts_checked=False, full_core_proved=False,
                       error=type(error).__name__ + ": " + str(error))
        verify.dump(receipt_path, receipt)
        raise


if __name__ == "__main__":
    main()
