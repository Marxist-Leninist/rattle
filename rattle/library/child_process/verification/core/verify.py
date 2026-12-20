#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Attempt core's complete theorem and typing, with no selection or exclusions.

Reuse is permitted only for exact inputs bound by a successful lifecycle receipt
or this directory's distinct fresh-core-dependency preparation receipt.
The compiler is serial. The default backend uses a 5 GiB, no-swap systemd scope;
the portable backends use real per-process RLIMIT_AS limits. The explicitly
supervised backend uses 16 GiB plus sampled software resource supervision.
All input binding is by before/after byte observations, not immutable snapshots.
This is a core MIR theorem attempt, not a compiler, FFI, or Linux theorem.
"""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time


UPSTREAM_EXCLUSIONS = ["slice-disjoint-unproved"]
CORE_SOURCE_DIRS = ("src", "specs", "lemmas", "proofs", "strict")
FORBIDDEN = {
    "--sliced", "--only", "--unproved-module", "--trial", "--no-callees",
    "--unproved", "--axiom", "--untracked",
}
MEMORY_MAX = 5 * 1024**3
ADDRESS_SPACE_MAX = 8 * 1024**3
SUPERVISED_ADDRESS_SPACE_MAX = 16 * 1024**3
RSS_THRESHOLD = 15 * 1024**3 // 2
HOST_MEMORY_FLOOR = 1024**3
DISK_FREE_FLOOR = 1024**3
POLL_SECONDS = 0.05
LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.prctl.restype = ctypes.c_int
LIBC.prctl.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
CORE_FILES = (
    "core.rti", "core.rtc", "core.contracts", "core.contracts.below",
    "core.contracts.layouts", "core.contracts.records",
)
PREPARED_SCOPE = "fresh_core_interface_and_contracts_given_receipt_bound_checked_logic"


def option(command, flag):
    """Require one explicit option, rather than interpreting ambiguous receipts."""
    positions = [i for i, arg in enumerate(command) if arg == flag or arg.startswith(flag + "=")]
    if len(positions) != 1:
        raise RuntimeError("Expected exactly one " + flag)
    index = positions[0]
    if command[index] != flag:
        return command[index].split("=", 1)[1]
    if index + 1 >= len(command):
        raise RuntimeError("Missing value for " + flag)
    return command[index + 1]


def load_prepared_receipt(path, *, expected_depth=2):
    if type(expected_depth) is not int or expected_depth not in (2, 128):
        raise RuntimeError("Unsupported prepared depth")
    data = Path(path).read_bytes()
    prior = json.loads(data)
    if (not isinstance(prior, dict) or prior.get("status") != "passed"
            or prior.get("scope") != PREPARED_SCOPE
            or prior.get("proof_inputs_unchanged") is not True
            or prior.get("contracts_checked") is not True
            or prior.get("full_core_proved") is not False
            or prior.get("axioms_added") != []
            or prior.get("excluded_modules") != []):
        raise RuntimeError("Expected a successful, distinct fresh core dependency receipt")
    if prior.get("configuration") != {"interface_max_type_depth": 128,
                                       "contracts_max_type_depth": expected_depth,
                                       "theorem_minimum_type_depth": expected_depth,
                                       "typing_max_type_depth": 128,
                                       "search_depth": 128}:
        raise RuntimeError("Unsupported core preparation configuration")
    steps = prior.get("steps")
    if (not isinstance(steps, list)
            or [step.get("name") for step in steps if isinstance(step, dict)]
                != ["core_interface", "core_contracts"]):
        raise RuntimeError("Fresh core receipt lacks exact preparation steps")
    for step, depth, action in zip(steps, (128, expected_depth), ("interface", "contracts")):
        if (step.get("accepted") is not True or step.get("status") != "passed"
                or step.get("timed_out") is not False or step.get("returncode") != 0
                or step.get("metrics", {}).get("compiler_returncode") != 0
                or step.get("resource_backend") not in ("systemd", "rlimit-as", "rlimit-as-supervised")
                or step.get("metrics", {}).get("resource_backend") != step.get("resource_backend")):
            raise RuntimeError("Fresh core dependency step did not succeed")
        if (step.get("resource_backend") == "rlimit-as-supervised"
                and step.get("metrics", {}).get("supervision", {}).get("status") != "completed"):
            raise RuntimeError("Fresh core dependency supervision did not complete")
        command = step.get("command", [])
        strict(command)
        if any(arg.split("=", 1)[0] in {"--feature", "--edition", "--env", "--no-debug-assertions"}
               for arg in command):
            raise RuntimeError("Unsupported core preparation source configuration")
        if (len(command) < 2 or command[1] != action
                or option(command, "--crate-name") != "core"
                or option(command, "--library-crates") != "core"
                or option(command, "--max-type-depth") != str(depth)
                or option(command, "--search-depth") != "128"):
            raise RuntimeError("Fresh core dependency command/configuration mismatch")
    provenance = prior.get("dependency_provenance")
    if (not isinstance(provenance, dict) or provenance.get("version") != 1
            or set(provenance.get("core_artifacts", {})) != set(CORE_FILES)
            or not isinstance(provenance.get("checked_logic"), dict)
            or set(provenance.get("core_sources", {})) != set(CORE_SOURCE_DIRS)):
        raise RuntimeError("Fresh core receipt lacks dependency provenance")
    expected_outputs = provenance["core_artifacts"]
    for step, names in zip(steps, (CORE_FILES[:2], CORE_FILES[2:])):
        if step.get("output_hashes") != {name: expected_outputs[name] for name in names}:
            raise RuntimeError("Fresh core receipt output binding mismatch")
    return prior, hashlib.sha256(data).hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def core_sources(helper, core):
    """Use the lifecycle runner's tree convention, including its strict overlay."""
    return {
        name: ({"missing": True} if not (core / name).exists() and not (core / name).is_symlink()
               else helper.tree_fingerprint(core / name))
        for name in CORE_SOURCE_DIRS
    }


def complete_proofs(helper, core, staged_root):
    """Bind every logical proof name, including the actual staged root and raw answers."""
    root = core / "proofs"
    intended = helper.strict_proof_root((root / "Lib.antt").read_bytes())
    helper.require_same("strict proof root", intended, staged_root.read_bytes())
    args = helper.core_proofs(core, staged_root)
    sources = {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*.antt"))}
    sources["Lib.antt"] = staged_root
    if "RawAlignment.antt" in sources:
        raise RuntimeError("Ambiguous raw alignment proof name")
    sources["RawAlignment.antt"] = core / "strict/RawAlignment.antt"
    expected = [word for name, path in sources.items() for word in ("--antt", name + "=" + str(path))]
    helper.require_same("complete strict proof-file mappings", expected, args)
    return args, {name: sha256(path) for name, path in sources.items()}


def stage_complete_proofs(helper, core, work):
    staged_root = work / "strict-Lib.antt"
    with staged_root.open("xb") as out:
        out.write(helper.strict_proof_root((core / "proofs/Lib.antt").read_bytes()))
    return complete_proofs(helper, core, staged_root)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def strict(command):
    denied = [arg for arg in command if arg.split("=", 1)[0] in FORBIDDEN]
    if denied:
        raise RuntimeError("A complete core theorem cannot use " + ", ".join(denied))
    if option(command, "--threads") != "1":
        raise RuntimeError("This runner requires exactly one compiler thread")


def cgroup_metrics():
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            root = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
            answer = {"path": str(root)}
            for name in ("memory.peak", "memory.max", "memory.swap.max", "memory.events"):
                path = root / name
                if path.exists():
                    value = path.read_text().strip()
                    answer[name] = int(value) if value.isdecimal() else value
            return answer
    return {"error": "Unified cgroup unavailable"}


def system_observation(work):
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = fields["MemAvailable"].split()
    if len(available) != 2 or available[1] != "kB":
        raise RuntimeError("Cannot measure host MemAvailable in bytes")
    filesystem = os.statvfs(work)
    return {"host_mem_available_bytes": int(available[0]) * 1024,
            "disk_available_bytes": filesystem.f_bavail * filesystem.f_frsize}


def process_observation(pid):
    root = Path("/proc") / str(pid)
    fields = dict(line.split(":", 1) for line in (root / "status").read_text().splitlines() if ":" in line)
    result = {"pid": int(fields["Pid"]), "parent_pid": int(fields["PPid"])}
    for field, name in (("VmRSS", "rss_bytes"), ("VmSize", "virtual_bytes")):
        value = fields.get(field, "0 kB").split()
        if len(value) != 2 or value[1] != "kB":
            raise RuntimeError("Cannot measure compiler " + field)
        result[name] = int(value[0]) * 1024
    # The command name can contain spaces and parentheses. The remaining words
    # start at stat field 3; process start time is field 22.
    result["start_time_ticks"] = (root / "stat").read_text().rpartition(")")[2].split()[19]
    return result


def stop_owned_group(process):
    """The caller created this child with start_new_session=True.

    Do not poll/reap a possibly exited leader before signalling: its unreaped
    PID cannot be recycled between this ownership decision and killpg.
    """
    if process.returncode is not None:
        return process.returncode
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        # Keep an exited leader unreaped until the final group signal. Its PID
        # cannot be recycled, and TERM-resistant descendants are killed even
        # when the leader exits promptly.
        if os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
            break
        time.sleep(0.01)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return process.wait(timeout=3)


def parent_death_sigkill(expected_parent):
    """Linux child pre-exec hook; this worker is single-threaded.

    PDEATHSIG applies to the direct compiler process, not a whole process tree.
    The parent check closes the death-before-prctl race. Orderly stops signal the
    separately owned compiler group, including descendants that remain in it.
    """
    if LIBC.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG failed")
    actual = ctypes.c_int()
    if LIBC.prctl(2, ctypes.addressof(actual), 0, 0, 0) != 0 or actual.value != signal.SIGKILL:
        raise RuntimeError("PR_GET_PDEATHSIG did not confirm SIGKILL")
    if os.getppid() != expected_parent:
        os.kill(os.getpid(), signal.SIGKILL)


def supervised_run(command, work, live_path):
    """Sample this compiler's RSS; this is not a hard RSS/cgroup guarantee."""
    info = {
        "mechanism": "sampled_software_supervision",
        "status": "starting", "stop_reason": None,
        "compiler_rss_threshold_bytes": RSS_THRESHOLD,
        "host_mem_available_floor_bytes": HOST_MEMORY_FLOOR,
        "work_filesystem_available_floor_bytes": DISK_FREE_FLOOR,
        "poll_interval_seconds": POLL_SECONDS,
        "scope": "compiler-process RSS and host/filesystem observations; scheduling may delay samples; not a hard RSS or cgroup cap",
        "sample_count": 0, "sampled_peak_rss_bytes": 0, "sampled_peak_virtual_bytes": 0,
        "maximum_observed_sample_interval_seconds": 0,
        "worker_pid": os.getpid(),
    }
    process = None
    requested_signal = []
    old_handlers = {}

    def checkpoint():
        temporary = live_path.with_name(live_path.name + ".tmp")
        dump(temporary, info)
        os.replace(temporary, live_path)

    def observe_system():
        current = system_observation(work)
        for key in ("host_mem_available_bytes", "disk_available_bytes"):
            minimum = "minimum_" + key
            info[minimum] = min(info.get(minimum, current[key]), current[key])
        if current["host_mem_available_bytes"] < HOST_MEMORY_FLOOR:
            return "host_mem_available_below_floor"
        if current["disk_available_bytes"] < DISK_FREE_FLOOR:
            return "work_filesystem_available_below_floor"
        return None

    try:
        reason = observe_system()
        if reason:
            info.update(status="not_started", stop_reason=reason, compiler_started=False)
            checkpoint()
            return None, info
        for number in (signal.SIGTERM, signal.SIGINT):
            old_handlers[number] = signal.getsignal(number)
            signal.signal(number, lambda number, frame: requested_signal.append(number))
        expected_parent = os.getpid()
        process = subprocess.Popen(command, start_new_session=True,
                                   preexec_fn=lambda: parent_death_sigkill(expected_parent))
        info.update(status="running", compiler_started=True, compiler_pid=process.pid,
                    compiler_process_group=process.pid,
                    parent_death_signal=signal.SIGKILL,
                    parent_death_signal_checked_before_exec=True,
                    parent_death_signal_scope="direct compiler process; orderly shutdown also signals its owned process group")
        first = process_observation(process.pid)
        info["compiler_start_time_ticks"] = first["start_time_ticks"]
        checkpoint()
        previous = None
        last_checkpoint = time.monotonic()
        while os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
            sample_time = time.monotonic()
            if previous is not None:
                info["maximum_observed_sample_interval_seconds"] = max(
                    info["maximum_observed_sample_interval_seconds"], sample_time - previous)
            previous = sample_time
            reason = "worker_signal_" + str(requested_signal[0]) if requested_signal else observe_system()
            if not reason:
                try:
                    observed = process_observation(process.pid)
                except FileNotFoundError:
                    if os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                        break
                    raise
                if observed["start_time_ticks"] != info["compiler_start_time_ticks"]:
                    raise RuntimeError("Compiler process identity changed")
                info["sample_count"] += 1
                info["sampled_peak_rss_bytes"] = max(info["sampled_peak_rss_bytes"], observed["rss_bytes"])
                info["sampled_peak_virtual_bytes"] = max(info["sampled_peak_virtual_bytes"], observed["virtual_bytes"])
                info["latest_sample"] = {**observed, "seconds_monotonic": sample_time}
                if observed["rss_bytes"] >= RSS_THRESHOLD:
                    reason = "compiler_rss_threshold_reached"
            if reason:
                info.update(status="stopped", stop_reason=reason)
                checkpoint()
                stop_owned_group(process)
                break
            if sample_time - last_checkpoint >= 0.5:
                checkpoint()
                last_checkpoint = sample_time
            time.sleep(max(0, POLL_SECONDS - (time.monotonic() - sample_time)))
        returncode = stop_owned_group(process)
        info["owned_group_cleanup_before_reap"] = True
        final_reason = observe_system()
        if info["stop_reason"] is None and requested_signal:
            info.update(status="stopped", stop_reason="worker_signal_" + str(requested_signal[0]))
        if info["stop_reason"] is None and final_reason:
            info.update(status="stopped", stop_reason=final_reason)
        if info["stop_reason"] is None:
            info["status"] = "completed"
        info["compiler_returncode"] = returncode
        checkpoint()
        return returncode, info
    except BaseException as error:
        info.update(status="stopped", stop_reason="supervision_error",
                    error=type(error).__name__ + ": " + str(error))
        if process is not None:
            stop_owned_group(process)
            info["compiler_returncode"] = process.returncode
        checkpoint()
        return (process.returncode if process is not None else None), info
    finally:
        if process is not None and process.returncode is None:
            stop_owned_group(process)
        for number, handler in old_handlers.items():
            signal.signal(number, handler)


def terminate_supervised_worker(process, _live_path):
    """Ask for cleanup, then signal only this directly owned worker group.

    The outer driver does not pin the compiler PID and must never use a sampled
    compiler PID/PGID as signal authority. Its own worker remains unreaped here;
    killing that worker triggers the verified direct-compiler PDEATHSIG path.
    """
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=4)
        return
    except subprocess.TimeoutExpired:
        pass
    if process.returncode is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=30)


def launch_worker(invocation, output, backend):
    options = {}
    if backend == "rlimit-as-supervised":
        expected_parent = os.getpid()
        options["preexec_fn"] = lambda: parent_death_sigkill(expected_parent)
    return subprocess.Popen(invocation, stdout=output, stderr=subprocess.STDOUT,
                            start_new_session=True, **options)


def worker(command_file, metrics_file, backend="systemd"):
    """Enforce the selected real resource mechanism and preserve child results."""
    command = json.loads(Path(command_file).read_text())
    strict(command)
    if backend == "systemd":
        before = cgroup_metrics()
        if before.get("memory.max") != MEMORY_MAX or before.get("memory.swap.max") != 0:
            raise RuntimeError("The promised systemd resource limits are not active")
        limits = {"mechanism": "cgroup_v2", "memory.max": MEMORY_MAX, "memory.swap.max": 0}
    elif backend in ("rlimit-as", "rlimit-as-supervised"):
        address_limit = SUPERVISED_ADDRESS_SPACE_MAX if backend == "rlimit-as-supervised" else ADDRESS_SPACE_MAX
        resource.setrlimit(resource.RLIMIT_AS, (address_limit, address_limit))
        actual = resource.getrlimit(resource.RLIMIT_AS)
        if actual != (address_limit, address_limit):
            raise RuntimeError("The promised RLIMIT_AS is not active")
        os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
        limits = {
            "mechanism": "RLIMIT_AS", "soft_bytes": actual[0], "hard_bytes": actual[1],
            "scope": "per-process virtual address space, inherited by the compiler; not an RSS or cgroup limit",
        }
    else:
        raise RuntimeError("Unknown resource backend")
    start = time.monotonic()
    supervision = None
    if backend == "rlimit-as-supervised":
        returncode, supervision = supervised_run(
            command, Path(command_file).parent, Path(str(metrics_file) + ".live.json"))
    else:
        returncode = subprocess.run(command, check=False).returncode
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    metrics = {
        "resource_backend": backend, "limits_enforced": limits,
        "worker_nice": os.getpriority(os.PRIO_PROCESS, 0),
        "compiler_returncode": returncode,
        "seconds": time.monotonic() - start,
        "child_peak_rss_kib": usage.ru_maxrss,
        "child_peak_rss_bytes": usage.ru_maxrss * 1024,
        "peak_rss_measurement": "Linux getrusage(RUSAGE_CHILDREN).ru_maxrss; maximum child RSS, not a process-tree sum",
    }
    if backend == "systemd":
        metrics["cgroup"] = cgroup_metrics()
    if supervision is not None:
        supervision["child_peak_rss_bytes_from_wait"] = usage.ru_maxrss * 1024
        if supervision["status"] == "completed" and usage.ru_maxrss * 1024 >= RSS_THRESHOLD:
            supervision.update(status="completed_above_rss_threshold",
                               stop_reason="peak_rss_threshold_detected_after_exit")
        metrics["supervision"] = supervision
    dump(metrics_file, metrics)
    if returncode is None or (supervision is not None and supervision["status"] != "completed"):
        return 125
    return returncode if returncode >= 0 else 128 - returncode


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiler", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--checked-logic", type=Path, required=True)
    p.add_argument("--core-artifacts", type=Path, required=True)
    reuse = p.add_mutually_exclusive_group(required=True)
    reuse.add_argument("--reuse-receipt", type=Path,
                       help="Successful lifecycle receipt for existing dependencies")
    reuse.add_argument("--prepared-receipt", type=Path,
                       help="Successful distinct receipt produced by prepare.py")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--step-timeout", type=int, default=7200)
    p.add_argument("--resource-backend", choices=("systemd", "rlimit-as", "rlimit-as-supervised"), default="systemd")
    p.add_argument("--input-helper", type=Path,
                   help="Use the unchanged lifecycle input helper from a relocated verified bundle")
    p.add_argument("--prepared-depth", type=int, choices=(2,128),
                   help="Require matching prepared contracts and theorem depth (default 2)")
    args = p.parse_args()
    if args.prepared_depth is not None and not args.prepared_receipt:
        p.error("--prepared-depth requires --prepared-receipt")
    return args


def main():
    args = arguments()
    if args.step_timeout < 1:
        raise ValueError("Timeout must be positive")
    args.compiler = args.compiler.resolve(strict=True)
    args.source = args.source.resolve(strict=True)
    args.checked_logic = args.checked_logic.resolve(strict=True)
    args.core_artifacts = args.core_artifacts.resolve(strict=True)
    dependency_receipt = (args.prepared_receipt or args.reuse_receipt).resolve(strict=True)
    work = args.work_dir.resolve()
    if work.exists():
        raise RuntimeError("Use a new work directory; existing caches are never overwritten")
    work.mkdir(parents=True, mode=0o700)
    receipt_path = work / "receipt.json"
    receipt = {
        "status": "running",
        "scope": "complete_core_theorem_and_typing_attempt",
        "compiler_threads": 1,
        "resource_backend": args.resource_backend,
        "nice": 10,
        "upstream_excluded_modules": UPSTREAM_EXCLUSIONS,
        "excluded_modules": [],
        "sliced": False,
        "only": None,
        "trial": False,
        "axioms_added": [],
        "input_binding_scope": "before/after byte observations, not an immutable execution snapshot",
        "compiler_native_correctness_proved": False,
        "ffi_or_linux_proved": False,
        "full_core_proved": False,
        "steps": [],
    }
    if args.resource_backend == "systemd":
        receipt.update(systemd_memory_max_bytes=MEMORY_MAX, systemd_memory_swap_max_bytes=0)
    else:
        address_limit = SUPERVISED_ADDRESS_SPACE_MAX if args.resource_backend == "rlimit-as-supervised" else ADDRESS_SPACE_MAX
        receipt.update(address_space_soft_limit_bytes=address_limit,
                       address_space_hard_limit_bytes=address_limit,
                       resource_limit_scope="RLIMIT_AS per-process virtual address space; no cgroup or RSS cap claimed")
        if args.resource_backend == "rlimit-as-supervised":
            receipt["sampled_supervision"] = {
                "compiler_rss_threshold_bytes": RSS_THRESHOLD,
                "host_mem_available_floor_bytes": HOST_MEMORY_FLOOR,
                "work_filesystem_available_floor_bytes": DISK_FREE_FLOOR,
                "poll_interval_seconds": POLL_SECONDS,
                "scope": "sampled software supervision, not a hard RSS/cgroup cap",
            }
    dump(receipt_path, receipt)
    helper_path = (args.input_helper.resolve(strict=True) if args.input_helper is not None
                   else Path(__file__).resolve().parent.parent / "rattle_lifecycle/verify.py")
    try:
        helper_hash = sha256(helper_path)
        spec = importlib.util.spec_from_file_location("lifecycle_proof_inputs", helper_path)
        helper = importlib.util.module_from_spec(spec)
        # Avoid creating a cache in the repository merely to import its helpers.
        sys.dont_write_bytecode = True
        spec.loader.exec_module(helper)
        helper.require_same("input helper at import", helper_hash, sha256(helper_path))
        if args.prepared_receipt:
            prior, prior_hash = load_prepared_receipt(dependency_receipt,
                                                      expected_depth=args.prepared_depth or 2)
        else:
            prior, prior_hash = helper.load_reuse_receipt(dependency_receipt)
        receipt["dependency_receipt"] = {
            "path": str(dependency_receipt), "sha256": prior_hash,
            "scope": prior["scope"],
        }
        core = args.source / "rattle/library/core"
        proofs, proof_files = stage_complete_proofs(helper, core, work)
        receipt["proof_files"] = proof_files
        receipt["raw_alignment_overlay"] = True
        receipt["strict_root_sha256"] = proof_files["Lib.antt"]
        if args.prepared_receipt:
            helper.require_same("prepared strict proof inputs", prior.get("proof_files"), proof_files)
        contract_steps = [s for s in prior["steps"] if s.get("name") == "core_contracts"]
        if len(contract_steps) != 1:
            raise RuntimeError("Reuse receipt must identify the exact core contracts command")
        contract_command = contract_steps[0]["command"]
        unsupported = FORBIDDEN | {"--feature", "--edition", "--env", "--no-debug-assertions"}
        if any(arg.split("=", 1)[0] in unsupported for arg in contract_command):
            raise RuntimeError("Unsupported or weakened core contracts configuration")
        limits = []
        for index, arg in enumerate(contract_command):
            if arg.startswith("--max-") or arg == "--search-depth":
                limits += [arg, contract_command[index + 1]]
        receipt["inherited_limit_flags"] = limits
        receipt["type_depth"] = (
            int(limits[limits.index("--max-type-depth") + 1])
            if "--max-type-depth" in limits else {"compiler_default": 128}
        )
        typing_limits = list(limits)
        if args.prepared_receipt:
            typing_limits[typing_limits.index("--max-type-depth") + 1] = "128"
            receipt["theorem_minimum_type_depth"] = args.prepared_depth or 2
            receipt["typing_max_type_depth"] = 128
        receipt["typing_limit_flags"] = typing_limits

        def fixed():
            lock = args.source / "rattle/logic/linux/table/model.lock"
            return {
                "compiler": sha256(args.compiler),
                "verifier": sha256(__file__),
                "input_helper": sha256(helper_path),
                "dependency_receipt": sha256(dependency_receipt),
                "build_manifest": sha256(args.source / "rattle/bazel/BUILD.bazel"),
                "call_table_lock": sha256(lock),
                "call_table_sources": {
                    line.split()[1]: sha256(args.source / "x86-model" / line.split()[1])
                    for line in lock.read_text().splitlines()
                },
                "core_sources": core_sources(helper, core),
            }

        initial = fixed()
        helper.require_same("loaded input helper", helper_hash, initial["input_helper"])
        logic = helper.make_logic(args.source, work)
        manifest = work / "logic.hashes"
        manifest_hash = sha256(manifest)
        logic_sources = helper.logic_inputs(logic, manifest)
        cache = helper.tree_fingerprint(args.checked_logic)
        artifacts = {name: sha256(args.core_artifacts / name) for name in CORE_FILES}
        helper.check_reuse(
            prior, compiler=initial["compiler"], manifest=manifest_hash,
            checked_logic=cache, core_artifacts=artifacts, core_sources=initial["core_sources"],
        )
        receipt["input_fingerprints"] = initial
        receipt["logic_sources"] = logic_sources
        receipt["logic_hashes_sha256"] = manifest_hash
        receipt["dependency_provenance"] = {"checked_logic": cache, "core_artifacts": artifacts,
                                            "core_sources": initial["core_sources"]}
        receipt["proof_source_file_count"] = len(proof_files)
        generated = {}

        def check_inputs():
            helper.require_same("fixed inputs", initial, fixed())
            helper.require_same("complete proof-file mappings", (proofs, proof_files),
                                complete_proofs(helper, core, work / "strict-Lib.antt"))
            helper.require_same("logic manifest", manifest_hash, sha256(manifest))
            helper.require_same("logic sources", logic_sources, helper.logic_inputs(logic, manifest))
            helper.require_same("checked logic", cache, helper.tree_fingerprint(args.checked_logic))
            helper.require_same("core artifacts", artifacts,
                                {name: sha256(args.core_artifacts / name) for name in CORE_FILES})
            for path, wanted in generated.items():
                helper.require_same("generated compiler command", wanted, path.read_bytes())

        common = [str(args.compiler), "--crate-name", "core", "--library-crates", "core",
                  "--threads", "1", *logic, "--checked-logic", str(args.checked_logic), *limits]
        typing_common = [str(args.compiler), "--crate-name", "core", "--library-crates", "core",
                         "--threads", "1", *logic, "--checked-logic", str(args.checked_logic), *typing_limits]

        def run(label, command, output):
            strict(command)
            command_path = work / (label + ".command.json")
            dump(command_path, command)
            generated[command_path] = command_path.read_bytes()
            check_inputs()
            unit = "rattle-core-" + label.replace("_", "-") + "-" + str(os.getpid())
            metrics_path = work / (label + ".metrics.json")
            invocation = [sys.executable, str(Path(__file__).resolve()), "_worker",
                          str(command_path), str(metrics_path), args.resource_backend]
            if args.resource_backend == "systemd":
                invocation = [
                    "systemd-run", "--scope", "--quiet", "--unit", unit,
                    "--property", "MemoryMax=" + str(MEMORY_MAX),
                    "--property", "MemorySwapMax=0", "--property", "MemoryAccounting=yes",
                    "nice", "-n", "10", *invocation,
                ]
            row = {"name": label, "status": "running", "command": command,
                   "invocation": invocation, "resource_backend": args.resource_backend,
                   "log": label + ".log", "accepted": False}
            if args.resource_backend == "systemd":
                row["unit"] = unit + ".scope"
            receipt["steps"].append(row)
            dump(receipt_path, receipt)
            start = time.monotonic()
            peak = 0
            timed_out = False
            cgroup = Path("/sys/fs/cgroup/system.slice") / (unit + ".scope")
            with (work / row["log"]).open("w") as log:
                process = launch_worker(invocation, log, args.resource_backend)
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
                            terminate_supervised_worker(process, Path(str(metrics_path) + ".live.json"))
                        else:
                            os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=30)
                        break
                    time.sleep(0.2)
            row.update(returncode=process.returncode, seconds=time.monotonic() - start,
                       timed_out=timed_out)
            if args.resource_backend == "systemd":
                row["sampled_scope_peak_bytes"] = peak
            if metrics_path.exists():
                row["metrics"] = json.loads(metrics_path.read_text())
            check_inputs()
            row["accepted"] = (
                not timed_out and process.returncode == 0
                and row.get("metrics", {}).get("compiler_returncode") == 0
                and row.get("metrics", {}).get("resource_backend") == args.resource_backend
                and (args.resource_backend != "rlimit-as-supervised"
                     or row.get("metrics", {}).get("supervision", {}).get("status") == "completed")
                and output.is_file() and output.stat().st_size > 0
            )
            row["status"] = "passed" if row["accepted"] else "failed"
            dump(receipt_path, receipt)
            print(label + ": " + row["status"], flush=True)
            if not row["accepted"]:
                raise RuntimeError("Complete core proof step failed; inspect " + str(work / row["log"]))
            row["output_sha256"] = sha256(output)

        theorem = work / "core.theorem"
        typing = work / "core.typing"
        run("core_theorem", [common[0], "theorem", *common[1:], "--output", str(theorem),
                             "--contracts", str(args.core_artifacts / "core.contracts"),
                             *proofs, str(core / "src/lib.rt")], theorem)
        theorem_hash = sha256(theorem)
        run("core_typing", [typing_common[0], "typing", *typing_common[1:],
                            "--output", str(typing), str(theorem)], typing)
        check_inputs()
        helper.require_same("theorem consumed by typing", theorem_hash, sha256(theorem))
        if {s["name"] for s in receipt["steps"] if s["accepted"]} != {"core_theorem", "core_typing"}:
            raise RuntimeError("Missing full theorem or typing acceptance")
        receipt.update(status="passed", full_core_proved=True, proof_inputs_unchanged=True,
                       output_hashes={"core.theorem": theorem_hash, "core.typing": sha256(typing)})
    except BaseException as error:
        receipt.update(status="failed", full_core_proved=False,
                       error=type(error).__name__ + ": " + str(error))
        dump(receipt_path, receipt)
        raise
    dump(receipt_path, receipt)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "_worker":
        raise SystemExit(worker(sys.argv[2], sys.argv[3], sys.argv[4]))
    main()
