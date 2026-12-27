#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build launch contracts with Rattle; each invocation writes a fresh run folder.

The compiler and core paths are read-only inputs. A successful receipt records
the actual theorem, typing, and verdict process exits; it does not assert
correctness of the complete compiler, CUDA driver, or physical GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
CRATE = "rattle_softmax_launch"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True,
                    help="New, nonexistent directory for all generated artifacts")
    ap.add_argument("--source", type=Path, default=BASE / "rattle_softmax_launch.rt")
    ap.add_argument("--stage-timeout", type=int, default=600)
    args = ap.parse_args()
    if args.stage_timeout < 1:
        ap.error("stage timeout must be positive")
    out = args.output_dir.resolve()
    if out.exists():
        ap.error(f"refusing to overwrite existing output directory: {out}")

    compiler = Path(os.environ.get("RATTLE_GPU_COMPILER", "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"))
    core = Path(os.environ.get("RATTLE_GPU_CORE", "/var/tmp/rattle-gpu-full-isa-20261225/core_fma"))
    profile_path = Path(os.environ.get("RATTLE_GPU_PROFILE", "/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json"))
    host_logic = Path(os.environ.get("RATTLE_GPU_HOST_LOGIC", "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"))
    checked_logic = Path(os.environ.get("RATTLE_GPU_CHECKED_LOGIC", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"))
    logic_hashes = Path(os.environ.get("RATTLE_GPU_LOGIC_HASHES", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"))
    src = args.source.resolve()
    required = [compiler, src, profile_path, logic_hashes, BASE / "Lib.antt", BASE / "SpecLib.antt"]
    required += [core / n for n in ("core.rti", "core.rtc", "core.rto", "core.contracts", "core.theorem")]
    for path in required:
        if not path.is_file():
            ap.error(f"missing required input: {path}")
    if not checked_logic.is_dir() or not host_logic.is_dir():
        ap.error("checked logic and host logic must be existing directories")
    profile = json.loads(profile_path.read_text())
    out.mkdir(parents=True)

    # O3 reserves about 9 GiB of virtual tables; sparse address reservation is
    # different from resident memory. Actual child high-water RSS is recorded.
    limit = 12 * 1024**3
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    logic = ["--checked-logic", str(checked_logic), "--logic-hashes", str(logic_hashes)]
    for name, folder in profile["logic"]:
        logic += ["--logic", f"{name}={folder}"]
    logic += ["--logic", f"RattleLinuxHost={host_logic}"]
    common = ["--crate-name", CRATE, "--library-crates", "core"]
    interface = ["--interface", str(core / "core.rti"), "--contracts", str(core / "core.contracts")]
    specs = ["--spec", f"Lib.antt={BASE / 'SpecLib.antt'}"]
    proofs = ["--antt", f"Lib.antt={BASE / 'Lib.antt'}"]
    r = str(compiler)
    obj = out / "launch.rto"
    body = out / "launch.rtb"
    theorem = out / "launch.theorem"
    result_so = out / "rattle_softmax_launch_proved.so"
    stages = [
        ("bodies", [r, "bodies", *common, "--interface", str(core / "core.rti"), "--codegen-interface", str(core / "core.rtc"), "--output", str(body), str(src)]),
        ("object", [r, "object", "-O3", "--no-fallback", "--threads", "1", *common, "--output", str(obj), str(body)]),
        ("imports", [r, "imports", "--library", "--crate-name", CRATE, "--output", str(out / "imports.o"), str(core / "core.rto"), str(obj)]),
        ("shared-image", ["cc", "-shared", "-Wl,-z,nodelete", str(out / "imports.o"), "-pthread", "-o", str(out / "base.so")]),
        ("theorem", [r, "theorem", "--threads", "1", *common, *interface, *logic, *specs, *proofs, "--output", str(theorem), str(src)]),
        ("typing", [r, "typing", "--threads", "1", *common, *interface, *logic, "--output", str(out / "launch.typing"), str(theorem)]),
        ("verdict", [r, "verdict", "-O3", "--no-fallback", "--threads", "1", *common, *logic, "--image", str(out / "base.so"), "--output", str(result_so), str(core / "core.theorem"), str(theorem)]),
    ]
    receipt = {
        "schema": "rattle.softmax.launch.build.v1",
        "started_at_unix": time.time(),
        "status": "running",
        "compiler_sha256": sha256(compiler),
        "source_sha256": sha256(src),
        "source": str(src),
        "proof_sources": {n: sha256(BASE / n) for n in ("Lib.antt", "SpecLib.antt")},
        "core_inputs": {n: sha256(core / n) for n in ("core.rti", "core.rtc", "core.rto", "core.contracts", "core.theorem")},
        "profile_sha256": sha256(profile_path),
        "logic_hashes_sha256": sha256(logic_hashes),
        "rlimit_as_bytes": limit,
        "threads": 1,
        "steps": [],
        "boundaries": ["Existing checked core contracts are reused without rebuilding the whole core theorem.", "No CUDA driver or GPU hardware proof is claimed.", "C ABI and pointer provenance require separate verification."],
    }
    receipt_path = out / "build_receipt.json"

    def save() -> None:
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")

    save()
    for label, command in stages:
        start = time.monotonic()
        step = {"stage": label, "command": command, "returncode": None}
        try:
            res = subprocess.run(command, cwd=BASE, capture_output=True, text=True,
                                 timeout=args.stage_timeout)
            stdout, stderr = res.stdout, res.stderr
            step["returncode"] = res.returncode
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or b""
            stderr = exc.stderr or b""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            step["timed_out"] = True
        except OSError as exc:
            stdout, stderr = "", str(exc)
            step["os_error"] = str(exc)
        step["elapsed_s"] = round(time.monotonic() - start, 3)
        step["child_peak_rss_kib_cumulative"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        (out / f"{label}.stdout").write_text(stdout)
        (out / f"{label}.stderr").write_text(stderr)
        step["stdout_sha256"] = sha256(out / f"{label}.stdout")
        step["stderr_sha256"] = sha256(out / f"{label}.stderr")
        step["stdout_tail"] = stdout[-500:]
        step["stderr_tail"] = stderr[-3000:]
        receipt["steps"].append(step)
        print(f"[{label}] rc={step['returncode']} elapsed={step['elapsed_s']}s", flush=True)
        if step["returncode"] != 0:
            receipt["status"] = "failed"
            receipt["failed_stage"] = label
            receipt["finished_at_unix"] = time.time()
            save()
            print(stderr[-3500:], file=sys.stderr, flush=True)
            return 1
        save()

    if not result_so.is_file():
        receipt["status"] = "failed"
        receipt["failure"] = "verdict returned success without output library"
        save()
        return 1
    receipt["status"] = "passed"
    receipt["finished_at_unix"] = time.time()
    receipt["library_sha256"] = sha256(result_so)
    receipt["library_bytes"] = result_so.stat().st_size
    receipt["unproved_option_used"] = any("--unproved" in cmd for _, cmd in stages)
    receipt["no_fallback_requested_for_object_and_verdict"] = all("--no-fallback" in cmd for label, cmd in stages if label in ("object", "verdict"))
    axioms = result_so.with_name(result_so.name + ".axioms")
    if axioms.exists():
        receipt["axioms_file_sha256"] = sha256(axioms)
        receipt["axioms_file_text"] = axioms.read_text()
    save()
    print(json.dumps({"status": "passed", "library": str(result_so), "sha256": receipt["library_sha256"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
