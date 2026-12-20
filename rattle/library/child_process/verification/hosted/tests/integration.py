#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Test the linked monitor with real child processes, then host.c with fault controls."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def change_signals():
    signals = {signal.SIGTERM, signal.SIGPIPE, signal.SIGINT}
    for sig in signals:
        signal.signal(sig, signal.SIG_IGN)
    signal.pthread_sigmask(signal.SIG_BLOCK, signals)


def ignore_sigchld():
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)


def check_monitor(app, child, wd):
    rows = {}

    def check(name, args, expected, stdout=b"", stderr=None, **options):
        started = time.monotonic()
        proc = subprocess.run([str(app), *args], cwd=wd, capture_output=True,
                              timeout=10, **options)
        duration = time.monotonic() - started
        require(proc.returncode == expected, f"{name} status {proc.returncode} {proc.stderr!r}")
        if stdout is not None:
            require(proc.stdout == stdout, f"{name} stdout {proc.stdout[:120]!r}")
        if stderr is not None:
            require(stderr in proc.stderr, f"{name} stderr {proc.stderr!r}")
        rows[name] = {"status": proc.returncode, "seconds": round(duration, 4)}
        return proc, duration

    usage = b"Usage: monitor SECONDS /absolute/path [literal-argument ...]"
    check("empty-command", [], 2, stderr=usage)
    check("missing-program", ["1"], 2, stderr=usage)
    for name, value in [
            ("zero", "0"), ("negative", "-1"), ("empty", ""),
            ("overflow", "18446744073709551616"), ("whitespace", " 1"),
            ("fractional", "0.1"), ("trailing", "1x")]:
        check("usage-" + name, [value, "/bin/true"], 2, stderr=usage)
    check("relative", ["1", "true"], 125, stderr=b"errno 22\n")
    check("missing", ["1", wd / "missing-program"], 125, stderr=b"errno 2\n")
    check("directory", ["1", wd], 125, stderr=b"errno 13\n")
    check("true", ["1", "/bin/true"], 0)
    check("false", ["1", "/bin/false"], 1)
    check("plus-and-leading-zeroes", ["+0001", "/bin/true"], 0)
    check("max-limit", ["18446744073709551615", "/bin/true"], 0)
    for code in (2, 42, 124, 125, 128, 255):
        check("return-" + str(code), ["1", child, "return", str(code)], code)
    check("terminated-by-signal", ["1", child, "signal"], 143)
    literal = ["", "whitespace  tabs\t", "*", "--dash", "$(touch INJECTED)",
               "quote'\"", "line\nbreak", "café 你好", "; /bin/false", ""]
    expected = b"".join(item.encode("utf-8") + b"\0" for item in literal)
    check("literal-arguments", ["1", child, "args", *literal], 0, stdout=expected)
    require(not (wd / "INJECTED").exists(), "shell interpolation detected")
    check("argv-limit", ["1", child, "count", *([""] * 4094)], 0, stdout=b"4096\n")
    check("argv-too-many", ["1", child, "count", *([""] * 4095)], 125, stderr=b"errno 7\n")
    with open(os.devnull, "rb") as f:
        check("signal-reset-fd-closure-empty-env", ["1", child, "probe", str(f.fileno())],
              0, stdout=b"isolated\n", env={"MONITOR_TEST": "must-not-pass"},
              pass_fds=(f.fileno(),), preexec_fn=change_signals)
    check("sigchld-policy-refused", ["1", "/bin/true"], 125,
          stderr=b"errno 95\n", preexec_fn=ignore_sigchld)
    check("periodic-report", ["3", "/bin/sleep", "1.15"], 0, stderr=b"Child running for 1 s")
    deadline = b"Deadline reached after 1 s. Requesting termination."
    _, duration = check("sleep-timeout", ["1", "/bin/sleep", "5"], 124, stderr=deadline)
    require(0.98 <= duration < 4.5, "deadline outside smoke-test range")
    for behavior in ("graceful", "stubborn"):
        proc, duration = check(behavior, ["1", child, behavior], 124,
                               stdout=None, stderr=deadline)
        markers = proc.stdout.splitlines()
        require(len(markers) == 2 and markers[0].startswith(b"pid=") and markers[1] == b"term",
                f"{behavior} failed to record exactly one SIGTERM: {markers!r}")
        pid = int(markers[0].split(b"=")[1])
        require(not Path(f"/proc/{pid}").exists(), f"{behavior} child was not reaped")
        require((1.48 if behavior == "stubborn" else 0.98) <= duration < 4.5,
                f"{behavior} grace period or escalation failed")
        rows[behavior].update(term_observed=True, child_gone=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("app", type=Path)
    p.add_argument("--library", type=Path, default=HERE.parent.parent)
    p.add_argument("--cc", default=os.environ.get("CC", "cc"))
    p.add_argument("--ubsan", action="store_true",
                   help="also instrument the isolated host fault runner for undefined behavior")
    args = p.parse_args()
    app = args.app.resolve()
    lib = args.library.resolve()
    sources = [HERE / "integration.py", HERE / "child.c", HERE / "host_faults.c",
               HERE.parent / "host.c", lib / "linux.c", lib / "abi.h"]
    source_digests = {f.name: digest(f) for f in sources}
    app_digest = digest(app)
    controls = ["bad-spawn", "bad-wait", "wait-echild", "stop-echild", "bad-stop",
                "bad-reap", "tls", "fd-zero", "missing-fd"]
    with tempfile.TemporaryDirectory(prefix="rattle-monitor-") as d:
        wd = Path(d)
        child = wd / "child"
        faults = wd / "host-faults"
        flags = [args.cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"]
        subprocess.run([*flags, HERE / "child.c", "-o", child], check=True)
        if args.ubsan:
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        subprocess.run([*flags, "-pthread", "-I", lib, HERE / "host_faults.c",
                        HERE.parent / "host.c", "-o", faults], check=True)
        results = check_monitor(app, child, wd)
        for test in controls:
            proc = subprocess.run([faults, "1", "/bin/true", test], cwd=wd,
                                  timeout=5, capture_output=True)
            require(proc.returncode == 0, f"host fault {test}: {proc.stderr!r}")
    require(app_digest == digest(app), "monitor changed during integration checks")
    require(source_digests == {f.name: digest(f) for f in sources}, "sources changed")
    receipt = {"monitor_sha256": app_digest, "source_sha256": source_digests,
               "live": results, "host_fault_controls": controls, "host_ubsan": args.ubsan,
               "tests_passed": len(results) + len(controls),
               "compiler": subprocess.check_output([args.cc, "--version"], text=True).splitlines()[0]}
    print(json.dumps(receipt, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
