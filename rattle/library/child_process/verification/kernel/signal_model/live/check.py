#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Lightweight Linux signal, scheduler observation and memory-order tests."""
import argparse
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import platform
import re
import select
import signal
import subprocess
import tempfile
import time


HERE = Path(__file__).resolve().parent


def digest(data):
    return sha256(data).hexdigest()


def check(value, why):
    if not value:
        raise ValueError(why)


def visibility(sleeper, waker):
    # A publication reaches shared memory after issue. A load of the
    # opposite word can beat a private queued publication absent a fence.
    counts = [0, 0, 0, 0]
    witness = None
    events = ("issue_state", "visible_state", "read_pending",
              "issue_pending", "visible_pending", "read_state")
    for order in itertools.permutations(events):
        i, a, d, j, b, c = map(order.index, events)
        if not (i < min(a, d) and j < min(b, c)):
            continue
        if (sleeper and a > d) or (waker and b > c):
            continue
        seen = int(b < d) + 2*int(a < c)
        counts[seen] += 1
        if not seen and witness is None:
            witness = order
    check(bool(counts[0]) == (not (sleeper and waker)), "bad visibility control")
    return {"orders": sum(counts), "missed_both": counts[0], "sleeper_only": counts[1],
            "waker_only": counts[2], "both": counts[3], "first_miss": witness}


def vectors(source):
    rows = {}
    for args, result in re.findall(r"if observed\(([0-9 ,]+)\) != ([12])", source):
        order = tuple(int(v) for v in args.split(","))
        check(order not in rows, "duplicate order")
        rows[order] = int(result)
    expected = {r: 1 if r[1] < r[3] else 2 for r in itertools.permutations(range(4))
                if r[0] < r[3] and r[1] < r[2]}
    check(rows == expected and len(rows) == 6, "Rattle event vector mismatch")
    return list(expected.values())


def wait_for_state(pid, expect_pending):
    end = time.monotonic()+2
    while time.monotonic() < end:
        values = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines())
        mask = 1 << (signal.SIGTERM-1)
        pending = (int(values["ShdPnd"], 16) | int(values["SigPnd"], 16)) & mask
        if (values["State"].split()[0] == "S" and int(values["SigBlk"], 16) & mask
                and bool(pending) == expect_pending):
            return
        time.sleep(0.001)
    raise RuntimeError("missing sleeping or pending child state")


def fatal_signal():
    # Keep a direct child sleeping in read(2), with SIGTERM masked. Address
    # the child through its own pidfd and preserve the exit for inspection.
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(w)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
            signal.alarm(5)
            os.read(r, 1)
        finally:
            os._exit(91)
    os.close(r)
    fd = None
    reaped = False
    try:
        fd = os.pidfd_open(pid)
        wait_for_state(pid, False)
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        wait_for_state(pid, True)
        mode = os.WEXITED | os.WNOWAIT
        check(os.waitid(os.P_PIDFD, fd, mode | os.WNOHANG) is None, "premature exit")
        signal.pidfd_send_signal(fd, signal.SIGKILL)
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        check(any(descriptor == fd and bits & select.POLLIN for descriptor, bits in poller.poll(2000)),
              "no pidfd readiness")
        for _ in range(2):
            info = os.waitid(os.P_PIDFD, fd, mode | os.WNOHANG)
            check(info and info.si_pid == pid and info.si_code == os.CLD_KILLED
                  and info.si_status == signal.SIGKILL, "wrong pidfd completion")
        actual, status = os.waitpid(pid, 0)
        reaped = True
        check(actual == pid and os.waitstatus_to_exitcode(status) == -signal.SIGKILL, "wrong reap")
        try:
            os.waitid(os.P_PIDFD, fd, mode | os.WNOHANG)
        except ChildProcessError:
            return True
        raise ValueError("wait succeeded after reap")
    finally:
        os.close(w)
        if fd is not None:
            os.close(fd)
        if not reaped:
            os.waitpid(pid, 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rattle_model", type=Path)
    p.add_argument("--cc", default=os.environ.get("CC", "cc"))
    args = p.parse_args()
    model = args.rattle_model.read_bytes()
    source = (HERE/"wakeup.c").read_bytes()
    expected = vectors(model.decode())
    matrix = {key: visibility(s, w) for key, s, w in [
        ("both_ordered", True, True), ("sleeper_only", True, False),
        ("waker_only", False, True), ("unfenced", False, False)]}
    runs = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = root/"wakeup.c"
        app = root/"wakeup"
        src.write_bytes(source)
        subprocess.run([args.cc, "-std=c11", "-pthread", "-Wall", "-Wextra", "-Werror", "-O2",
                        src, "-o", app], check=True)
        executable = digest(app.read_bytes())
        for _ in range(3):
            result = json.loads(subprocess.check_output([app], timeout=25))
            check(result["ordered"] == expected and result["early_read_control_neither"] is True,
                  "wrong rank witness or missed early-read control")
            check(result["neither"] == 0 and result["races"] == 4096
                  and sum(result[k] for k in ("sleeper_only", "waker_only", "both")) == 4096,
                  "unexpected visibility result")
            check(all(result[k] == 64 for k in ("pending_before_ppoll",
                                                "sleep_observed_before_signal", "racing_ppoll")),
                  "missing signal delivery")
            runs.append(result)
    kills = sum(fatal_signal() for _ in range(8))
    check(kills == 8, "incomplete process controls")
    print(json.dumps({"model_sha256":digest(model), "source_sha256":digest(source),
                      "runner_sha256":digest(Path(__file__).read_bytes()), "probe_sha256":executable,
                      "kernel":platform.release(), "architecture":platform.machine(),
                      "compiler":subprocess.check_output([args.cc, "--version"], text=True).splitlines()[0],
                      "visibility_model":matrix, "live_thread_runs":runs, "pidfd_kill_and_reap":kills,
                      "kernel_proved":False}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
