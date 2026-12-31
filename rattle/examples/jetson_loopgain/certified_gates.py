# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Check both pinned ARM64 certificates before loading either local program."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys

# A reviewed report binds the source, generated proof, and static ELF together.
# Changing the compiler, source or evidence requires a new independent proof review.
REPORTS = {
    "schedule": ("8a6830b2fa98fc2d36384f4be39d131a6e2fff5867d914ee6ed05e19964b8d2b", 31),
    "serving": ("6f443c876f14f33f09c307eab807464b1b0e1390625a3b420a756453de89b2ef", 1),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _read_checked(stack, path, expected):
    path = Path(path)
    require(path.resolve(strict=True) == path and not path.is_symlink(), "certificate path redirected")
    require(stat.S_ISREG(path.stat().st_mode), "expected a regular file")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) |
                 getattr(os, "O_NONBLOCK", 0))
    stream = stack.enter_context(os.fdopen(fd, "rb"))
    st = os.fstat(fd)
    require(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= 1048576, "unexpected certificate file")
    raw = stream.read(1048577)
    require(len(raw) == st.st_size and hashlib.sha256(raw).hexdigest() == expected,
            "certificate digest mismatch for " + path.name)
    return stream, raw


def _bundle(stack, base_dir):
    base = Path(base_dir).absolute()
    require(base.resolve(strict=True) == base and base.is_dir(), "invalid certificate directory")
    verified = {}
    for name, (digest, code) in REPORTS.items():
        folder = base / ("cert_" + name)
        _, raw = _read_checked(stack, folder / "report.json", digest)
        report = json.loads(raw)
        require(report["arm64_IsCompiledFrom"] is True and report["upstream_IsVerified"] is True
                and report["upstream_IsSafe"] is True and report["axioms"] == []
                and report["theorem"] == "RattleArmProof.Linux.IsCompiledFrom"
                and report["profile"] == "aarch64-linux-static-4k-v3"
                and report["exit_status"] == code, "wrong certificate scope")
        hashes = report["sha256"]
        require(set(hashes) == {"source.rt", "Proof.antt", "program"}, "incomplete receipt")
        for file in ("source.rt", "Proof.antt", "program"):
            handle, data = _read_checked(stack, folder / file, hashes[file])
        require(data[:6] == b"\x7fELF\x02\x01" and data[18:20] == b"\xb7\x00", "wrong target")
        verified[name + "_gate"] = (handle, code, hashes["program"])
    return verified


def check_receipts(base_dir):
    """Inspect a previously certified build as data. No process is started."""
    with ExitStack() as stack:
        verified = _bundle(stack, base_dir)
        return {k: {"expected_exit": code, "sha256": digest}
                for k, (_, code, digest) in verified.items()}


def verify_certified_arm64_gates(base_dir):
    """Exercise the two verified static, input-free programs on Linux ARM64 only."""
    with ExitStack() as stack:
        verified = _bundle(stack, base_dir)
        require(sys.platform == "linux" and platform.machine().lower() in {"aarch64", "arm64"},
                "exercise requires a Linux ARM64 host")
        result = {}
        for label, (handle, expected, digest) in verified.items():
            # Execute the already-open regular file, even if its name changes.
            # The deployment directory and its files must be owned by trusted operators.
            fd = handle.fileno()
            require(os.fstat(fd).st_mode & 0o022 == 0, "executable writable by other users")
            handle.seek(0)
            require(hashlib.sha256(handle.read(1048577)).hexdigest() == digest, "program changed")
            run = subprocess.run([f"/proc/self/fd/{fd}"], pass_fds=(fd,), close_fds=True,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                 check=False, timeout=5)
            require(run.returncode == expected, f"wrong exit for {label}")
            result[label] = {"exit_code": run.returncode, "sha256": digest}
        return result
