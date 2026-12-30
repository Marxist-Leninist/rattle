#!/usr/bin/env python3
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0
"""Run a bounded external CLI/certificate smoke on its actual native host.
This is behavioral evidence, not a proof verdict or a full certificate theorem."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import struct
import subprocess
import tempfile


def binary_target(data):
    if data[:4] == b"\x7fELF" and len(data) >= 64:
        if data[4:6] == b"\x02\x01" and struct.unpack_from("<H", data, 18)[0] == 62:
            return "linux-x86_64"
    if data[:2] == b"MZ" and len(data) >= 64:
        off = struct.unpack_from("<I", data, 60)[0]
        if off <= len(data) - 26 and data[off:off + 4] == b"PE\0\0":
            if (struct.unpack_from("<H", data, off + 4)[0] == 0x8664
                    and struct.unpack_from("<H", data, off + 24)[0] == 0x20b):
                return "windows-x86_64"
    if data[:4] == b"\xcf\xfa\xed\xfe" and len(data) >= 32:
        if struct.unpack_from("<I", data, 4)[0] == 0x100000c:
            return "macos-arm64"
    raise ValueError("unrecognized or unsupported binary header")


def host_target():
    system = {"Linux": "linux", "Windows": "windows", "Darwin": "macos"}.get(platform.system())
    machine = {"AMD64": "x86_64", "amd64": "x86_64", "x86_64": "x86_64",
               "arm64": "arm64", "aarch64": "arm64"}.get(platform.machine())
    return f"{system}-{machine}"


def admitted(binary, target):
    if target != host_target():
        raise ValueError("host/target mismatch; this check requires native execution")
    data = binary.read_bytes()
    if binary_target(data) != target:
        raise ValueError("binary/target mismatch; no run")
    return hashlib.sha256(data).hexdigest()


def run(binary, args, expected, inp=None):
    result = subprocess.run([str(binary), *args], input=inp, capture_output=True, timeout=120)
    if result.returncode != expected:
        raise AssertionError(f"{args}: expected exit {expected}, got {result.returncode}: {result.stderr[:500]!r}")
    return result.stdout


def decode(data):
    return json.loads(data.decode("utf-8"))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def smoke(binary):
    require(decode(run(binary, ["self-test"], 0)) == {"self_test": "passed"}, "self-test output")
    request = b'{"coefficients":[-1,0,1],"bits":8}\n'
    certificate = run(binary, ["solve", "-"], 0, request)
    parsed = decode(certificate)
    require(len(parsed["certificate"]["roots"]) == 2, "root count")
    require(sum(root["multiplicity"] for root in parsed["certificate"]["roots"]) == 2, "multiplicity sum")
    require(decode(run(binary, ["verify", "-"], 0, certificate)) == {"verified": True}, "stdin verification")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "certificate with space.json"
        f.write_bytes(certificate)
        require(decode(run(binary, ["verify", str(f)], 0)) == {"verified": True}, "file verification")
    parsed["certificate"]["roots"][0]["multiplicity"] = 2
    corrupt = (json.dumps(parsed, separators=(",", ":")) + "\n").encode()
    require(decode(run(binary, ["verify", "-"], 1, corrupt)) == {"verified": False}, "corrupt certificate accepted")
    require(decode(run(binary, ["verify", "-"], 1, b"not JSON")) == {"verified": False}, "malformed certificate accepted")
    require(decode(run(binary, ["solve", "-"], 2, b'{"coefficients":[0,0]}'))["status"] == "unsupported", "zero polynomial accepted")
    for args, status in ((["ray", "1", "2", "2"], 1), (["ray", "2", "1", "1"], 2),
                         (["ray", "2", "2", "2"], 0), (["ray", "3", "0", "1"], 4)):
        require(run(binary, args, status) == b"", "unexpected ray output")
    return {"checks": 11, "certificate_sha256": hashlib.sha256(certificate).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["linux-x86_64", "windows-x86_64", "macos-arm64"], required=True)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    digest = admitted(binary, args.target)
    receipt = smoke(binary)
    if hashlib.sha256(binary.read_bytes()).hexdigest() != digest:
        raise ValueError("binary changed during run")
    print(json.dumps({"scope": "native CLI behavioral smoke, not proof evidence",
                      "host": platform.system(), "host_release": platform.release(),
                      "machine": platform.machine(), "target": args.target,
                      "binary_sha256": digest, **receipt}, sort_keys=True))


if __name__ == "__main__":
    main()
