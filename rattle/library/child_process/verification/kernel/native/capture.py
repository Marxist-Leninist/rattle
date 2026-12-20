#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Capture only the fixed pidfd_pid proof's selected running kernel text bytes.

This is a read-only observation utility, not a kernel verifier. It does not
change kernel security settings or retry through another interface if denied.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import struct
import time

RELEASE = "6.8.0-107-generic"
BUILD_ID = "bbbf5ec8b9278983e4ae04e8cdd7f47221aa3ee2"
STATIC = {
    "pidfd_pid": 0xffffffff81104400,
    "__fentry__": 0xffffffff810ba040,
    "__x86_return_thunk": 0xffffffff82264c30,
    "pidfd_fops": 0xffffffff82615800,
}
SIZES = {"pidfd_pid": 52, "__fentry__": 15, "__x86_return_thunk": 1}

def require(test, message):
    if not test:
        raise ValueError(message)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def build_id(notes):
    position = 0
    ids = []
    while position + 12 <= len(notes):
        namesz, descsz, kind = struct.unpack_from("<III", notes, position)
        position += 12
        require(position + namesz <= len(notes), "truncated kernel note name")
        name = notes[position:position + namesz].rstrip(b"\0")
        position += (namesz + 3) & ~3
        require(position + descsz <= len(notes), "truncated kernel note value")
        value = notes[position:position + descsz]
        position += (descsz + 3) & ~3
        if name == b"GNU" and kind == 3:
            ids.append(value.hex())
    require(ids == [BUILD_ID], "running GNU build ID is not the reviewed build")
    return ids[0]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory for the fixed code snapshot and receipt")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    source = Path(__file__).resolve()
    source_hash = digest(source.read_bytes())
    receipt = {
        "schema": 1, "status": "started", "live_code_proved": False,
        "scope": "point-in-time observations of three fixed public kernel code intervals",
        "kernel_release": os.uname().release,
        "capture_source_sha256": source_hash,
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "data_read_limit_bytes": sum(SIZES.values()),
        "continuous_runtime_stability_proved": False,
    }
    started = time.monotonic()
    fd = None
    try:
        require(receipt["kernel_release"] == RELEASE, "unreviewed running kernel release")
        notes = Path("/sys/kernel/notes").read_bytes()
        receipt["kernel_notes_sha256"] = digest(notes)
        receipt["gnu_build_id"] = build_id(notes)
        receipt["boot_id"] = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        symbols = {}
        for line in Path("/proc/kallsyms").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[2] in STATIC:
                require(parts[2] not in symbols, "ambiguous selected symbol")
                symbols[parts[2]] = int(parts[0], 16)
        require(set(symbols) == set(STATIC) and all(symbols.values()),
                "selected running symbols unavailable")
        deltas = {symbols[name] - address for name, address in STATIC.items()}
        require(len(deltas) == 1, "selected symbols have inconsistent relocation")
        receipt["symbols"] = {name: hex(value) for name, value in symbols.items()}
        receipt["relocation_delta"] = hex(deltas.pop())
        fd = os.open("/proc/kcore", os.O_RDONLY)
        header = os.pread(fd, 64, 0)
        require(len(header) == 64 and header[:6] == b"\x7fELF\x02\x01",
                "unsupported kernel core header")
        fields = struct.unpack("<16sHHIQQQIHHHHHH", header)
        phoff, phentsize, phnum = fields[5], fields[9], fields[10]
        require(phentsize == 56 and 0 < phnum < 10000,
                "unsupported kernel core program headers")
        headers_raw = os.pread(fd, phnum * phentsize, phoff)
        require(len(headers_raw) == phnum * phentsize, "short core program headers")
        headers = [struct.unpack_from("<IIQQQQQQ", headers_raw, index * 56)
                   for index in range(phnum)]
        rows = []
        for name, size in SIZES.items():
            address = symbols[name]
            mappings = [h for h in headers if h[0] == 1 and h[3] <= address
                        and address + size <= h[3] + h[5]]
            require(len(mappings) == 1, "selected code mapping unavailable or ambiguous")
            mapping = mappings[0]
            code = os.pread(fd, size, mapping[2] + address - mapping[3])
            require(len(code) == size, "short selected code read")
            path = out / (name + "-running.bin")
            path.write_bytes(code)
            rows.append({"name": name, "address": hex(address), "size": size,
                         "sha256": digest(code), "bytes_hex": code.hex(), "path": str(path)})
        require(digest(source.read_bytes()) == source_hash, "capture utility changed")
        receipt.update(status="captured", selected_ranges=rows,
                       bytes_read_from_kernel_memory=sum(SIZES.values()))
    except Exception as error:
        receipt.update(status="unavailable", error=type(error).__name__ + ": " + str(error))
    finally:
        if fd is not None:
            os.close(fd)
        receipt["finished_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        receipt["seconds"] = round(time.monotonic() - started, 4)
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["status"] == "captured" else 1

if __name__ == "__main__":
    raise SystemExit(main())
