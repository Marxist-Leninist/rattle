#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Experimental structural admission, NOT a machine-code theorem or security audit."""
import argparse
import hashlib
import json
import struct
import sys

U64 = 1 << 64
PAGE = 4096
EH = struct.Struct("<16sHHIQQQIHHHHHH")
PH = struct.Struct("<IIQQQQQQ")
IMAGE_LIMIT = 1 << 32  # deliberately bounded low-memory identity map
PROFILES = {
    "x86_64-bare-none": {"machine": 62, "word_bits": 64, "entry_align": 1},
    "aarch64-bare-none": {"machine": 183, "word_bits": 64, "entry_align": 4},
}

class Reject(ValueError):
    pass

def need(ok, msg):
    if not ok:
        raise Reject(msg)

def span(start, length, limit, desc):
    need(0 <= start <= limit and 0 <= length <= limit - start, desc)
    return start + length

def check(data, target):
    need(target in PROFILES, "unsupported profile")
    p = PROFILES[target]
    need(len(data) >= EH.size, "short ELF header")
    ident, typ, machine, ver, entry, phoff, shoff, flags, ehsize, phsize, phnum, shsize, shnum, shstr = EH.unpack_from(data)
    need(ident[:7] == b"\x7fELF\x02\x01\x01", "ELF64 little-endian required")
    need(ident[7:9] == b"\x00\x00", "ELF OSABI/version must be System V/0")
    need(typ == 2 and ver == 1, "fixed-address ET_EXEC required")
    need(machine == p["machine"] and flags == 0, "machine/flags mismatch")
    need(ehsize == EH.size and phsize == PH.size and 1 <= phnum <= 128, "unsupported program header form")
    need(phoff >= EH.size, "program header overlaps ELF header")
    span(phoff, phnum * PH.size, len(data), "truncated program headers")
    loads = []
    for i in range(phnum):
        t, fl, off, va, pa, fs, ms, align = PH.unpack_from(data, phoff + i * PH.size)
        # Narrow image profile: only PT_LOAD, no dynamic linker, interpreters,
        # TLS, GNU stack or other special program headers. Refuse unknown too.
        need(t == 1, "non-PT_LOAD program header")
        need(fl in (4, 5, 6), "invalid permissions or writable/executable segment")
        need(0 < ms and fs <= ms, "invalid file/memory size")
        span(off, fs, len(data), "segment exceeds file")
        vend = span(va, ms, U64 - 1, "virtual range overflows")
        need(va == pa and va >= PAGE and vend <= IMAGE_LIMIT,
             "bounded low-memory identity mapping required, null page excluded")
        need(align == PAGE and va % PAGE == off % PAGE == 0, "segment alignment")
        # Page-rounded bounds are checked separately; two segments cannot share
        # a page even if their byte ranges are disjoint.
        pend = (vend + PAGE - 1) // PAGE * PAGE
        need(pend < U64, "page-rounded span overflows")
        loads.append({"offset": off, "vaddr": va, "file": fs, "memory": ms,
                      "end": vend, "page_end": pend, "flags": fl})
    loads.sort(key=lambda s:s["vaddr"])
    for a,b in zip(loads, loads[1:]):
        need(a["page_end"] <= b["vaddr"], "segments overlap/share page")
    need(entry % p["entry_align"] == 0, "entry alignment")
    matches = [s for s in loads if s["flags"] == 5 and s["vaddr"] <= entry < s["vaddr"] + s["file"]]
    need(len(matches) == 1 and entry + p["entry_align"] <= matches[0]["vaddr"] + matches[0]["file"],
         "entry is not wholly in one file-backed RX segment")
    return {"target": target, "sha256": hashlib.sha256(data).hexdigest(),
            "entry": entry, "loads": loads, "formal_proof": False,
            "result": "structural-admission-only"}

# Tiny x86-64 handoff with a non-SysV input convention: boot_arg in r12,
# an existing usable stack in rsp. Recipe exact bytes:
#  cld; mov r12,rdi; and rsp,-16; call rel32; ud2
# Call target must be explicitly supplied and lie in the file-backed RX region.
# This checker neither proves the target nor runs this code.
PREFIX = bytes.fromhex("fc4c89e74883e4f0e8")
SUFFIX = bytes.fromhex("0f0b")
STUB_LEN = len(PREFIX) + 4 + len(SUFFIX)

def check_x86_handoff(data, report, core_entry):
    need(report["target"] == "x86_64-bare-none", "handoff only defined for x86-64")
    need(report.get("sha256") == hashlib.sha256(data).hexdigest(), "artifact digest mismatch")
    entry = report["entry"]
    seg = next(s for s in report["loads"] if s["flags"] == 5 and
               s["vaddr"] <= entry < s["vaddr"] + s["file"])
    off = seg["offset"] + entry - seg["vaddr"]
    need(entry + STUB_LEN <= seg["vaddr"] + seg["file"], "truncated entry stub")
    raw = data[off:off+STUB_LEN]
    need(raw[:len(PREFIX)] == PREFIX and raw[-2:] == SUFFIX, "unexpected handoff bytes")
    target = entry + len(PREFIX) + 4 + struct.unpack_from("<i", raw, len(PREFIX))[0]
    need(target == core_entry and not entry <= target < entry + STUB_LEN,
         "call target mismatch/inside entry stub")
    need(any(s["flags"] == 5 and s["vaddr"] <= target < s["vaddr"] + s["file"]
             for s in report["loads"]), "call target not file-backed RX")
    return {"entry_stub_length": STUB_LEN, "core_entry": target,
            "assumptions": ["64-bit long mode", "identity map with executable code",
                            "r12 contains boot argument", "usable mapped writable stack",
                            "interrupts/NMI and asynchronous memory changes excluded"],
            "formal_proof": False}

def stack_model(base, rsp, budget):
    """Unsigned abstract stack capacity; no physical memory semantics."""
    need(0 <= base <= rsp < U64 and 0 <= budget < U64, "stack input range")
    aligned = rsp // 16 * 16
    # CALL pushes 8 bytes. Core entry has rsp ≡ 8 mod 16.
    need(aligned >= base and aligned - base >= 8, "no room for call")
    after_call = aligned - 8
    need(after_call - base >= budget, "core stack budget insufficient")
    return after_call

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("artifact")
    ap.add_argument("--target", choices=sorted(PROFILES), required=True)
    ap.add_argument("--core-entry", type=lambda x:int(x,0))
    a = ap.parse_args()
    try:
        with open(a.artifact, "rb") as f:
            data = f.read(64*1024*1024+1)
        need(len(data) <= 64*1024*1024, "artifact exceeds admission limit")
        r = check(data, a.target)
        if a.core_entry is not None:
            r["handoff"] = check_x86_handoff(data, r, a.core_entry)
        print(json.dumps(r, indent=2, sort_keys=True))
    except (OSError, Reject) as e:
        print("rejected: " + str(e), file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
