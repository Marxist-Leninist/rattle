#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Operand-level checks on the sm_75 Rattle softmax reduction instructions.

Pass the directory containing the v1 Rattle-emitted cubins. Optional --nvdisasm
cross-checks all SHFL operands with NVIDIA's disassembler. No GPU is needed.
This is a narrow encoding audit. It assumes the observed Turing encodings and
does not prove execution order, control-flow reachability or register liveness.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

# Reference operands in .text slot order, transcribed from nvdisasm 13.x.
# The compiler interleaves the m and d reduction chains in the forward kernel.
V1 = {
    "fwd": {
        "file": "rattle_emitted_online_softmax_fwd.cubin",
        "hash": "df1053634ff21d640f7f296ba5841d4eb0d8639de54cd9972acf524d2f65be19",
        "text": (2688, 6400),
        # slot, destination, source, XOR
        "imm": [(67,5,8,16), (76,5,9,16), (78,13,6,8), (86,11,12,4),
                (95,6,5,8), (102,14,13,2), (109,5,6,4), (115,16,11,1),
                (127,6,5,2), (139,5,6,1), (158,5,12,4), (164,11,6,2),
                (167,5,13,4), (181,13,12,1), (183,5,7,2), (189,8,11,1)],
        # helper slot, dst, src, XOR register, clamp register, member mask register
        "reg": (393,8,14,15,16,17),
        # relative call slot, XOR, three setup slots (XOR, clamp, mask)
        "calls": [(272,4,268,270,269), (279,4,274,277,278),
                  (300,2,286,281,283), (307,2,302,305,306),
                  (326,1,313,309,311), (333,1,328,331,332)],
    },
    "bwd": {
        "file": "rattle_emitted_softmax_bwd_vjp.cubin",
        "hash": "46a1ff11f901c65635991306d33c8e93ff53b06b09e8832fa0247602a16923c8",
        "text": (2304, 3200),
        "imm": [(112,7,6,16), (117,4,7,8), (119,9,4,4), (121,8,9,2),
                (123,11,8,1), (132,4,9,4), (134,7,4,2), (136,7,8,1)],
        "reg": (192,4,8,11,4,13),
        "calls": [(175,4,171,173,172), (181,2,177,179,178), (187,1,183,185,184)],
    },
}

# Compare low 96 bits. Upper scheduling bits are not decoded by these patterns.
MASK96 = (1 << 96) - 1


def immediate_word(dst, src, delta):
    return (0x000e0000 << 64 | 0x0c001f0000007f89 | delta << 53 | src << 24 | dst << 16)


def register_word(dst, src, selector, clamp):
    return ((0x000e0000 | clamp) << 64 | 0x0c00000000007389 |
            selector << 32 | src << 24 | dst << 16)


def move_words(reg, imm):
    # MOV and IMAD.MOV.U32 with zero-register multiplicands.
    return (0x00000f00 << 64 | imm << 32 | reg << 16 | 0x7802,
            0x078e00ff << 64 | imm << 32 | 0xff000000 | reg << 16 | 0x7424)


def patterns(spec):
    checks = {}
    for slot, dst, src, delta in spec["imm"]:
        checks[slot] = (immediate_word(dst, src, delta),)
    slot, dst, src, selector, clamp, mask = spec["reg"]
    checks[slot] = (register_word(dst, src, selector, clamp),)
    checks[slot - 1] = (0x03800000 << 64 | mask << 32 | 0x7348,)  # WARPSYNC
    for call, delta, a, b, c in spec["calls"]:
        # The call target is the first instruction of the helper, two slots
        # before its register-form shuffle. The PC-relative base is PC+16.
        checks[call] = (0x03c00000 << 64 | (slot - 2 - call - 1) << 36 | 0x7944,)
        checks[a] = move_words(selector, delta)
        checks[b] = move_words(clamp, 31)
        checks[c] = move_words(mask, 0xffffffff)
    return checks


def field_audit(words, checks):
    for slot, options in checks.items():
        if (words[slot] & MASK96) not in options:
            raise ValueError(f"unexpected operand or opcode at slot {slot}")


def check_disassembly(path, binary, spec):
    dis = subprocess.check_output([binary, "-hex", str(path)], text=True, timeout=30)
    expected = {i: f"PT, R{d}, R{s}, {delta:#x}, 0x1f" for i,d,s,delta in spec["imm"]}
    if "reg" in spec:
        i,d,s,selector,clamp,_ = spec["reg"]
        expected[i] = f"PT, R{d}, R{s}, R{selector}, R{clamp}"
    found = {}
    for line in dis.splitlines():
        if "SHFL." not in line:
            continue
        match = re.match(r"\s*/\*([0-9a-f]+)\*/\s+SHFL\.BFLY\s+([^;]+);", line)
        if not match or int(match[1], 16) % 16:
            raise ValueError(f"unknown shuffle form {line}")
        slot = int(match[1], 16) // 16
        if slot in found:
            raise ValueError("duplicate shuffle slot")
        found[slot] = match[2].strip()
    if found != expected:
        raise ValueError("nvdisasm and reference shuffle operands disagree")
    return len(found)


def verify_one(folder, binary, spec):
    path = folder / spec["file"]
    cubin = path.read_bytes()
    sha = hashlib.sha256(cubin).hexdigest()
    if sha != spec["hash"]:
        raise ValueError(f"unexpected cubin identity for {path.name}")
    start, size = spec["text"]
    words = [lo | hi << 64 for lo, hi in struct.iter_unpack("<QQ", cubin[start:start+size])]
    checks = patterns(spec)
    field_audit(words, checks)
    # Mutate AFTER the identity gate. Each detection must come from the
    # operand check itself, independently of the file hash or disassembler.
    rejected = 0
    for slot in checks:
        for bit in range(96):
            bad = words.copy()
            bad[slot] ^= 1 << bit
            try:
                field_audit(bad, checks)
            except ValueError:
                rejected += 1
            else:
                raise RuntimeError(f"undetected bit {bit} in slot {slot}")
    return dict(sha256=sha, immediate_selectors=[t[3] for t in spec["imm"]],
                register_shfl_slot=spec["reg"][0], helper_xor=[t[1] for t in spec["calls"]],
                operand_slots=len(checks), single_bit_negatives_rejected=rejected,
                nvdisasm_matches=check_disassembly(path, binary, spec) if binary else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--nvdisasm")
    args = parser.parse_args()
    print(json.dumps({k: verify_one(args.folder, args.nvdisasm, v) for k, v in V1.items()}, indent=2))
