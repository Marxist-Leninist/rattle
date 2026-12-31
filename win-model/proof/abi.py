# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Microsoft x64 argument and result proofs for Rattle's kernel32 adapters.

The input registers belong to a Rattle caller. The proof covers the adapter,
the actual call instruction, the tail thunk and the adapter's return. It
assumes a well-formed return by the designated Windows import, committed
stack, valid argument buffers disjoint from this frame, no interfering
writes, and the WinCall nonvolatile-register and stack rules.
"""

from __future__ import annotations

import z3 as z
from iced_x86 import Mnemonic as M, Register as R, OpKind as K

from machine import State, word, resize, symbol, require, theorem, coverage, uint
from entries import PRESERVE


def imported(image, name):
    matches = [rva for rva, item in image.imports.items() if item == ("kernel32.dll", name)]
    require(len(matches) == 1, "expected exactly one kernel32!" + name)
    return matches[0]


def adapters(image):
    """Discover the candidate by its physical call, then check its entire body.

    Only the current, five-argument Rattle shims with a checked 144-byte frame
    are recognized. An unrelated or duplicate occurrence is not selected.
    """
    import struct

    lo, hi, raw = image.code
    code = image.data[raw : raw + hi - lo]
    found = {}
    for api in ("ReadFile", "WriteFile"):
        slot = imported(image, api)
        targets = []
        pos = 0
        while True:
            at = code.find(b"\x48\x8d\x05", pos)
            if at < 0:
                break
            pos = at + 1
            if at + 13 > len(code):
                continue
            addr = lo + at + 7 + struct.unpack_from("<i", code, at + 3)[0]
            if addr != image.iat:
                continue
            rest = code[at + 7 : at + 16]
            if rest[:3] == b"\x48\x8b\x40" and rest[4:6] == b"\xff\xe0":
                disp = struct.unpack_from("<b", rest, 3)[0]
            elif rest[:3] == b"\x48\x8b\x80" and rest[7:9] == b"\xff\xe0":
                disp = struct.unpack_from("<i", rest, 3)[0]
            else:
                continue
            if addr + disp == slot:
                targets.append(lo + at)
        require(len(targets) == 1, "expected one thunk for " + api)
        dest = targets[0]
        calls = []
        for offset, b in enumerate(code):
            if b != 0xE8 or offset + 5 > len(code) or offset < 0x71:
                continue
            call = lo + offset
            if call + 5 + struct.unpack_from("<i", code, offset + 1)[0] != dest:
                continue
            if code[offset - 0x71 : offset - 0x71 + 7] == b"\x48\x81\xec\x90\x00\x00\x00":
                calls.append(call)
        require(len(calls) == 1, "no unique five-argument adapter for " + api)
        found[api] = calls[0] - 0x71
    return found


def prove_adapter(image, api, start, alignment, save=None):
    require(api in ("ReadFile", "WriteFile") and alignment in (0, 8), "adapter domain")
    label = api + "_entry_mod16_" + str(alignment)
    s = State(label, frame=(-224, 8))
    s.strict_stack = True
    # 8-byte-aligned user stacks have either low nibble. All other bits
    # remain symbolic, as do the image load address and the function pointer.
    sp = z.Concat(symbol("stack_page", 60), word(alignment, 4))
    s.r["rsp"] = s.stack = sp
    saved = s.r.copy()
    caller = symbol("caller_return")
    s.mem[0] = caller
    target = symbol(api + "_address")
    slot = imported(image, api)
    s.readonly[s.image + word(slot)] = target
    safe_sp = sp - 192 - alignment
    entry = safe_sp - 8
    domain = z.And(
        uint(sp, 4096, 2**47 - 4096),
        uint(s.r["r15"], 0, 2**47 - 1),
        uint(s.image, 65536, 2**47 - 2**32),
        uint(target, 1, 2**47 - 1),
    )
    enough = z.UGE(safe_sp, s.r["r15"])
    claims = []
    pc = start

    def read():
        nonlocal pc
        ins = image.instruction(pc)
        require(pc not in s.route and len(s.route) < 100, "cyclic or unexpected import adapter")
        s.route += (pc,)
        pc = ins.next_ip
        return ins

    check_count = 0
    while True:
        ins = read()
        if ins.mnemonic in (M.JL, M.JGE):
            require(
                ins.op_kind(0) == K.NEAR_BRANCH64 and image.in_text(ins.near_branch_target),
                "bad stack check",
            )
            check_count += 1
            claims.append(s.condition("l" if ins.mnemonic == M.JL else "ge") == z.Not(enough))
        elif ins.mnemonic == M.CALL:
            require(
                ins.op_kind(0) == K.NEAR_BRANCH64 and check_count == 1,
                "missing stack check or indirect call",
            )
            return_pc = pc
            pc = ins.near_branch_target
            claims.extend([s.r["rsp"] == safe_sp, resize(s.r["rsp"], 4) == 0])
            s.r["rsp"] -= 8
            s.store(s.r["rsp"], s.image + word(return_pc))
            break
        else:
            s.step(ins)
    # The PC-relative address includes this PE image's actual IAT distance.
    for m in (M.LEA, M.MOV):
        ins = read()
        require(ins.mnemonic == m, "invalid import thunk")
        s.step(ins)
    jump = read()
    require(
        jump.mnemonic == M.JMP and jump.op_kind(0) == K.REGISTER and jump.op_register(0) == R.RAX,
        "thunk must jump through rax",
    )
    claims.extend(
        [
            s.r["rax"] == target,
            s.r["rsp"] == entry,
            s.load(entry) == s.image + word(return_pc),
            s.r["rcx"] == saved["rdi"],
            s.r["rdx"] == saved["rsi"],
            s.r["r8"] == resize(resize(saved["rdx"], 32), 64),
            s.r["r9"] == saved["rcx"],
            s.load(entry + 40) == saved["r8"],
            s.mem[0] == caller,
        ]
    )
    require(all(slot < 0 for slot in s.touched), "adapter writes above its frame")
    # Model any normal Windows return. Forget every volatile register, all
    # flags, and every scratch byte, including the fifth argument slot.
    s.r["rsp"] = safe_sp
    for name in ("rax", "rcx", "rdx", "r8", "r9", "r10", "r11"):
        s.r[name] = symbol("return_" + name)
    result = s.r["rax"]
    s.cf = s.zf = s.lt = None
    for off in range(-224, -192 - alignment + 40, 8):
        s.mem[off] = symbol("scratch_" + str(-off))
    pc = return_pc
    while True:
        ins = read()
        if ins.mnemonic == M.RET:
            require(ins.len == 1 and image.mapped(ins.ip, 1) == b"\xc3", "invalid RET")
            break
        s.step(ins)
    require(all(slot < 0 for slot in s.touched), "overwrote caller")
    claims.extend([s.r[n] == saved[n] for n in PRESERVE])
    claims.extend(
        [s.r["rsp"] == sp, s.load(s.r["rsp"]) == caller, s.r["rax"] == z.SignExt(32, resize(result, 32))]
    )
    require(not s.equations, "unexpected multiplier in import adapter")
    # Check the branch even for insufficient stack. Arguments and return are
    # guaranteed only if the adapter takes its normal path.
    branch = theorem(label + "_stack_check", domain, claims[:1], save=save)
    proof = theorem(label, z.And(domain, enough), claims[1:], save=save)
    return {
        **proof,
        **coverage(image, [(ins.ip, s)]),
        "import": api,
        "entry": hex(start),
        "iat_rva": hex(slot),
        "guard": branch,
        "shadow_bytes": 32,
        "fifth_from_callee_rsp": 40,
    }


def prove_calls(image, save=None):
    return [
        prove_adapter(image, api, start, alignment, save)
        for api, start in adapters(image).items()
        for alignment in (0, 8)
    ]
