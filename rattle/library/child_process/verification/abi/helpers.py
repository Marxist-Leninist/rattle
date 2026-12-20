#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check six compiled x86-64 scalar helpers against their result relations.

Trust the named symbol entries, the stated Rattle representation, x86 semantics
and normal execution with 512 bytes of writable, private stack below entry RSP.
Mutable arguments name valid separate objects outside that space and return PC.
We check helper bodies, not callers, OS effects, signal handlers or stack faults.
"""
import argparse
import hashlib
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from image import Image, require
from check import bv, add, signed, same, aligned, solve

PREFIX = "child_process::lifecycle::"
NAMES = ("observation_gate", "take_fd", "lose_ownership", "spawn_errno",
         "stop_errno", "decode_wait")
FRAME = bytes.fromhex("48896c24f8 488d6c24f8")  # [rsp-8]=rbp, rbp=rsp-8
GUARD = bytes.fromhex("493bc7 0f8c")
RESTORE = bytes.fromhex("488d6508 488b6d00 c3")
CC = {0x94: "=", 0x9c: "bvslt", 0x9e: "bvsle", 0x9f: "bvsgt"}


def part(value, at, width):
    return f"((_ extract {at+width-1} {at}) {value})"


def read(code, i, size, sign=True):
    require(0 <= i and i+size <= len(code), "truncated operand")
    return int.from_bytes(code[i:i+size], "little", signed=sign)


def disp(code, i, short, long):
    if code.startswith(short, i):
        return read(code, i+len(short), 1), i+len(short)+1
    require(code.startswith(long, i), "unexpected displacement mode")
    return read(code, i+len(long), 4), i+len(long)+4


class Helpers:
    def __init__(self, image, op):
        self.image, self.op = image, op
        self.lines = ["(set-logic QF_BV)"]
        self.goals = []
        self.paths = []
        for var in ("rsp", "r15", "rdi", "rsi", "fd0", "bias"):
            self.lines.append(f"(declare-const {var} (_ BitVec 64))")
        # Every frame offset is statically checked and the guard is proved.
        for req in (aligned("rsp", 8), f"(bvuge rsp {bv(4096)})",
                    f"(bvult rsp {bv((1 << 47)-8)})",
                    f"(bvule r15 {add('rsp', -512)})"):
            self.lines.append(f"(assert {req})")
        if op == "observation_gate":
            for reg in ("rdi", "rsi"):
                self.lines.append(f"(assert (bvule {part(reg, 0, 8)} #x01))")
        self.lines.append("(check-sat)")
        self.ptr = "rsi" if op == "lose_ownership" else "rdi"
        self.overflow, trap, _ = image.function("_overflow")
        require(trap == b"\xcc\x0f\x0b", "unexpected guard trap")

    def let(self, expr):
        name = f"v{len(self.lines)}"
        self.lines.append(f"(define-fun {name} () (_ BitVec 64) {expr})")
        return name

    def run(self, name, depth, regs):
        addr, code, _ = self.image.function(PREFIX+name)
        # A recognised frame has an untouched saved RBP and return address.
        require(code.startswith(FRAME) and code.endswith(b"\x0f\x0b"), "unknown frame")
        offset, i = disp(code, len(FRAME), b"\x48\x8d\x45", b"\x48\x8d\x85")
        require(offset < 0 and offset % 8 == 0, "bad frame size")
        floor = depth + 8 - offset
        require(floor <= 512 and code.startswith(GUARD, i), "invalid stack guard")
        require(addr+i+9+read(code, i+5, 4) == self.overflow and
                code.startswith(b"\x48\x8b\xe0", i+9), "bad guard destination")
        regs["a"] = add("rsp", -floor)
        self.goals.append(f"(bvsge {regs['a']} r15)")
        # Frames are private and disjoint. Model bytes at negative RBP offsets
        # so overlapping writes and unspecified enum padding are both visible.
        seen = set()
        starts = set()
        ends = []
        def mark(at, end):
            require(at < end <= len(code)-2, "instruction crosses function end")
            if at not in starts:
                require(not seen.intersection(range(at, end)), "overlapping instructions")
                starts.add(at)
                seen.update(range(at, end))
        mark(0, i+12)

        def walk(pc, reg, mem, guard, effects):
            require(len(ends) < 32, "too many paths")
            while True:
                start = pc
                b = code[pc:]
                a = reg["a"]
                if b.startswith(RESTORE):
                    mark(pc, pc+len(RESTORE))
                    ends.append((guard, a, effects))
                    return
                if b.startswith(b"\x48\x83\xf8\x00\x0f\x84"):  # cmp rax,0 / je
                    target = pc+10+read(code, pc+6, 4)
                    require(pc+10 < target < len(code)-2, "non-forward condition")
                    mark(pc, pc+10)
                    cond = same(a, bv(0))
                    walk(target, reg.copy(), mem.copy(), f"(and {guard} {cond})", effects)
                    guard = f"(and {guard} (not {cond}))"
                    pc += 10
                    continue
                if b.startswith(b"\xe9"):
                    target = pc+5+read(code, pc+1, 4)
                    require(pc+5 <= target < len(code)-2, "non-forward jump")
                    mark(pc, pc+5)
                    pc = target
                    continue
                if b.startswith((b"\x48\x83\xf8", b"\x48\x81\xf8")):
                    n = 1 if b[1] == 0x83 else 4
                    value = bv(read(b, 3, n))
                    tail = b[3+n:9+n]
                    # cmp rax,imm / setcc al / movzx eax,al
                    require(len(tail) == 6 and tail[0] == 15 and tail[1] in CC and
                            tail[2:] == b"\xc0\x0f\xb6\xc0", "unknown condition")
                    reg["a"] = self.let(f"(ite ({CC[tail[1]]} {a} {value}) {bv(1)} {bv(0)})")
                    pc += 9+n
                elif b.startswith((b"\x48\x8b\xc7", b"\x48\x8b\xc6", b"\x48\x8d\x06")):
                    reg["a"] = reg["di" if b[2] == 0xc7 else "si"]
                    pc += 3
                elif b.startswith(b"\x48\x63\xc0"):
                    reg["a"] = self.let(signed(a))
                    pc += 3
                elif b.startswith(b"\x0f\xb6\xc0"):
                    reg["a"] = self.let(f"(bvand {a} {bv(255)})")
                    pc += 3
                elif b.startswith(b"\x48\x8d\x05"):
                    reg["a"] = add("bias", addr+pc+7+read(b, 3, 4))
                    pc += 7
                elif b.startswith(b"\xb8"):
                    reg["a"] = bv(read(b, 1, 4, False))
                    pc += 5
                elif b.startswith(b"\x48\xc7\xc0"):
                    reg["a"] = bv(read(b, 3, 4))
                    pc += 7
                elif b.startswith(b"\x48\x6b\xc0\xff"):
                    reg["a"] = self.let(f"(bvneg {a})")
                    pc += 4
                elif b.startswith((b"\x48\x83\xe8", b"\x48\x81\xe8")):
                    n = 1 if b[1] == 0x83 else 4
                    reg["a"] = self.let(add(a, -read(b, 3, n)))
                    pc += 3+n
                elif b.startswith(b"\x8b\x06") and name == "take_fd":
                    require(not effects, "unexpected descriptor read")
                    self.goals.append(same(reg["si"], self.ptr))
                    reg["a"] = self.let(f"(bvand fd0 {bv(0xffffffff)})")
                    effects += "R"
                    pc += 2
                elif b.startswith(b"\x89\x07") and name == "take_fd":
                    require(effects == "R", "unexpected descriptor write")
                    self.goals.extend([same(reg["di"], self.ptr), same(part(a, 0, 32), "#xffffffff")])
                    effects += "W"
                    pc += 2
                elif b.startswith(b"\x88\x07") and name == "lose_ownership":
                    require(not effects, "unexpected lost flag write")
                    self.goals.extend([same(reg["di"], "rdi"), same(part(a, 0, 8), "#x01")])
                    effects += "L"
                    pc += 2
                elif b.startswith(b"\xe8") and name == "lose_ownership":
                    require(effects == "L" and addr+pc+5+read(b, 1, 4) ==
                            self.image.function(PREFIX+"take_fd")[0], "unexpected nested call")
                    nested = self.run("take_fd", floor+8, reg.copy())
                    require(len(nested) == 1 and nested[0][0] == "true", "conditional callee")
                    reg["a"] = nested[0][1]
                    effects += nested[0][2]
                    # Forget caller-saved values. No subsequent read may need them.
                    reg.pop("di", None)
                    reg.pop("si", None)
                    pc += 5
                else:
                    # The only other accepted effects are fixed-width RBP loads
                    # and stores strictly inside this frame.
                    size = 8
                    if b.startswith((b"\x48\x8b", b"\x48\x89")):
                        op, mod, disp_at = b[1], b[2], 3
                    elif b.startswith((b"\x88", b"\x89")):
                        op, mod, disp_at = b[0], b[1], 2
                        size = 1 if op == 0x88 else 4
                    else:
                        raise ValueError(f"unsupported {name}+{pc:#x}: {b[:6].hex()}")
                    require(mod & 0xc7 in (0x45, 0x85), "unexpected memory operand")
                    width = 1 if mod < 0x80 else 4
                    off = read(b, disp_at, width)
                    require(offset <= off <= -size, "access outside frame")
                    slots = range(off, off+size)
                    r = mod >> 3 & 7
                    if op == 0x8b:
                        val = []
                        for j in reversed(slots):
                            if j not in mem:
                                var = f"pad{len(self.lines)}"
                                self.lines.append(f"(declare-const {var} (_ BitVec 8))")
                                mem[j] = var
                            val.append(mem[j])
                        reg[{0: "a", 6: "si", 7: "di"}[r]] = self.let("(concat "+" ".join(val)+")")
                    else:
                        require(r == 0, "store must use accumulator")
                        for j, slot in enumerate(slots):
                            mem[slot] = part(a, 8*j, 8)
                    pc += disp_at+width
                mark(start, pc)
        walk(i+12, regs, {}, "true", "")
        require(len(seen) == len(code)-2, "undecoded bytes in "+name)
        return ends

    def relation(self, result):
        x = signed("rdi")
        zero, five = bv(0), bv(5)
        if self.op == "observation_gate":
            lost, cached = (part(reg, 0, 8) for reg in ("rdi", "rsi"))
            return same(result, f"(ite (= {lost} #x01) {bv(2)} (ite (= {cached} #x01) {bv(1)} {zero}))")
        if self.op in ("take_fd", "lose_ownership"):
            return same(result, signed("fd0"))
        if self.op == "spawn_errno":
            return same(result, f"(ite (bvsgt {x} {zero}) {zero} "
                        f"(ite (and (bvsge {x} {bv(-4095)}) (bvslt {x} {zero})) (bvneg {x}) {five}))")
        if self.op == "stop_errno":
            return same(result, f"(ite (bvule {x} {bv(4095)}) {x} {five})")
        require(self.op == "decode_wait", "unknown helper")
        # This baseline layout uses the low byte for the discriminator.
        # Payload starts at byte 4 for i32 and byte 1 for u8. Ignore padding.
        tag, byte, error = part(result, 0, 8), part(result, 8, 8), part(result, 32, 32)
        return (f"(ite (or (bvslt {x} {bv(-4095)}) (bvsgt {x} {bv(320)})) (= {tag} #x00) "
                f"(ite (bvslt {x} {zero}) (and (= {tag} #x01) (= {error} {part('(bvneg '+x+')', 0, 32)})) "
                f"(ite (= {x} {zero}) (= {tag} #x02) "
                f"(ite (bvule {x} {bv(256)}) "
                f"(and (= {tag} #x03) (= {byte} {part(add(x, -1), 0, 8)})) "
                f"(and (= {tag} #x04) (= {byte} {part(add(x, -256), 0, 8)}))))))")

    def query(self):
        self.paths = self.run(self.op, 0, {"di": "rdi", "si": "rsi"})
        cover = []
        for guard, result, effects in self.paths:
            require(effects == {"lose_ownership": "LRW", "take_fd": "RW"}.get(self.op, ""),
                    "wrong argument effects")
            cover.append(guard)
            self.goals.append(f"(=> {guard} {self.relation(result)})")
        self.goals.append("(or "+" ".join(cover)+")")
        return "\n".join([*self.lines, "(assert (not (and", *self.goals, ")))", "(check-sat)"])+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--emit", type=Path)
    args = parser.parse_args()
    image = Image(args.executable.read_bytes())
    print("ELF SHA-256", hashlib.sha256(image.raw).hexdigest())
    if args.emit:
        args.emit.mkdir(parents=True, exist_ok=True)
    for op in NAMES:
        trace = Helpers(image, op)
        query = trace.query()
        if args.emit:
            (args.emit/(op+".smt2")).write_text(query)
        require(solve(query), "counterexample for "+op)
        print(f"PASS {op} ({len(trace.paths)} return paths)")


if __name__ == "__main__":
    main()
