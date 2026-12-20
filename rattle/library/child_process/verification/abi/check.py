#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Translation validation for four Linux x86-64 Rattle foreign calls."""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys

sys.dont_write_bytecode = True
from image import Image, require

# One register per word. A slice expands to an address followed by a length.
ABI = {"spawn": ("word", "word", "word"), "wait": ("i32", "i32"),
       "stop": ("i32", "word", "i32"), "release": ("i32",)}
REGS = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
ARG = ("rdi", "rsi", "rdx")
SAVED = ("rbp", "rbx", "r12", "r13", "r14", "r15")


def bv(x):
    return f"#x{x & ((1 << 64)-1):016x}"


def add(x, n):
    return f"(bvadd {x} {bv(n)})"


def signed(x):
    return f"((_ sign_extend 32) ((_ extract 31 0) {x}))"


def same(x, y):
    return f"(= {x} {y})"


def aligned(x, alignment):
    return same(f"(bvand {x} {bv(alignment-1)})", bv(0))


class Trace:
    """Straight-line symbolic machine. Every conditional branch has a proof goal."""

    def __init__(self, image, op):
        self.image, self.op = image, op
        self.lines = ["(set-logic QF_BV)"]
        self.goals = []
        self.reg = {r: self.input("in_"+r) for r in REGS}
        self.stack = [("in_rsp", self.input("caller_pc"))]
        self.floor = add("in_rsp", -512)
        self.after_call = None
        self.count = 0
        # Incoming stack is aligned to a word. Do not assume it is C aligned.
        for condition in (aligned("in_rsp", 8), f"(bvuge in_rsp {bv(4096)})",
                          f"(bvult in_rsp {bv(1 << 47)})",
                          f"(bvule in_r15 {self.floor})"):
            self.lines.append(f"(assert {condition})")
        self.lines.append("(check-sat)")  # detect inconsistent assumptions

    def input(self, name):
        self.lines.append(f"(declare-const {name} (_ BitVec 64))")
        return name

    def let(self, expression):
        name = f"v{len(self.lines)}"
        self.lines.append(f"(define-fun {name} () (_ BitVec 64) {expression})")
        return name

    def check_addr(self, address):
        self.goals.extend([aligned(address, 8),
                           f"(bvule {self.floor} {address})",
                           f"(bvule {address} in_rsp)"])
        if self.after_call is not None:
            # No load may rely on the contents of the foreign callee's stack.
            self.goals.append(f"(bvule {self.after_call} {address})")

    def store(self, address, value, top):
        self.check_addr(address)
        self.goals.append(f"(bvult {address} {top})")
        self.stack.append((address, value))

    def load(self, address):
        self.check_addr(address)
        hits, value = [], bv(0)
        for slot, data in self.stack:
            hits.append(same(slot, address))
            value = f"(ite {hits[-1]} {data} {value})"
        self.goals.append("(or " + " ".join(hits) + ")")
        return self.let(value)

    def foreign(self):
        r = self.reg
        # RSP now points to the adapter's return PC at C entry.
        self.goals.append(aligned(add(r["rsp"], 8), 16))
        for reg, kind in zip(ARG, ABI[self.op]):
            expected = "in_"+reg
            if kind == "i32":
                expected = signed(expected)
            self.goals.append(same(r[reg], expected))
        # Model an ABI-conforming return with arbitrary high bits in RAX.
        for reg in REGS:
            if reg not in SAVED and reg != "rsp":
                r[reg] = self.input("c_"+reg)
        self.after_call = self.let(add(r["rsp"], 8))

    def run(self, wrapper, adapter, veneer, overflow, outer=True):
        # Only decode this compiler's small instruction subset. Unsupported
        # addressing modes, operations, padding and branch targets are errors.
        r = self.reg
        start, code, _ = wrapper if outer else adapter
        top = r["rsp"]
        i, calls, guards = 0, 0, 0
        while i < len(code):
            self.count += 1
            b = code[i:]
            if b[0] == 0xc3:  # RET
                require(calls == guards == 1 and b[1:] == (b"\x0f\x0b" if outer else b""),
                        "unexpected function tail or control flow")
                self.goals.append(same(r["rsp"], top))
                if outer:
                    self.goals.append(same(self.load(r["rsp"]), "caller_pc"))
                    r["rsp"] = self.let(add(r["rsp"], 8))
                return
            if b[0] == 0xe8:  # CALL rel32
                calls += 1
                ret = start + i + 5
                dest = ret + struct.unpack_from("<i", b, 1)[0]
                require(guards == 1 and calls == 1 and dest == (adapter[0] if outer else veneer),
                        "wrong call target or order")
                slot = self.let(add(r["rsp"], -8))
                self.store(slot, bv(ret), top)
                r["rsp"] = slot
                if outer:
                    self.run(wrapper, adapter, veneer, overflow, False)
                    self.goals.append(same(self.load(r["rsp"]), bv(ret)))
                else:
                    self.foreign()
                    # The C function returns to its own saved PC by contract.
                r["rsp"] = self.let(add(r["rsp"], 8))
                i += 5
                continue
            if b.startswith(bytes.fromhex("493bc70f8c")):  # CMP RAX,R15 / JL
                guards += 1
                require(start+i+9+struct.unpack_from("<i", b, 5)[0] == overflow,
                        "unexpected guard target")
                self.goals.append(f"(bvsge {r['rax']} {r['r15']})")
                i += 9
                continue
            if b.startswith(bytes.fromhex("48c7c0")):
                r["rax"] = bv(struct.unpack_from("<i", b, 3)[0])
                i += 7
                continue
            if b.startswith(bytes.fromhex("4803c4")):
                r["rax"] = self.let(f"(bvadd {r['rax']} {r['rsp']})")
                i += 3
                continue
            if b.startswith(bytes.fromhex("4883e0")):
                mask = bv(struct.unpack_from("<b", b, 3)[0])
                r["rax"] = self.let(f"(bvand {r['rax']} {mask})")
                i += 4
                continue
            rex, opcode, modrm = b[:3]
            require(rex in (0x48, 0x49, 0x4c), "unsupported prefix")
            dst = REGS[(modrm >> 3 & 7) + (8 if rex & 4 else 0)]
            base = REGS[(modrm & 7) + (8 if rex & 1 else 0)]
            mode = modrm >> 6
            if mode == 3:
                require(opcode in (0x8b, 0x63), "unsupported register operation")
                r[dst] = r[base] if opcode == 0x8b else self.let(signed(r[base]))
                i += 3
                continue
            require(mode == 1 and base in ("rsp", "rbp", "r10"), "unsupported memory operand")
            disp = 3
            if base == "rsp":
                require(b[3] == 0x24, "unsupported SIB")
                disp += 1
            address = self.let(add(r[base], struct.unpack_from("<b", b, disp)[0]))
            if opcode == 0x8d:
                r[dst] = address
            elif opcode == 0x89:
                self.store(address, r[dst], top)
            elif opcode == 0x8b:
                r[dst] = self.load(address)
            else:
                raise ValueError("unsupported memory operation")
            i += disp+1
        raise ValueError("missing return")

    def query(self):
        name = "rt_child_"+self.op
        wrapper = self.image.function("child_process::"+name)
        adapter = self.image.function("child_process::"+name+"::adapter")
        veneer, _, _ = self.image.resolve(name)
        overflow, trap, _ = self.image.function("_overflow")
        require(trap == bytes.fromhex("cc0f0b"), "unknown stack trap")
        self.run(wrapper, adapter, veneer, overflow)
        for reg in SAVED:
            self.goals.append(same(self.reg[reg], "in_"+reg))
        self.goals.append(same(self.reg["rsp"], add("in_rsp", 8)))
        if self.op != "release":
            self.goals.append(same(self.reg["rax"], signed("c_rax")))
        self.lines.extend(["(assert (not (and", *self.goals, ")))", "(check-sat)"])
        return "\n".join(self.lines)+"\n"


def solve(query):
    result = subprocess.run([os.environ.get("Z3", "z3"), "-in", "-smt2"],
                            input=query, text=True, capture_output=True, timeout=30)
    require(result.returncode == 0 and not result.stderr, "Z3 error")
    answers = result.stdout.split()
    require(answers in (["sat", "unsat"], ["sat", "sat"]), "missing or inconclusive verdict")
    return answers[-1] == "unsat"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--emit", type=Path, help="Also write each SMT-LIB query here")
    args = parser.parse_args()
    image = Image(args.executable.read_bytes())
    print("ELF SHA-256", hashlib.sha256(image.raw).hexdigest())
    if args.emit:
        args.emit.mkdir(parents=True, exist_ok=True)
    for op in ABI:
        trace = Trace(image, op)
        query = trace.query()
        if args.emit:
            (args.emit/(op+".smt2")).write_text(query)
        require(solve(query), "ABI counterexample for "+op)
        print(f"PASS {op} ({trace.count} decoded steps, {len(trace.goals)} predicates)")


if __name__ == "__main__":
    main()
