# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""A small, fail-closed x86-64 checker for *named regions* of Rattle PE32+ images.

The only memory a region can use is the caller's specified private frame and
explicit immutable inputs. A control path is followed to a listed cut point,
or refused. This module never loads executable code or runs a project script.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import iced_x86 as ix
import pefile
import z3 as z
from iced_x86 import Mnemonic as M, OpKind as K, Register as R

MASK = (1 << 64) - 1


class Refused(ValueError):
    pass


def require(fact, why):
    if not fact:
        raise Refused(why)


def word(n, width=64):
    return z.BitVecVal(n, width)


def resize(x, bits):
    if x.size() < bits:
        return z.ZeroExt(bits - x.size(), x)
    if x.size() > bits:
        return z.Extract(bits - 1, 0, x)
    return x


def symbol(name, bits=64):
    return z.BitVec(name, bits)


def uint(x, low, high):
    return z.And(z.UGE(x, low), z.ULE(x, high))


def bound_word(x):
    y = z.simplify(x)
    if z.is_bv_value(y):
        return y.as_long()
    s = z.SolverFor("QF_BV")
    s.set(timeout=4000)
    require(s.check() == z.sat, "could not initialize address check")
    n = s.model().eval(y, model_completion=True).as_long()
    s.add(y != n)
    require(s.check() == z.unsat, "variable address outside the declared memory")
    return n


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Image:
    """Only the mapped Rattle layout, with no fixups to the checked code."""

    def __init__(self, data):
        self.data = data
        self.sha256 = sha(data)
        require(4096 <= len(data) <= 64 * 1024 * 1024, "image size")
        p = pefile.PE(data=data, fast_load=True)
        opt = p.OPTIONAL_HEADER
        require(p.FILE_HEADER.Machine == 0x8664 and opt.Magic == 0x20B, "expected PE32+ AMD64")
        require(opt.SectionAlignment == opt.FileAlignment == 4096, "unsupported page layout")
        require(opt.ImageBase % 65536 == 0 and opt.SizeOfImage <= (1 << 32), "image size or alignment")
        require(opt.NumberOfRvaAndSizes == 16 and len(opt.DATA_DIRECTORY) == 16, "data-directory size")
        for i, directory in enumerate(opt.DATA_DIRECTORY):
            if i not in (1, 5, 6, 12):
                require(
                    not directory.VirtualAddress and not directory.Size, "unexpected directory " + str(i)
                )
        require(not p.FILE_HEADER.Characteristics & 0x2000, "a DLL is not a program")
        self.base = opt.ImageBase
        self.entry = opt.AddressOfEntryPoint
        self.code = None
        self.sections = []
        va_end = raw_end = 4096
        for s in p.sections:
            va = s.VirtualAddress
            size = s.Misc_VirtualSize
            raw = s.PointerToRawData
            count = s.SizeOfRawData
            require(va % 4096 == 0 and va >= va_end and va + size <= opt.SizeOfImage, "section placement")
            require(raw % 4096 == 0 and raw >= raw_end and raw + count <= len(data), "section file range")
            va_end = va + max(size, count)
            raw_end = raw + count
            self.sections.append((va, raw, min(count, size)))
            if s.Characteristics & 0x20000000:
                require(
                    self.code is None
                    and not s.Characteristics & 0x80000000
                    and s.Name.rstrip(b"\0") == b".text",
                    "executable section policy",
                )
                self.code = (va, va + min(size, count), raw)
        require(self.code is not None and self.in_text(self.entry), "entry outside text")
        self.imports = {}
        self.iat = opt.DATA_DIRECTORY[12].VirtualAddress
        self.iat_size = opt.DATA_DIRECTORY[12].Size
        require(self.iat % 8 == 0 and self.iat_size % 8 == 0 and self.iat_size >= 8, "import table shape")
        p.parse_data_directories(directories=[1, 5])
        for lib in getattr(p, "DIRECTORY_ENTRY_IMPORT", ()):
            for i in lib.imports:
                rva = i.address - self.base
                require(
                    self.iat <= rva < self.iat + self.iat_size
                    and rva % 8 == 0
                    and i.name
                    and rva not in self.imports,
                    "bad or duplicate import",
                )
                self.imports[rva] = (lib.dll.decode("ascii").lower(), i.name.decode("ascii"))
        require(bool(self.imports), "missing imports")
        # Parse the relocation directory exactly. PE tools may accept truncated
        # blocks for inspection, which is too permissive for a proof boundary.
        d = opt.DATA_DIRECTORY[5]
        reloc = self.mapped(d.VirtualAddress, d.Size)
        at = 0
        while at < len(reloc):
            require(at + 8 <= len(reloc), "short relocation block")
            page, length = struct.unpack_from("<II", reloc, at)
            require(
                page % 4096 == 0 and 8 <= length <= len(reloc) - at and length % 4 == 0,
                "bad relocation block",
            )
            for off in range(at + 8, at + length, 2):
                r = struct.unpack_from("<H", reloc, off)[0]
                if r >> 12 == 0:
                    continue
                pos = page + (r & 4095)
                require(r >> 12 == 10 and not self.overlap(pos, 8), "unsupported relocation into code")
                require(pos + 8 <= self.iat or pos >= self.iat + self.iat_size, "relocated import")
            at += length
        require(not self.overlap(self.iat, self.iat_size), "loader would change code")
        self.decoded = {}
        self.owners = {}

    @classmethod
    def read(cls, path):
        return cls(Path(path).read_bytes())

    def mapped(self, rva, n):
        for v, raw, count in self.sections:
            if v <= rva and rva + n <= v + count:
                return self.data[raw + rva - v : raw + rva - v + n]
        raise Refused("unmapped input")

    def overlap(self, rva, n):
        begin, end, _ = self.code
        return rva < end and begin < rva + n

    def in_text(self, rva):
        begin, end, _ = self.code
        return begin <= rva < end

    def instruction(self, pc):
        if pc not in self.decoded:
            require(self.in_text(pc), "control leaves executable section")
            lo, hi, raw = self.code
            pos = raw + pc - lo
            ins = ix.Decoder(64, self.data[pos : pos + min(15, hi - pc)], ip=pc).decode()
            require(
                not ins.is_invalid
                and not ins.has_lock_prefix
                and not ins.has_rep_prefix
                and not ins.has_repne_prefix
                and not ins.has_segment_prefix,
                "invalid or unsupported prefix at %#x" % pc,
            )
            require(
                ins.next_ip <= hi
                and not ins.is_broadcast
                and not ins.has_op_mask
                and not ins.zeroing_masking
                and not ins.suppress_all_exceptions,
                "unsupported encoding",
            )
            for at in range(pc, ins.next_ip):
                require(self.owners.setdefault(at, pc) == pc, "overlapping instructions")
            self.decoded[pc] = ins
        return self.decoded[pc]


# Flag consumers are listed exhaustively. No guessed default for an undefined flag.
JUMPS = {M.JB: "b", M.JAE: "ae", M.JA: "a", M.JBE: "be", M.JE: "e", M.JNE: "ne", M.JL: "l", M.JGE: "ge"}
MOVES = {M.CMOVB: "b", M.CMOVAE: "ae", M.CMOVA: "a", M.CMOVBE: "be", M.CMOVE: "e", M.CMOVNE: "ne"}
SETS = {M.SETAE: "ae", M.SETB: "b", M.SETE: "e", M.SETNE: "ne", M.SETA: "a", M.SETBE: "be"}
IMMS = (
    K.IMMEDIATE8,
    K.IMMEDIATE16,
    K.IMMEDIATE32,
    K.IMMEDIATE64,
    K.IMMEDIATE8TO16,
    K.IMMEDIATE8TO32,
    K.IMMEDIATE8TO64,
    K.IMMEDIATE32TO64,
)
NAMES = (
    "rax",
    "rcx",
    "rdx",
    "rbx",
    "rsp",
    "rbp",
    "rsi",
    "rdi",
    "r8",
    "r9",
    "r10",
    "r11",
    "r12",
    "r13",
    "r14",
    "r15",
)
REGS = {getattr(R, n.upper()): n for n in NAMES}


def reg(r):
    top = ix.RegisterExt.full_register(r)
    require(top in REGS and r not in (R.AH, R.BH, R.CH, R.DH), "unsupported register")
    return REGS[top], 8 * ix.RegisterExt.size(r)


class State:
    def __init__(self, name, frame=(0, 0x500)):
        self.r = {k: symbol(name + "_" + k) for k in NAMES}
        self.name = name
        self.frame = frame
        self.strict_stack = False
        self.image = symbol(name + "_image")
        self.stack = self.r["rsp"]
        self.mem = {}
        self.readonly = {}
        self.touched = set()
        self.equations = []
        self.pc = z.BoolVal(True)
        self.cf = self.zf = self.lt = None
        self.route = ()

    def copy(self):
        new = object.__new__(State)
        new.__dict__ = self.__dict__.copy()
        new.r = self.r.copy()
        new.mem = self.mem.copy()
        new.touched = self.touched.copy()
        new.equations = self.equations.copy()
        return new

    def addr(self, ins):
        if ins.is_ip_rel_memory_operand:
            require(ins.memory_base == R.RIP, "32-bit IP-relative address")
            return self.image + word(ins.ip_rel_memory_address)
        a = word(ins.memory_displacement)
        for r, scale in [(ins.memory_base, 1), (ins.memory_index, ins.memory_index_scale)]:
            if r != R.NONE:
                n, w = reg(r)
                require(w == 64, "unsupported address width")
                a = a + self.r[n] * scale
        return z.simplify(a)

    def locate(self, addr, writing=False):
        if not writing:
            for k in self.readonly:
                if z.is_true(z.simplify(addr == k)):
                    return k
        off = z.simplify(addr - self.stack)
        if z.is_bv_value(off) or self.strict_stack:
            d = bound_word(off)
            d = d - (1 << 64) if d >= 1 << 63 else d
            require(
                self.frame[0] <= d and d + 8 <= self.frame[1] and d % 8 == 0,
                "outside private aligned frame: %d" % d,
            )
            if self.strict_stack:
                delta = bound_word(self.r["rsp"] - self.stack)
                delta = delta - (1 << 64) if delta >= 1 << 63 else delta
                require(delta <= d, "use below stack pointer")
            return d
        raise Refused("undeclared memory address: " + str(addr)[:120])

    def load(self, addr):
        slot = self.locate(addr)
        if isinstance(slot, int):
            return self.mem.setdefault(slot, symbol("%s_cell_%d" % (self.name, slot)))
        return self.readonly[slot]

    def store(self, addr, value):
        require(value.size() == 64, "non-word store")
        slot = self.locate(addr, True)
        self.mem[slot] = value
        self.touched.add(slot)

    def width(self, ins, i):
        if ins.op_kind(i) == K.REGISTER:
            return reg(ins.op_register(i))[1]
        require(ins.op_kind(i) == K.MEMORY, "expected register or memory")
        bits = 8 * ix.MemorySizeExt.size(ins.memory_size)
        require(bits == 64, "only complete aligned memory words are supported")
        return bits

    def read(self, ins, i, bits=None):
        kind = ins.op_kind(i)
        if kind == K.REGISTER:
            n, w = reg(ins.op_register(i))
            x = resize(self.r[n], w)
        elif kind == K.MEMORY:
            self.width(ins, i)
            x = self.load(self.addr(ins))
        else:
            require(kind in IMMS and bits is not None, "unsupported input operand")
            x = word(ins.immediate(i), bits)
        if bits is not None:
            require(x.size() == bits, "width mismatch")
        return x

    def write(self, ins, i, value):
        w = self.width(ins, i)
        require(value.size() == w, "result width")
        if ins.op_kind(i) == K.MEMORY:
            self.store(self.addr(ins), value)
            return
        n, _ = reg(ins.op_register(i))
        if w in (32, 64):
            self.r[n] = resize(value, 64)
        else:
            self.r[n] = z.Concat(z.Extract(63, w, self.r[n]), value)

    def condition(self, how):
        need = {
            "b": (self.cf,),
            "ae": (self.cf,),
            "l": (self.lt,),
            "ge": (self.lt,),
            "e": (self.zf,),
            "ne": (self.zf,),
            "a": (self.cf, self.zf),
            "be": (self.cf, self.zf),
        }
        require(all(v is not None for v in need[how]), "read of an unmodelled flag")
        if how == "b":
            return self.cf
        if how == "ae":
            return z.Not(self.cf)
        if how == "e":
            return self.zf
        if how == "ne":
            return z.Not(self.zf)
        if how == "l":
            return self.lt
        if how == "ge":
            return z.Not(self.lt)
        if how == "a":
            return z.Not(z.Or(self.cf, self.zf))
        return z.Or(self.cf, self.zf)

    def step(self, i):
        m = i.mnemonic
        w = self.width(i, 0)
        if m == M.MOV:
            self.write(i, 0, self.read(i, 1, w))
        elif m in (M.MOVZX, M.MOVSXD):
            src = self.read(i, 1)
            require(src.size() < w, "narrowing extension")
            self.write(i, 0, resize(src, w) if m == M.MOVZX else z.SignExt(w - src.size(), src))
        elif m == M.LEA:
            require(i.op_kind(1) == K.MEMORY, "LEA operand")
            self.write(i, 0, resize(self.addr(i), w))
        elif m == M.MULX:
            require(w == 64 and i.op_count == 3, "MULX operand")
            # Intel specifies that coincident destinations keep the high half.
            from bounded import replace_product

            operand, other = self.r["rdx"], self.read(i, 2, 64)
            full = z.ZeroExt(64, operand) * z.ZeroExt(64, other)
            replace_product(self, z.Extract(127, 64, full), operand, other)
            self.write(i, 1, z.Extract(63, 0, full))
            self.write(i, 0, z.Extract(127, 64, full))
        elif m == M.IMUL:
            require(i.op_count in (2, 3), "implicit IMUL")
            self.write(i, 0, self.read(i, i.op_count - 2, w) * self.read(i, i.op_count - 1, w))
            self.cf = self.zf = self.lt = None
        elif m in MOVES:
            val = self.read(i, 1, w)
            self.write(i, 0, z.If(self.condition(MOVES[m]), val, self.read(i, 0)))
        elif m in SETS:
            self.write(i, 0, z.If(self.condition(SETS[m]), word(1, 8), word(0, 8)))
        elif m in (M.SHL, M.SHR):
            require(i.op_kind(1) == K.IMMEDIATE8 and w in (32, 64), "unsupported shift")
            n = i.immediate(1) % (64 if w == 64 else 32)
            if n:
                v = self.read(i, 0)
                out = v * word(1 << n, w) if m == M.SHL else z.LShR(v, n)
                self.write(i, 0, out)
                self.zf = out == 0
                self.lt = self.cf = None
        elif m in (M.CMP, M.SUB, M.ADD, M.ADC, M.INC, M.TEST, M.AND, M.OR, M.XOR):
            x = self.read(i, 0)
            y = word(1, w) if m == M.INC else self.read(i, 1, w)
            if m in (M.CMP, M.SUB):
                out = x - y
                self.cf, self.lt = z.ULT(x, y), x < y
            elif m in (M.ADD, M.ADC, M.INC):
                carry = (
                    z.If(self.condition("b"), word(1, w + 1), word(0, w + 1))
                    if m == M.ADC
                    else word(0, w + 1)
                )
                ext = z.ZeroExt(1, x) + z.ZeroExt(1, y) + carry
                out = resize(ext, w) if m == M.ADC else x + y
                if m != M.INC:
                    self.cf = z.Extract(w, w, ext) == 1
                self.lt = None
            else:
                out = x & y if m in (M.TEST, M.AND) else (x ^ y if m == M.XOR else x | y)
                self.cf, self.lt = z.BoolVal(False), out < 0
            self.zf = out == 0
            if m not in (M.CMP, M.TEST):
                self.write(i, 0, out)
        else:
            raise Refused("unsupported instruction at %#x: %s" % (i.ip, i))


def paths(image, start, state, stops):
    """Explore both successors of all branches. No loop unrolling, no omitted branch."""
    todo = [(start, state)]
    out = []
    cost = 0
    while todo:
        pc, s = todo.pop()
        while pc not in stops:
            cost += 1
            require(cost <= 25000 and len(s.route) < 1024, "excessive path count or length")
            require(pc not in s.route, "loop in a finite proof region")
            s.route += (pc,)
            ins = image.instruction(pc)
            if ins.mnemonic == M.JMP or ins.mnemonic in JUMPS:
                require(ins.op_kind(0) == K.NEAR_BRANCH64, "indirect transfer outside import proof")
                dest = ins.near_branch_target
                if ins.mnemonic == M.JMP:
                    pc = dest
                    continue
                cond = s.condition(JUMPS[ins.mnemonic])
                taken = s.copy()
                taken.pc = z.And(s.pc, cond)
                todo.append((dest, taken))
                s.pc = z.And(s.pc, z.Not(cond))
            else:
                s.step(ins)
            pc = ins.next_ip
        require(len(s.route) > 0 and image.in_text(pc), "invalid proof cut")
        out.append((pc, s))
    return out


def theorem(name, pre, conclusions, *, save=None, timeout=120000):
    """Discharge the negation, and separately require a feasible domain."""
    q = z.SolverFor("QF_BV")
    q.set(timeout=timeout)
    q.add(pre)
    require(q.check() == z.sat, name + ": empty or undecided domain")
    require(bool(conclusions), "no postcondition")
    q.add(z.Not(z.And(*conclusions)))
    if save is not None:
        with (Path(save) / (name + ".smt2")).open("x", encoding="utf-8", newline="\n") as fh:
            fh.write(q.to_smt2())
    verdict = q.check()
    if verdict == z.sat:
        raise Refused(name + ": counterexample " + str(q.model())[:660])
    require(verdict == z.unsat, name + ": no proof (" + q.reason_unknown() + ")")
    return dict(name=name, result="unsat", obligations=len(conclusions))


def coverage(image, results):
    used = sorted({pc for _, s in results for pc in s.route})
    data = b"".join(struct.pack("<I", pc) + image.mapped(pc, image.decoded[pc].len) for pc in used)
    return dict(
        paths=len(results),
        instructions=len(used),
        code_sha256=sha(data),
        cuts=sorted(set(hex(pc) for pc, s in results)),
    )
