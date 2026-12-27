#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Translation-validate actual x86-64 scalar launch-guard leaf bytes with Z3.

The small decoder accepts only the instructions present in these scalar leaves.
Unsupported instructions, memory accesses, branches outside the leaf, cycles,
undefined-flag reads, or possible integer division traps fail the audit.

Scope: arbitrary 64-bit argument words at scalar body entry, return in RAX,
under the stated x86 instruction model. Export stubs and adapters are bound and
audited, not formally proved. Runtime stack setup, loader, compiler, the decoder,
Z3, CPU implementation and CUDA/GPU behavior are not proved here.
"""
from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import mmap
from pathlib import Path
import re
import struct
import subprocess
import time

MASK64 = (1 << 64) - 1
MAX_I64 = (1 << 63) - 1
REGS = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"]
ARGS = {
    "rattle_launch_elements": ["rows", "cols"],
    "rattle_launch_grid": ["rows", "rpc"],
    "rattle_launch_span_end": ["base", "capacity", "required", "alignment"],
    "rattle_launch_disjoint": ["a", "a_bytes", "b", "b_bytes"],
    "rattle_launch_vector4": ["cols", "base"],
    "rattle_launch_small_row": ["block", "warp", "rows"],
}
ABI_REGS = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"]
MUTATIONS = {
    "rattle_launch_elements": ("multiply by rows instead of columns", "480faffe", "480fafff"),
    "rattle_launch_grid": ("ceiling bias 7 becomes 6", "4883c707", "4883c706"),
    "rattle_launch_span_end": ("add required becomes subtract required", "4903f8", "492bf8"),
    "rattle_launch_disjoint": ("adjacency comparison <= becomes <", "483bf27e13", "483bf27c13"),
    "rattle_launch_vector4": ("row-width alignment mask 3 becomes 1", "40f6c703", "40f6c701"),
    "rattle_launch_small_row": ("tail comparison >= becomes >", "483bc273e0", "483bc277e0"),
}


def bv(n: int, width: int = 64) -> str:
    return f"(_ bv{n & ((1 << width) - 1)} {width})"


def op(name: str, *xs: str) -> str:
    return f"({name} {' '.join(xs)})"


def eq(a: str, b: str) -> str:
    return op("=", a, b)


def both(*xs: str) -> str:
    return op("and", *xs) if xs else "true"


def either(*xs: str) -> str:
    return op("or", *xs) if xs else "false"


def neg(x: str) -> str:
    return op("not", x)


def ite(c: str, a: str, b: str) -> str:
    return op("ite", c, a, b)


class Terms:
    def __init__(self):
        self.declarations: dict[str, str] = {}
        self.definitions: list[str] = []

    def var(self, name: str, sort: str = "(_ BitVec 64)") -> str:
        old = self.declarations.setdefault(name, sort)
        if old != sort:
            raise ValueError("variable sort collision")
        return name

    def term(self, expression: str, sort: str = "(_ BitVec 64)") -> str:
        name = f"t{len(self.definitions)}"
        self.definitions.append(f"(define-fun {name} () {sort} {expression})")
        return name

    def bool(self, expression: str) -> str:
        return self.term(expression, "Bool")

    def script(self, formula: str) -> str:
        declarations = [f"(declare-fun {name} () {sort})" for name, sort in self.declarations.items()]
        return "\n".join(["(set-logic QF_BV)", *declarations, *self.definitions,
                          f"(assert {formula})"])


class NativeZ3:
    """Minimal libz3 binding; formulas are generated SMT-LIB bit-vector terms."""
    def __init__(self, timeout_ms: int):
        self.timeout_ms = timeout_ms
        self.lib = L = C.CDLL("libz3.so.4")
        p, u, i, s = C.c_void_p, C.c_uint, C.c_int, C.c_char_p
        signatures = {
            "Z3_mk_config": ([], p), "Z3_del_config": ([p], None),
            "Z3_set_param_value": ([p, s, s], None), "Z3_mk_context": ([p], p),
            "Z3_del_context": ([p], None), "Z3_mk_solver": ([p], p),
            "Z3_mk_solver_for_logic": ([p, p], p),
            "Z3_solver_inc_ref": ([p, p], None), "Z3_solver_dec_ref": ([p, p], None),
            "Z3_solver_from_string": ([p, p, s], None), "Z3_solver_check": ([p, p], i),
            "Z3_solver_get_reason_unknown": ([p, p], s),
            "Z3_solver_get_model": ([p, p], p), "Z3_model_inc_ref": ([p, p], None),
            "Z3_model_dec_ref": ([p, p], None), "Z3_mk_string_symbol": ([p, s], p),
            "Z3_mk_bv_sort": ([p, u], p), "Z3_mk_const": ([p, p, p], p),
            "Z3_model_eval": ([p, p, p, C.c_bool, C.POINTER(p)], C.c_bool),
            "Z3_get_numeral_uint64": ([p, p, C.POINTER(C.c_uint64)], C.c_bool),
            "Z3_get_error_code": ([p], i), "Z3_get_error_msg": ([p, i], s),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(L, name); fn.argtypes = args; fn.restype = result
        L.Z3_get_version.argtypes = [C.POINTER(u)] * 4
        vals = [u() for _ in range(4)]
        L.Z3_get_version(*(C.byref(v) for v in vals))
        self.version = ".".join(str(v.value) for v in vals)
        self.error_handler_type = C.CFUNCTYPE(None, p, i)
        L.Z3_set_error_handler.argtypes = [p, self.error_handler_type]

    def check(self, script: str, watched: list[str]) -> dict:
        L = self.lib
        cfg = L.Z3_mk_config()
        L.Z3_set_param_value(cfg, b"timeout", str(self.timeout_ms).encode())
        ctx = L.Z3_mk_context(cfg); L.Z3_del_config(cfg)
        errors = []
        callback = self.error_handler_type(lambda _ctx, code: errors.append(code))
        L.Z3_set_error_handler(ctx, callback)
        solver = L.Z3_mk_solver_for_logic(ctx, L.Z3_mk_string_symbol(ctx, b"QF_BV"))
        L.Z3_solver_inc_ref(ctx, solver)
        started = time.monotonic()
        try:
            L.Z3_solver_from_string(ctx, solver, script.encode())
            if errors:
                raise ValueError(L.Z3_get_error_msg(ctx, errors[0]).decode())
            rc = L.Z3_solver_check(ctx, solver)
            result = {"status": {-1: "UNSAT", 0: "UNKNOWN", 1: "SAT"}[rc],
                      "elapsed_ms": round((time.monotonic() - started) * 1000, 3)}
            if rc == 0:
                result["reason"] = L.Z3_solver_get_reason_unknown(ctx, solver).decode()
            if rc == 1:
                model = L.Z3_solver_get_model(ctx, solver); L.Z3_model_inc_ref(ctx, model)
                values = {}
                for name in watched:
                    ast = L.Z3_mk_const(ctx, L.Z3_mk_string_symbol(ctx, name.encode()), L.Z3_mk_bv_sort(ctx, 64))
                    val = C.c_void_p(); num = C.c_uint64()
                    if not L.Z3_model_eval(ctx, model, ast, True, C.byref(val)):
                        raise ValueError("could not evaluate model input")
                    if not L.Z3_get_numeral_uint64(ctx, val, C.byref(num)):
                        raise ValueError("non-concrete bit-vector input")
                    v = num.value
                    values[name] = v - (1 << 64) if v >= (1 << 63) else v
                result["counterexample"] = values
                L.Z3_model_dec_ref(ctx, model)
            return result
        finally:
            L.Z3_solver_dec_ref(ctx, solver)
            L.Z3_del_context(ctx)


JCC = {0x72: "b", 0x73: "ae", 0x74: "e", 0x75: "ne", 0x76: "be",
       0x77: "a", 0x78: "s", 0x7C: "l", 0x7D: "ge", 0x7E: "le", 0x7F: "g"}


def decode(buf: bytes, pc: int) -> tuple[int, tuple]:
    i, rex = pc, 0
    if 0x40 <= buf[i] <= 0x4F:
        rex = buf[i]; i += 1
    w, rr, rx, rb = (rex >> 3) & 1, (rex >> 2) & 1, (rex >> 1) & 1, rex & 1
    width = 64 if w else 32
    code = buf[i]; i += 1
    if code == 0xC3 and not rex:
        return i, ("ret",)
    if code in JCC and not rex:
        disp = struct.unpack_from("<b", buf, i)[0]; i += 1
        return i, ("jcc", JCC[code], i + disp)
    if code == 0xEB and not rex:
        disp = struct.unpack_from("<b", buf, i)[0]; i += 1
        return i, ("jmp", i + disp)
    if code == 0x99 and w:
        return i, ("cqo",)
    if 0xB8 <= code <= 0xBF:
        dest = REGS[(code - 0xB8) | (rb << 3)]
        imm = struct.unpack_from("<Q" if w else "<I", buf, i)[0]; i += width // 8
        return i, ("mov_imm", width, dest, imm)
    if code == 0x0F:
        second = buf[i]; i += 1
        if second != 0xAF or not w:
            raise ValueError(f"unsupported 0f opcode at {pc:#x}")
        modrm = buf[i]; i += 1
        if modrm >> 6 != 3:
            raise ValueError("memory imul outside scalar model")
        return i, ("imul", 64, REGS[((modrm >> 3) & 7) | (rr << 3)], REGS[(modrm & 7) | (rb << 3)])
    modrm = buf[i]; i += 1
    mod, field, rm = modrm >> 6, (modrm >> 3) & 7, modrm & 7
    reg, base = REGS[field | (rr << 3)], REGS[rm | (rb << 3)]
    if code == 0x8D and w:
        if mod == 3 or (mod == 0 and rm == 5):
            raise ValueError("unsupported LEA addressing")
        index, scale = None, 1
        if rm == 4:
            sib = buf[i]; i += 1
            scale, idx, bs = 1 << (sib >> 6), (sib >> 3) & 7, sib & 7
            index = None if idx == 4 and not rx else REGS[idx | (rx << 3)]
            if mod == 0 and bs == 5:
                raise ValueError("LEA with no base outside model")
            base = REGS[bs | (rb << 3)]
        disp = 0
        if mod in (1, 2):
            disp = struct.unpack_from("<b" if mod == 1 else "<i", buf, i)[0]
            i += 1 if mod == 1 else 4
        return i, ("lea", reg, base, index, scale, disp)
    if mod != 3:
        raise ValueError(f"memory operand outside model at {pc:#x}")
    if code in (0x8B, 0x89):
        dst, src = (reg, base) if code == 0x8B else (base, reg)
        return i, ("mov_rr", width, dst, src)
    reverse = {0x85: "test", 0x39: "cmp", 0x01: "add", 0x29: "sub", 0x31: "xor"}
    direct = {0x3B: "cmp", 0x03: "add", 0x2B: "sub", 0x33: "xor"}
    if code in reverse:
        return i, (reverse[code], width, base, reg)
    if code in direct:
        return i, (direct[code], width, reg, base)
    if code in (0x81, 0x83) and field in (0, 5, 7):
        imm = struct.unpack_from("<b" if code == 0x83 else "<i", buf, i)[0]
        i += 1 if code == 0x83 else 4
        return i, ({0: "add", 5: "sub", 7: "cmp"}[field] + "_imm", width, base, imm)
    if code == 0xC7 and field == 0:
        imm = struct.unpack_from("<i", buf, i)[0]; i += 4
        return i, ("mov_imm", width, base, imm)
    if code == 0xC1 and field == 5 and w:
        count = buf[i] & 63; i += 1
        return i, ("shr", 64, base, count)
    if code == 0xF6 and field == 0 and rex:
        imm = buf[i]; i += 1
        return i, ("test_imm", 8, base, imm)
    if code == 0xF7 and field == 7 and w:
        return i, ("idiv", base)
    raise ValueError(f"unsupported opcode {code:#x}, rex={rex:#x} at {pc:#x}")


def decode_all(raw: bytes) -> dict[int, tuple[int, tuple]]:
    decoded = {}
    pc = 0
    while pc < len(raw):
        nxt, ins = decode(raw, pc)
        if not pc < nxt <= len(raw):
            raise ValueError("instruction exceeds leaf")
        decoded[pc] = (nxt, ins); pc = nxt
    for offset, (_, ins) in decoded.items():
        if ins[0] in ("jcc", "jmp"):
            target = ins[2] if ins[0] == "jcc" else ins[1]
            if target not in decoded:
                raise ValueError(f"branch at {offset:#x} leaves instruction boundaries")
    return decoded


def low(x: str, width: int) -> str:
    return x if width == 64 else f"((_ extract {width - 1} 0) {x})"


def sign(x: str, width: int) -> str:
    return eq(f"((_ extract {width - 1} {width - 1}) {x})", bv(1, 1))


def symbolic(raw: bytes, names: list[str], terms: Terms) -> tuple[str, list[str], int]:
    decoded = decode_all(raw)
    regs = {r: terms.var("entry_" + r) for r in REGS}
    for name, reg in zip(names, ABI_REGS):
        regs[reg] = terms.var(name)
    # Flags before the first flag-writing instruction may have any value.
    flags = {f: terms.var("entry_" + f, "Bool") for f in ("zf", "sf", "cf", "of")}
    traps: list[str] = []

    def condition(cc: str, f: dict) -> str:
        used = {
            "b": ["cf"], "ae": ["cf"], "e": ["zf"], "ne": ["zf"],
            "be": ["cf", "zf"], "a": ["cf", "zf"], "s": ["sf"],
            "l": ["sf", "of"], "ge": ["sf", "of"],
            "le": ["zf", "sf", "of"], "g": ["zf", "sf", "of"],
        }[cc]
        if any(f[k] is None for k in used):
            raise ValueError("conditional reads an undefined instruction flag")
        z, s, c, o = (f[k] for k in ("zf", "sf", "cf", "of"))
        return {"b": c, "ae": neg(c), "e": z, "ne": neg(z), "be": either(c, z),
                "a": both(neg(c), neg(z)), "s": s, "l": neg(eq(s, o)),
                "ge": eq(s, o), "le": either(z, neg(eq(s, o))),
                "g": both(neg(z), eq(s, o))}[cc]

    def write(r: dict, dest: str, val: str, width: int) -> None:
        if dest in ("rbx", "rbp", "rsp", "r12", "r13", "r14", "r15"):
            raise ValueError("leaf modifies a nonvolatile or stack register")
        if width == 32:
            val = f"((_ zero_extend 32) {val})"
        if width not in (32, 64):
            raise ValueError("byte register writes not implemented")
        r[dest] = terms.term(val)

    def alu_flags(kind: str, a: str, b: str, val: str, width: int) -> dict:
        result = {"zf": terms.bool(eq(val, bv(0, width))), "sf": terms.bool(sign(val, width))}
        if kind in ("xor", "test"):
            result.update(cf="false", of="false")
        elif kind in ("sub", "cmp"):
            result["cf"] = terms.bool(op("bvult", a, b))
            result["of"] = terms.bool(both(neg(eq(sign(a, width), sign(b, width))),
                                                neg(eq(sign(val, width), sign(a, width)))))
        elif kind == "add":
            result["cf"] = terms.bool(op("bvult", val, a))
            result["of"] = terms.bool(both(eq(sign(a, width), sign(b, width)),
                                                neg(eq(sign(val, width), sign(a, width)))))
        else:
            raise ValueError("unknown flag producer")
        return result

    def run(pc: int, r: dict, f: dict, path: str, visited: frozenset[int]) -> str:
        if pc in visited or len(visited) > 160:
            raise ValueError("cycle or excessive scalar path")
        visited = visited | {pc}
        nxt, ins = decoded[pc]
        kind = ins[0]
        r, f = dict(r), dict(f)
        if kind == "ret":
            return r["rax"]
        if kind == "mov_imm":
            _, width, dst, value = ins; write(r, dst, bv(value, width), width)
        elif kind == "mov_rr":
            _, width, dst, src = ins; write(r, dst, low(r[src], width), width)
        elif kind == "lea":
            _, dst, base, index, scale, disp = ins
            val = r[base]
            if index is not None:
                val = op("bvadd", val, op("bvmul", r[index], bv(scale)))
            write(r, dst, op("bvadd", val, bv(disp)), 64)
        elif kind in ("add", "sub", "xor", "cmp", "test", "add_imm", "sub_imm", "cmp_imm", "test_imm"):
            _, width, dst, src = ins
            base_kind = kind.removesuffix("_imm")
            a = low(r[dst], width)
            b = bv(src, width) if kind.endswith("_imm") else low(r[src], width)
            opname = {"add": "bvadd", "sub": "bvsub", "cmp": "bvsub", "xor": "bvxor", "test": "bvand"}[base_kind]
            val = terms.term(op(opname, a, b), f"(_ BitVec {width})")
            f = alu_flags(base_kind, a, b, val, width)
            if base_kind not in ("cmp", "test"):
                write(r, dst, val, width)
        elif kind == "imul":
            _, _, dst, src = ins
            a, b = r[dst], r[src]
            prod = op("bvmul", f"((_ sign_extend 64) {a})", f"((_ sign_extend 64) {b})")
            val = op("bvmul", a, b)
            overflow = terms.bool(neg(eq(prod, f"((_ sign_extend 64) {val})")))
            write(r, dst, val, 64)
            f = {"zf": None, "sf": None, "cf": overflow, "of": overflow}
        elif kind == "shr":
            _, _, dst, count = ins
            if count:
                a = r[dst]; val = op("bvlshr", a, bv(count))
                write(r, dst, val, 64)
                f = {"zf": terms.bool(eq(val, bv(0))), "sf": terms.bool(sign(val, 64)),
                     "cf": terms.bool(eq(f"((_ extract {count - 1} {count - 1}) {a})", bv(1, 1))),
                     "of": terms.bool(sign(a, 64)) if count == 1 else None}
        elif kind == "cqo":
            write(r, "rdx", ite(sign(r["rax"], 64), bv(-1), bv(0)), 64)
        elif kind == "idiv":
            divisor, dividend = r[ins[1]], r["rax"]
            # Exact CQO/IDIV signed-64 identity. First prove that high half has
            # the required sign extension and that architectural #DE is absent.
            signext = ite(sign(dividend, 64), bv(-1), bv(0))
            traps.append(both(path, neg(eq(r["rdx"], signext))))
            traps.append(both(path, either(eq(divisor, bv(0)), both(eq(dividend, bv(1 << 63)), eq(divisor, bv(-1))))))
            write(r, "rax", op("bvsdiv", dividend, divisor), 64)
            write(r, "rdx", op("bvsrem", dividend, divisor), 64)
            f = {"zf": None, "sf": None, "cf": None, "of": None}
        elif kind == "jmp":
            return run(ins[1], r, f, path, visited)
        elif kind == "jcc":
            pred = terms.bool(condition(ins[1], f))
            t = run(ins[2], r, f, both(path, pred), visited)
            e = run(nxt, r, f, both(path, neg(pred)), visited)
            return terms.term(ite(pred, t, e))
        else:
            raise ValueError(f"unsupported semantic operation {kind}")
        if nxt not in decoded:
            raise ValueError("fallthrough outside scalar leaf")
        return run(nxt, r, f, path, visited)

    return run(0, regs, flags, "true", frozenset()), traps, len(decoded)


def specification(name: str) -> str:
    valid_nonnegative = lambda *xs: both(*(op("bvsge", x, bv(0)) for x in xs))
    if name == "rattle_launch_elements":
        product = op("bvmul", "rows", "cols")
        domain = both(op("bvule", "rows", bv((1 << 31) - 1)),
                      op("bvuge", "cols", bv(1)), op("bvule", "cols", bv(4096)),
                      op("bvule", product, bv((1 << 32) - 1)))
        return ite(domain, product, bv(-1))
    if name == "rattle_launch_grid":
        domain = both(op("bvule", "rows", bv((1 << 31) - 1)), either(eq("rpc", bv(1)), eq("rpc", bv(8))))
        value = op("bvudiv", op("bvsub", op("bvadd", "rows", "rpc"), bv(1)), "rpc")
        return ite(domain, value, bv(-1))
    if name == "rattle_launch_span_end":
        aligned = either(both(eq("alignment", bv(4)), eq(op("bvand", "base", bv(3)), bv(0))),
                         both(eq("alignment", bv(16)), eq(op("bvand", "base", bv(15)), bv(0))))
        domain = both(valid_nonnegative("base", "capacity", "required"),
                      op("bvule", "required", "capacity"),
                      op("bvule", "capacity", op("bvsub", bv(MAX_I64), "base")), aligned)
        return ite(domain, op("bvadd", "base", "required"), bv(-1))
    if name == "rattle_launch_disjoint":
        domain = both(valid_nonnegative("a", "a_bytes", "b", "b_bytes"),
                      op("bvule", "a_bytes", op("bvsub", bv(MAX_I64), "a")),
                      op("bvule", "b_bytes", op("bvsub", bv(MAX_I64), "b")))
        no_overlap = either(eq("a_bytes", bv(0)), eq("b_bytes", bv(0)),
                            op("bvule", op("bvadd", "a", "a_bytes"), "b"),
                            op("bvule", op("bvadd", "b", "b_bytes"), "a"))
        return ite(domain, ite(no_overlap, bv(1), bv(0)), bv(-1))
    if name == "rattle_launch_vector4":
        domain = both(op("bvuge", "cols", bv(1)), op("bvule", "cols", bv(4096)), valid_nonnegative("base"))
        eligible = both(eq(op("bvand", "cols", bv(3)), bv(0)), eq(op("bvand", "base", bv(15)), bv(0)))
        return ite(domain, ite(eligible, bv(1), bv(0)), bv(-1))
    if name == "rattle_launch_small_row":
        row = op("bvadd", op("bvmul", "block", bv(8)), "warp")
        domain = both(op("bvule", "block", bv(268435455)), op("bvule", "warp", bv(7)),
                      op("bvule", "rows", bv((1 << 31) - 1)), op("bvult", row, "rows"))
        return ite(domain, row, bv(-1))
    raise ValueError("unknown scalar specification")


def disjoint_cases() -> list[tuple[str, str]]:
    """Exhaustive interval partition; each goal still compares actual leaf RAX."""
    domain = both(*(op("bvsge", x, bv(0)) for x in ("a", "a_bytes", "b", "b_bytes")),
                  op("bvule", "a_bytes", op("bvsub", bv(MAX_I64), "a")),
                  op("bvule", "b_bytes", op("bvsub", bv(MAX_I64), "b")))
    empty = either(eq("a_bytes", bv(0)), eq("b_bytes", bv(0)))
    left = op("bvule", op("bvadd", "a", "a_bytes"), "b")
    right = op("bvule", op("bvadd", "b", "b_bytes"), "a")
    return [
        ("invalid_descriptor", neg(domain)),
        ("empty_span", both(domain, empty)),
        ("a_before_b", both(domain, neg(empty), left)),
        ("b_before_a", both(domain, neg(empty), neg(left), right)),
        ("nonempty_intersection", both(domain, neg(empty), neg(left), neg(right))),
    ]


def parse_loads(data: bytes) -> list[tuple[int, int, int]]:
    if data[:7] != b"\x7fELF\x02\x01\x01" or struct.unpack_from("<H", data, 18)[0] != 62:
        raise ValueError("expected x86-64 ELF64 little-endian image")
    off = struct.unpack_from("<Q", data, 32)[0]
    entsize, count = struct.unpack_from("<HH", data, 54)
    if entsize != 56 or off + count * entsize > len(data):
        raise ValueError("invalid program header table")
    out = []
    for n in range(count):
        kind, flags, foff, va, _, fsize, msize, _ = struct.unpack_from("<IIQQQQQQ", data, off + n * entsize)
        if kind == 1:
            if foff + fsize > len(data) or fsize > msize:
                raise ValueError("invalid PT_LOAD range")
            out.append((va, foff, fsize))
    return out


def vread(data: bytes, loads: list, va: int, size: int) -> bytes:
    found = [data[off + va - addr:off + va - addr + size]
             for addr, off, span in loads if addr <= va and va + size <= addr + span]
    if len(found) != 1:
        raise ValueError("leaf virtual range is unmapped or ambiguous")
    return found[0]


def disassemble(path: Path, va: int, size: int) -> str:
    return subprocess.check_output(["objdump", "-d", "-w", "-M", "intel",
                                    f"--start-address={va}", f"--stop-address={va + size}", str(path)], text=True)


def audit_objdump(raw: bytes, va: int, listing: str) -> None:
    decoded = decode_all(raw)
    seen = {}
    for line in listing.splitlines():
        match = re.match(r"\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}\s+)+)\s*(\S+)", line)
        if match:
            addr = int(match.group(1), 16)
            machine = bytes.fromhex(match.group(2))
            seen[addr - va] = (machine, match.group(3))
    if set(seen) != set(decoded):
        raise ValueError("independent objdump instruction boundaries disagree")
    for off, (nxt, ins) in decoded.items():
        machine, mnemonic = seen[off]
        if machine != raw[off:nxt]:
            raise ValueError("objdump bytes differ from ELF bytes")
        kind = ins[0]
        expected = ("j" + ins[1],) if kind == "jcc" else {
            "mov_imm": ("mov", "movabs"), "mov_rr": ("mov",),
            "cmp_imm": ("cmp",), "add_imm": ("add",), "sub_imm": ("sub",),
            "test_imm": ("test",),
        }.get(kind, (kind,))
        if mnemonic not in expected:
            raise ValueError(f"independent disassembler mnemonic differs at {off:#x}: {mnemonic} vs {expected}")


def extract_library(path: Path) -> dict:
    data = path.read_bytes(); loads = parse_loads(data)
    symbols = subprocess.check_output(["nm", "-S", "--defined-only", str(path)], text=True)
    static = {}
    for line in symbols.splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[3].startswith("rattle_softmax_launch::rattle_launch_"):
            static[fields[3]] = (int(fields[0], 16), int(fields[1], 16))
    dyn = subprocess.check_output(["nm", "-D", "--defined-only", str(path)], text=True)
    dynamic = {p[2]: int(p[0], 16) for line in dyn.splitlines() if len(p := line.split()) == 3 and p[2] in ARGS}
    leaves = []
    for name in ARGS:
        full = "rattle_softmax_launch::" + name
        va, size = static[full]
        adapter_va, adapter_size = static[full + "::adapter"]
        raw = vread(data, loads, va, size)
        listing = disassemble(path, va, size); audit_objdump(raw, va, listing)
        stub = vread(data, loads, dynamic[name], 20)
        if stub[:12] != bytes.fromhex("488d0505000000480300ffe0"):
            raise ValueError("unknown export PIC stub")
        tramp_va = dynamic[name] + 12 + struct.unpack_from("<q", stub, 12)[0]
        tramp = vread(data, loads, tramp_va, 5)
        if tramp[0] != 0xE9 or tramp_va + 5 + struct.unpack_from("<i", tramp, 1)[0] != adapter_va:
            raise ValueError("export trampoline does not resolve to expected adapter")
        adapter_raw = vread(data, loads, adapter_va, adapter_size)
        adapter_listing = disassemble(path, adapter_va, adapter_size)
        calls = [int(x, 16) for x in re.findall(r"\bcall\s+([0-9a-f]+)\b", adapter_listing)]
        if calls != [va]:
            raise ValueError("adapter calls unexpected or multiple scalar bodies")
        for reg in ABI_REGS[:len(ARGS[name])]:
            if not re.search(rf"mov\s+QWORD PTR \[r10-0x[0-9a-f]+\],{reg}\b", adapter_listing):
                raise ValueError("adapter save audit failed")
            if not re.search(rf"mov\s+{reg},QWORD PTR \[r10-0x[0-9a-f]+\]", adapter_listing):
                raise ValueError("adapter reload audit failed")
        leaves.append({"name": name, "va": hex(va), "size": size, "hex": raw.hex(),
                       "disassembly": listing, "adapter_disassembly": adapter_listing,
                       "binding_audit": {"export_va": hex(dynamic[name]), "trampoline_va": hex(tramp_va),
                                         "adapter_va": hex(adapter_va), "adapter_bytes": adapter_size,
                                         "adapter_sha256": hashlib.sha256(adapter_raw).hexdigest(),
                                         "scope": "Exact stub/trampoline and scalar-call binding; adapter/runtime behavior not symbolically verified."}})
    return {"sha256": hashlib.sha256(data).hexdigest(), "leaves": leaves}


def replay_native(raw: bytes, args: list[int]) -> int:
    # Execute a validated self-contained leaf in a private copy. RW -> RX avoids
    # a persistent writable+executable mapping; no file or source is modified.
    size = ((len(raw) + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE
    mem = mmap.mmap(-1, size, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    mem.write(raw)
    addr = C.addressof(C.c_char.from_buffer(mem))
    libc = C.CDLL(None, use_errno=True)
    libc.mprotect.argtypes = [C.c_void_p, C.c_size_t, C.c_int]
    libc.mprotect.restype = C.c_int
    if libc.mprotect(addr, size, mmap.PROT_READ | mmap.PROT_EXEC) != 0:
        mem.close()
        raise OSError(C.get_errno(), "mprotect RW -> RX failed")
    fn = C.CFUNCTYPE(C.c_int64, *([C.c_int64] * len(args)))(addr)
    try:
        return int(fn(*args))
    finally:
        del fn
        mem.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--library", type=Path)
    src.add_argument("--snapshot", type=Path, help="Development-only captured leaf snapshot; no current ELF/adapter audit")
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--solver-timeout-ms", type=int, default=20000)
    args = ap.parse_args()
    if args.receipt.exists() or args.artifacts.exists():
        ap.error("receipt and artifacts must be fresh")
    args.artifacts.mkdir(parents=True)
    snapshot = extract_library(args.library) if args.library else json.loads(args.snapshot.read_text())
    z3 = NativeZ3(args.solver_timeout_ms)
    receipt = {"schema": "rattle.softmax.launch.x86-leaf-tv.v1", "status": "running",
               "library_sha256": snapshot["sha256"], "input_mode": "actual_elf" if args.library else "development_snapshot",
               "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "z3_version": z3.version, "solver_timeout_ms": args.solver_timeout_ms, "leaves": [],
               "scope": "Return-value equivalence for all 64-bit input words at scalar body entry; no data-memory instructions; exact x86 flags, register widths and branch semantics for the supported instruction subset.",
               "assumptions": ["The handwritten x86 decoder/lifter, ELF extraction, objdump and Z3 are trusted checking software.",
                               "The mathematical CQO/IDIV signed-64 reduction is used only after sign-extension and no-trap obligations prove UNSAT.",
                               "Export adapters/runtime stack setup and return stack validity remain outside symbolic proof.",
                               "No whole compiler, host kernel, CUDA driver, cubin or GPU hardware proof is claimed."]}
    listing = []

    def save() -> None:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")

    save()
    for leaf in snapshot["leaves"]:
        name = leaf["name"]; raw = bytes.fromhex(leaf["hex"]); watched = ARGS[name]
        terms = Terms()
        actual, traps, instruction_count = symbolic(raw, watched, terms)
        expected = specification(name)
        formula = neg(eq(actual, expected))
        script = terms.script(formula)
        (args.artifacts / (name + ".smt2")).write_text(script + "\n(check-sat)\n")
        if name == "rattle_launch_disjoint":
            cases = disjoint_cases()
            coverage_script = terms.script(neg(either(*(pred for _, pred in cases))))
            coverage = z3.check(coverage_script, watched)
            (args.artifacts / (name + ".coverage.smt2")).write_text(coverage_script + "\n(check-sat)\n")
            checked_cases = []
            for case_name, pred in cases:
                case_script = terms.script(both(pred, formula))
                case_result = z3.check(case_script, watched)
                checked_cases.append({"case": case_name, **case_result})
                (args.artifacts / (name + "." + case_name + ".smt2")).write_text(case_script + "\n(check-sat)\n")
            result = {"status": "UNSAT" if coverage["status"] == "UNSAT" and all(c["status"] == "UNSAT" for c in checked_cases) else "UNKNOWN_OR_SAT",
                      "method": "exhaustive_case_partition", "coverage": coverage, "cases": checked_cases,
                      "elapsed_ms": round(coverage["elapsed_ms"] + sum(c["elapsed_ms"] for c in checked_cases), 3)}
        else:
            result = z3.check(script, watched)
        trap_result = z3.check(terms.script(either(*traps)), watched)
        desc, old_hex, new_hex = MUTATIONS[name]
        old, new = bytes.fromhex(old_hex), bytes.fromhex(new_hex)
        if raw.count(old) != 1 or len(old) != len(new) or sum(a != b for a, b in zip(old, new)) != 1:
            raise ValueError("mutation is not an exact unique one-byte instruction change")
        mutant = raw.replace(old, new, 1)
        mt = Terms(); mout, mtraps, _ = symbolic(mutant, watched, mt)
        mscript = mt.script(neg(eq(mout, specification(name))))
        mresult = z3.check(mscript, watched)
        (args.artifacts / (name + ".mutant.smt2")).write_text(mscript + "\n(check-sat)\n")
        mutant_safety = z3.check(mt.script(either(*mtraps)), watched)
        rec = {"name": name, "body_va": leaf["va"], "bytes": len(raw), "instructions": instruction_count,
               "body_sha256": hashlib.sha256(raw).hexdigest(), "body_hex": raw.hex(),
               "binding_audit": leaf.get("binding_audit"), "equivalence": result, "division_safety": trap_result,
               "mutation": {"description": desc, "offset": raw.index(old) + next(i for i, (a, b) in enumerate(zip(old, new)) if a != b),
                            "old_pattern": old_hex, "new_pattern": new_hex, "body_sha256": hashlib.sha256(mutant).hexdigest(),
                            "result": mresult, "division_safety": mutant_safety}}
        if mresult["status"] == "SAT" and mutant_safety["status"] == "UNSAT":
            inputs = [mresult["counterexample"][n] for n in watched]
            original_value = replay_native(raw, inputs)
            mutated_value = replay_native(mutant, inputs)
            rec["mutation"]["native_counterexample_replay"] = {
                "inputs": inputs, "original_return": original_value, "mutated_return": mutated_value,
                "difference_observed": original_value != mutated_value}
        receipt["leaves"].append(rec)
        listing += [f"=== {name} @ {leaf['va']}, {len(raw)} bytes ===", leaf.get("disassembly", raw.hex()),
                    leaf.get("adapter_disassembly", "adapter not audited in snapshot mode"), ""]
        save()
        print(json.dumps({"leaf": name, "equivalence": result["status"], "division_safety": trap_result["status"],
                          "mutation": mresult["status"], "equivalence_ms": result["elapsed_ms"]}), flush=True)
    passed = len(receipt["leaves"]) == len(ARGS) and all(
        r["equivalence"]["status"] == "UNSAT"
        and r["division_safety"]["status"] == "UNSAT"
        and r["mutation"]["result"]["status"] == "SAT"
        and r["mutation"]["division_safety"]["status"] == "UNSAT"
        and r["mutation"].get("native_counterexample_replay", {}).get("difference_observed")
        for r in receipt["leaves"])
    receipt["status"] = "passed" if passed else "incomplete_or_failed"
    (args.artifacts / "leaf_disassembly.txt").write_text("\n".join(listing))
    save()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
