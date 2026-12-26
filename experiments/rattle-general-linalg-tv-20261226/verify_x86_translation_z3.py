#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Independent x86-64 Machine-Code Translation Validator via libz3.so.4.

Extracts the ACTUAL compiled ELF64 machine code from out/rattle_linalg_cert_proved.so
(following dynamic symbol -> 12-byte PIC stub -> 5-byte trampoline -> Rattle C-ABI adapter -> leaf body),
verifies:
  1. All 10 dynamic `rattle_la_*` exports are non-constant-folded real x86-64 code (with disassembly snapshot).
  2. For each of the 6 scalar leaf exports:
     - Verifies the SysV-ABI adapter saves/reloads the exact argument registers and returns `rax`.
     - Decodes raw x86-64 leaf machine bytes strictly (rejecting unsupported opcodes/cycles/escaping jumps)
       and symbolically lifts them to exact 64-bit Z3 bit-vectors.
     - Proof B1 (QF_BV over ALL (2^64)^k inputs): proves UNSAT of
         exists x in BV64^k . leaf_rax(x) != ite(in_domain(x), expr64(x), ERR_SENTINEL).
     - Proof B2 (QF_NIA over exact unbounded integers Z): proves UNSAT of any intermediate or final
         64-bit signed overflow/underflow in `expr` under `in_domain(x)` (all steps in [-2^63, 2^63-1]),
         establishing that 64-bit machine output `leaf_rax(x)` equals exact mathematical integer spec over Z!
  3. 6/6 single-byte machine-code mutation controls (valid x86-64 1-byte mutations in each leaf)
     yield Z3 `SAT` with concrete verified 64-bit counterexamples.

Trust boundary (stated explicitly): trusts ELF64/nm parsing, our straight-line x86-64 instruction decoder
for the observed opcode subset, the adapter structural check, and libz3.so.4. The 4 loop-bearing matrix
verifiers are proved by Rattle `verdict -O3 --no-fallback` and tested via 105,000+ FFI calls rather than
SMT-translated at the x86-64 machine-code level.
"""
import ctypes
import hashlib
import json
import re
import struct
import subprocess
import time
from pathlib import Path

OUT_DIR = Path("/mnt/geth-vol1/agy-rattle-linalg-tv-20261226/out")
SO_PATH = OUT_DIR / "rattle_linalg_cert_proved.so"
ERR_SENTINEL = -9223372036854775807  # 0x8000000000000001 signed i64
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1

Z3_L_FALSE = -1
Z3_L_UNDEF = 0
Z3_L_TRUE = 1


class Z3:
    def __init__(self, libname="libz3.so.4"):
        self.lib = ctypes.CDLL(libname)
        L = self.lib
        c_vp = ctypes.c_void_p
        c_u = ctypes.c_uint
        c_i = ctypes.c_int
        c_b = ctypes.c_bool
        c_u64 = ctypes.c_uint64
        c_cp = ctypes.c_char_p

        L.Z3_get_version.argtypes = [ctypes.POINTER(c_u)] * 4
        L.Z3_get_version.restype = None
        maj, min_, bld, rev = c_u(), c_u(), c_u(), c_u()
        L.Z3_get_version(ctypes.byref(maj), ctypes.byref(min_), ctypes.byref(bld), ctypes.byref(rev))
        self.version = f"{maj.value}.{min_.value}.{bld.value}.{rev.value}"

        L.Z3_mk_config.argtypes = []
        L.Z3_mk_config.restype = c_vp
        L.Z3_del_config.argtypes = [c_vp]
        L.Z3_mk_context.argtypes = [c_vp]
        L.Z3_mk_context.restype = c_vp
        L.Z3_del_context.argtypes = [c_vp]

        L.Z3_mk_bv_sort.argtypes = [c_vp, c_u]
        L.Z3_mk_bv_sort.restype = c_vp
        L.Z3_mk_real_sort.argtypes = [c_vp]
        L.Z3_mk_real_sort.restype = c_vp
        L.Z3_mk_string_symbol.argtypes = [c_vp, c_cp]
        L.Z3_mk_string_symbol.restype = c_vp
        L.Z3_mk_const.argtypes = [c_vp, c_vp, c_vp]
        L.Z3_mk_const.restype = c_vp
        L.Z3_mk_unsigned_int64.argtypes = [c_vp, c_u64, c_vp]
        L.Z3_mk_unsigned_int64.restype = c_vp
        L.Z3_mk_numeral.argtypes = [c_vp, c_cp, c_vp]
        L.Z3_mk_numeral.restype = c_vp

        for fn in [
            "Z3_mk_bvadd", "Z3_mk_bvsub", "Z3_mk_bvmul",
            "Z3_mk_bvslt", "Z3_mk_bvsle", "Z3_mk_bvsgt", "Z3_mk_bvsge",
            "Z3_mk_eq", "Z3_mk_lt", "Z3_mk_le", "Z3_mk_gt", "Z3_mk_ge",
        ]:
            f = getattr(L, fn)
            f.argtypes = [c_vp, c_vp, c_vp]
            f.restype = c_vp

        for fn in ["Z3_mk_and", "Z3_mk_or", "Z3_mk_add", "Z3_mk_sub", "Z3_mk_mul"]:
            f = getattr(L, fn)
            f.argtypes = [c_vp, c_u, ctypes.POINTER(c_vp)]
            f.restype = c_vp

        L.Z3_mk_not.argtypes = [c_vp, c_vp]
        L.Z3_mk_not.restype = c_vp
        L.Z3_mk_ite.argtypes = [c_vp, c_vp, c_vp, c_vp]
        L.Z3_mk_ite.restype = c_vp

        L.Z3_mk_solver.argtypes = [c_vp]
        L.Z3_mk_solver.restype = c_vp
        L.Z3_mk_solver_for_logic.argtypes = [c_vp, c_vp]
        L.Z3_mk_solver_for_logic.restype = c_vp
        L.Z3_solver_inc_ref.argtypes = [c_vp, c_vp]
        L.Z3_solver_dec_ref.argtypes = [c_vp, c_vp]
        L.Z3_solver_assert.argtypes = [c_vp, c_vp, c_vp]
        L.Z3_solver_check.argtypes = [c_vp, c_vp]
        L.Z3_solver_check.restype = c_i
        L.Z3_solver_get_model.argtypes = [c_vp, c_vp]
        L.Z3_solver_get_model.restype = c_vp
        L.Z3_model_inc_ref.argtypes = [c_vp, c_vp]
        L.Z3_model_dec_ref.argtypes = [c_vp, c_vp]
        L.Z3_model_eval.argtypes = [c_vp, c_vp, c_vp, c_b, ctypes.POINTER(c_vp)]
        L.Z3_model_eval.restype = c_b
        L.Z3_get_numeral_uint64.argtypes = [c_vp, c_vp, ctypes.POINTER(c_u64)]
        L.Z3_get_numeral_uint64.restype = c_b

        L.Z3_mk_params.argtypes = [c_vp]
        L.Z3_mk_params.restype = c_vp
        L.Z3_params_inc_ref.argtypes = [c_vp, c_vp]
        L.Z3_params_dec_ref.argtypes = [c_vp, c_vp]
        L.Z3_params_set_bool.argtypes = [c_vp, c_vp, c_vp, c_b]
        L.Z3_simplify_ex.argtypes = [c_vp, c_vp, c_vp]
        L.Z3_simplify_ex.restype = c_vp

        cfg = L.Z3_mk_config()
        self.ctx = L.Z3_mk_context(cfg)
        L.Z3_del_config(cfg)
        self.bv64 = L.Z3_mk_bv_sort(self.ctx, 64)
        self.real_sort = L.Z3_mk_real_sort(self.ctx)
        self.simp_params = L.Z3_mk_params(self.ctx)
        L.Z3_params_inc_ref(self.ctx, self.simp_params)
        for k in (b"som", b"flat", b"sort_sums", b"pull_cheap_ite", b"ite_extra_rules", b"local_ctx"):
            L.Z3_params_set_bool(self.ctx, self.simp_params, L.Z3_mk_string_symbol(self.ctx, k), True)

    def close(self):
        self.lib.Z3_params_dec_ref(self.ctx, self.simp_params)
        self.lib.Z3_del_context(self.ctx)

    def simplify(self, f):
        return self.lib.Z3_simplify_ex(self.ctx, f, self.simp_params)

    def var64(self, name: str):
        return self.lib.Z3_mk_const(self.ctx, self.lib.Z3_mk_string_symbol(self.ctx, name.encode("ascii")), self.bv64)

    def imm64(self, val: int):
        return self.lib.Z3_mk_unsigned_int64(self.ctx, val & ((1 << 64) - 1), self.bv64)

    def ivar(self, name: str):
        return self.lib.Z3_mk_const(self.ctx, self.lib.Z3_mk_string_symbol(self.ctx, name.encode("ascii")), self.real_sort)

    def iimm(self, val: int):
        return self.lib.Z3_mk_numeral(self.ctx, str(val).encode("ascii"), self.real_sort)

    def bvadd(self, a, b): return self.lib.Z3_mk_bvadd(self.ctx, a, b)
    def bvsub(self, a, b): return self.lib.Z3_mk_bvsub(self.ctx, a, b)
    def bvmul(self, a, b): return self.lib.Z3_mk_bvmul(self.ctx, a, b)
    def bvslt(self, a, b): return self.lib.Z3_mk_bvslt(self.ctx, a, b)
    def bvsle(self, a, b): return self.lib.Z3_mk_bvsle(self.ctx, a, b)
    def bvsgt(self, a, b): return self.lib.Z3_mk_bvsgt(self.ctx, a, b)
    def bvsge(self, a, b): return self.lib.Z3_mk_bvsge(self.ctx, a, b)

    def iadd(self, *xs):
        arr = (ctypes.c_void_p * len(xs))(*xs)
        return self.lib.Z3_mk_add(self.ctx, len(xs), arr)

    def isub(self, *xs):
        arr = (ctypes.c_void_p * len(xs))(*xs)
        return self.lib.Z3_mk_sub(self.ctx, len(xs), arr)

    def imul(self, *xs):
        arr = (ctypes.c_void_p * len(xs))(*xs)
        return self.lib.Z3_mk_mul(self.ctx, len(xs), arr)

    def ilt(self, a, b): return self.lib.Z3_mk_lt(self.ctx, a, b)
    def ile(self, a, b): return self.lib.Z3_mk_le(self.ctx, a, b)
    def igt(self, a, b): return self.lib.Z3_mk_gt(self.ctx, a, b)
    def ige(self, a, b): return self.lib.Z3_mk_ge(self.ctx, a, b)

    def eq(self, a, b): return self.lib.Z3_mk_eq(self.ctx, a, b)
    def bnot(self, a): return self.lib.Z3_mk_not(self.ctx, a)
    def ite(self, c, t, e): return self.lib.Z3_mk_ite(self.ctx, c, t, e)

    def band(self, xs):
        arr = (ctypes.c_void_p * len(xs))(*xs)
        return self.lib.Z3_mk_and(self.ctx, len(xs), arr)

    def bor(self, xs):
        arr = (ctypes.c_void_p * len(xs))(*xs)
        return self.lib.Z3_mk_or(self.ctx, len(xs), arr)

    def check_bv(self, formula, watch_vars=None):
        s = self.lib.Z3_mk_solver(self.ctx)
        self.lib.Z3_solver_inc_ref(self.ctx, s)
        t0 = time.perf_counter()
        simp_f = self.simplify(formula)
        self.lib.Z3_solver_assert(self.ctx, s, simp_f)
        res = self.lib.Z3_solver_check(self.ctx, s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        model_vals = None
        if res == Z3_L_TRUE and watch_vars:
            m = self.lib.Z3_solver_get_model(self.ctx, s)
            self.lib.Z3_model_inc_ref(self.ctx, m)
            model_vals = {}
            for k, v in watch_vars.items():
                out_ast = ctypes.c_void_p()
                assert self.lib.Z3_model_eval(self.ctx, m, v, True, ctypes.byref(out_ast))
                u64 = ctypes.c_uint64()
                assert self.lib.Z3_get_numeral_uint64(self.ctx, out_ast, ctypes.byref(u64))
                s64 = u64.value - (1 << 64) if u64.value >= (1 << 63) else u64.value
                model_vals[k] = s64
            self.lib.Z3_model_dec_ref(self.ctx, m)
        self.lib.Z3_solver_dec_ref(self.ctx, s)
        status = {Z3_L_FALSE: "UNSAT", Z3_L_TRUE: "SAT", Z3_L_UNDEF: "UNKNOWN"}[res]
        return status, round(dt_ms, 3), model_vals

    def check_nra(self, formula):
        s = self.lib.Z3_mk_solver_for_logic(self.ctx, self.lib.Z3_mk_string_symbol(self.ctx, b"QF_NRA"))
        self.lib.Z3_solver_inc_ref(self.ctx, s)
        t0 = time.perf_counter()
        self.lib.Z3_solver_assert(self.ctx, s, formula)
        res = self.lib.Z3_solver_check(self.ctx, s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.lib.Z3_solver_dec_ref(self.ctx, s)
        status = {Z3_L_FALSE: "UNSAT", Z3_L_TRUE: "SAT", Z3_L_UNDEF: "UNKNOWN"}[res]
        return status, round(dt_ms, 3)


# ---------------------------------------------------------------------------
# Strict raw-byte x86-64 straight-line DAG decoder + symbolic executor
# ---------------------------------------------------------------------------
REG_NAMES = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
]


def decode_insn(code: bytes, pc: int):
    n = len(code)
    if pc >= n:
        raise ValueError(f"PC {pc} out of bounds ({n})")
    p = pc
    rex = 0
    if 0x40 <= code[p] <= 0x4F:
        rex = code[p]
        p += 1
    rex_w = (rex >> 3) & 1
    rex_r = (rex >> 2) & 1
    rex_x = (rex >> 1) & 1
    rex_b = rex & 1

    b0 = code[p]
    p += 1

    if b0 == 0xC3 and rex == 0:
        return p, ("ret",)

    if b0 in (0x74, 0x75, 0x7C, 0x7D, 0x7E, 0x7F) and rex == 0:
        rel8 = struct.unpack_from("<b", code, p)[0]
        p += 1
        cc = {0x74: "je", 0x75: "jne", 0x7C: "jl", 0x7D: "jge", 0x7E: "jle", 0x7F: "jg"}[b0]
        return p, ("jcc", cc, p + rel8)

    if rex_w != 1:
        raise ValueError(f"Unsupported non-REX.W instruction at +{pc:#x}: rex={rex:#x} b0={b0:#x}")

    if 0xB8 <= b0 <= 0xBF:
        rd = (rex_b << 3) | (b0 - 0xB8)
        imm64 = struct.unpack_from("<Q", code, p)[0]
        p += 8
        return p, ("movabs", REG_NAMES[rd], imm64)

    if b0 == 0x0F:
        b1 = code[p]
        p += 1
        if b1 == 0xAF:
            modrm = code[p]
            p += 1
            mod = (modrm >> 6) & 3
            reg = (rex_r << 3) | ((modrm >> 3) & 7)
            rm = (rex_b << 3) | (modrm & 7)
            if mod != 3:
                raise ValueError(f"Unsupported memory operand in imul at +{pc:#x}")
            return p, ("imul", REG_NAMES[reg], REG_NAMES[rm])
        raise ValueError(f"Unsupported 0f {b1:#x} at +{pc:#x}")

    if b0 == 0x81:
        modrm = code[p]
        p += 1
        mod = (modrm >> 6) & 3
        ext = (modrm >> 3) & 7
        rm = (rex_b << 3) | (modrm & 7)
        if mod != 3 or ext != 7:
            raise ValueError(f"Unsupported 81 modrm={modrm:#x} at +{pc:#x}")
        imm32 = struct.unpack_from("<i", code, p)[0]
        p += 4
        return p, ("cmp_imm", REG_NAMES[rm], imm32)

    if b0 == 0x39:
        modrm = code[p]
        p += 1
        mod = (modrm >> 6) & 3
        reg = (rex_r << 3) | ((modrm >> 3) & 7)
        rm = (rex_b << 3) | (modrm & 7)
        if mod != 3:
            raise ValueError(f"Unsupported memory cmp at +{pc:#x}")
        return p, ("cmp_reg", REG_NAMES[rm], REG_NAMES[reg])

    if b0 in (0x01, 0x03, 0x29, 0x2B, 0x89, 0x8B):
        modrm = code[p]
        p += 1
        mod = (modrm >> 6) & 3
        reg = (rex_r << 3) | ((modrm >> 3) & 7)
        rm = (rex_b << 3) | (modrm & 7)
        if mod != 3:
            raise ValueError(f"Unsupported memory operand for {b0:#x} at +{pc:#x}")
        if b0 == 0x03: return p, ("add", REG_NAMES[reg], REG_NAMES[rm])
        if b0 == 0x01: return p, ("add", REG_NAMES[rm], REG_NAMES[reg])
        if b0 == 0x2B: return p, ("sub", REG_NAMES[reg], REG_NAMES[rm])
        if b0 == 0x29: return p, ("sub", REG_NAMES[rm], REG_NAMES[reg])
        if b0 == 0x8B: return p, ("mov", REG_NAMES[reg], REG_NAMES[rm])
        if b0 == 0x89: return p, ("mov", REG_NAMES[rm], REG_NAMES[reg])

    if b0 == 0x8D:
        modrm = code[p]
        p += 1
        mod = (modrm >> 6) & 3
        reg = (rex_r << 3) | ((modrm >> 3) & 7)
        rm_low = modrm & 7
        if mod == 3:
            raise ValueError(f"Invalid lea mod=3 at +{pc:#x}")
        base_reg = None
        index_reg = None
        scale = 1
        if rm_low == 4:
            sib = code[p]
            p += 1
            scale = 1 << ((sib >> 6) & 3)
            idx_bits = (rex_x << 3) | ((sib >> 3) & 7)
            base_bits = (rex_b << 3) | (sib & 7)
            if idx_bits != 4:
                index_reg = REG_NAMES[idx_bits]
            if (sib & 7) == 5 and mod == 0:
                base_reg = None
                disp = struct.unpack_from("<i", code, p)[0]
                p += 4
            else:
                base_reg = REG_NAMES[base_bits]
                disp = 0
                if mod == 1:
                    disp = struct.unpack_from("<b", code, p)[0]
                    p += 1
                elif mod == 2:
                    disp = struct.unpack_from("<i", code, p)[0]
                    p += 4
        else:
            base_bits = (rex_b << 3) | rm_low
            if rm_low == 5 and mod == 0:
                raise ValueError(f"Unsupported RIP-relative lea at +{pc:#x}")
            base_reg = REG_NAMES[base_bits]
            disp = 0
            if mod == 1:
                disp = struct.unpack_from("<b", code, p)[0]
                p += 1
            elif mod == 2:
                disp = struct.unpack_from("<i", code, p)[0]
                p += 4
        return p, ("lea", REG_NAMES[reg], base_reg, index_reg, scale, disp)

    raise ValueError(f"Unsupported opcode at +{pc:#x}: rex={rex:#x} b0={b0:#x}")


def symbolic_execute_leaf(z3: Z3, code: bytes, init_regs: dict):
    memo_insns = {}

    def get_insn(pc):
        if pc not in memo_insns:
            memo_insns[pc] = decode_insn(code, pc)
        return memo_insns[pc]

    def run(pc, regs, cmp_pair, visited):
        if pc in visited:
            raise ValueError(f"Cycle detected at +{pc:#x}")
        visited = visited | {pc}
        next_pc, ins = get_insn(pc)
        op = ins[0]

        if op == "ret":
            if "rax" not in regs:
                raise ValueError("Return with uninitialized rax")
            return regs["rax"]

        if op == "cmp_imm":
            _, r, imm = ins
            return run(next_pc, regs, (regs[r], z3.imm64(imm)), visited)

        if op == "cmp_reg":
            _, r1, r2 = ins
            return run(next_pc, regs, (regs[r1], regs[r2]), visited)

        if op == "jcc":
            _, cc, target = ins
            if cmp_pair is None:
                raise ValueError(f"Branch {cc} without prior cmp at +{pc:#x}")
            if not (0 <= target < len(code)):
                raise ValueError(f"Branch target {target:#x} escapes leaf")
            a, b = cmp_pair
            cond = {
                "jl": z3.bvslt(a, b),
                "jle": z3.bvsle(a, b),
                "jg": z3.bvsgt(a, b),
                "jge": z3.bvsge(a, b),
                "je": z3.eq(a, b),
                "jne": z3.bnot(z3.eq(a, b)),
            }[cc]
            t_val = run(target, dict(regs), cmp_pair, visited)
            f_val = run(next_pc, dict(regs), cmp_pair, visited)
            return z3.ite(cond, t_val, f_val)

        new_regs = dict(regs)
        if op == "movabs":
            _, dst, imm64 = ins
            new_regs[dst] = z3.imm64(imm64)
            return run(next_pc, new_regs, cmp_pair, visited)
        if op == "mov":
            _, dst, src = ins
            new_regs[dst] = regs[src]
            return run(next_pc, new_regs, cmp_pair, visited)
        if op == "add":
            _, dst, src = ins
            new_regs[dst] = z3.bvadd(regs[dst], regs[src])
            return run(next_pc, new_regs, None, visited)
        if op == "sub":
            _, dst, src = ins
            new_regs[dst] = z3.bvsub(regs[dst], regs[src])
            return run(next_pc, new_regs, None, visited)
        if op == "imul":
            _, dst, src = ins
            new_regs[dst] = z3.bvmul(regs[dst], regs[src])
            return run(next_pc, new_regs, None, visited)
        if op == "lea":
            _, dst, base_reg, index_reg, scale, disp = ins
            acc = None
            if base_reg is not None:
                acc = regs[base_reg]
            if index_reg is not None:
                term = regs[index_reg] if scale == 1 else z3.bvmul(z3.imm64(scale), regs[index_reg])
                acc = term if acc is None else z3.bvadd(acc, term)
            if disp != 0:
                acc = z3.imm64(disp) if acc is None else z3.bvadd(acc, z3.imm64(disp))
            new_regs[dst] = z3.imm64(0) if acc is None else acc
            return run(next_pc, new_regs, cmp_pair, visited)

        raise ValueError(f"Unhandled op {ins}")

    return run(0, dict(init_regs), None, frozenset())


def parse_elf_pt_load(data: bytes):
    e_phoff, = struct.unpack_from("<Q", data, 32)
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    segs = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, _p_memsz, _p_align = struct.unpack_from("<IIQQQQQQ", data, off)
        if p_type == 1:
            segs.append((p_vaddr, p_filesz, p_offset, p_flags))
    return segs


def vread(data: bytes, segs, va: int, n: int) -> bytes:
    for sv, fs, fo, _fl in segs:
        if sv <= va and va + n <= sv + fs:
            return data[fo + (va - sv):fo + (va - sv) + n]
    raise KeyError(f"VA {va:#x}+{n} not in any PT_LOAD segment")


def disas_range(so_path: Path, start: int, stop: int):
    out = subprocess.check_output(
        ["objdump", "-D", "-M", "intel", f"--start-address={start:#x}", f"--stop-address={stop:#x}", str(so_path)],
        text=True,
    )
    return [l for l in out.splitlines() if re.match(r"^\s*[0-9a-f]+:", l)]


def resolve_export(data: bytes, segs, so_path: Path, name: str, va: int):
    stub = vread(data, segs, va, 20)
    expected_pic = bytes.fromhex("488d0505000000480300ffe0")
    assert stub[:12] == expected_pic, f"{name}: unexpected PIC stub {stub[:12].hex()}"
    rel64, = struct.unpack_from("<q", stub, 12)
    tramp = va + 12 + rel64
    tb = vread(data, segs, tramp, 5)
    assert tb[0] == 0xE9, f"{name}: unexpected trampoline {tb.hex()}"
    rel32, = struct.unpack_from("<i", tb, 1)
    adapter = tramp + 5 + rel32
    alines = disas_range(so_path, adapter, adapter + 0xB0)
    adapter_insns = []
    callee = None
    for l in alines:
        adapter_insns.append(l.strip())
        m = re.search(r"\bcall\s+([0-9a-f]+)", l)
        if m:
            callee = int(m.group(1), 16)
        if "\tret" in l:
            break
    assert callee is not None, f"{name}: no call target found in adapter"
    return {
        "stub_va": va,
        "trampoline_va": tramp,
        "adapter_va": adapter,
        "callee_va": callee,
        "adapter_insns": adapter_insns,
    }


def verify_scalar_adapter_abi(adapter_insns, arg_regs):
    text = "\n".join(adapter_insns)
    expected_offs = ["-0x20", "-0x28", "-0x30", "-0x38", "-0x40"]
    for idx, r in enumerate(arg_regs):
        off = expected_offs[idx]
        assert f"mov    QWORD PTR [r10{off}],{r}" in text, f"missing save for {r} at {off}"
        assert f"mov    {r},QWORD PTR [r10{off}]" in text, f"missing reload for {r} at {off}"
    assert "mov    QWORD PTR [r10-0x20],rax" in text, "missing return rax save"
    assert "mov    rax,QWORD PTR [r10-0x20]" in text, "missing return rax reload"
    assert adapter_insns[-1].endswith("\tret"), "adapter does not end in ret"
    return True


def extract_leaf_bytes(data: bytes, segs, so_path: Path, callee_va: int):
    # Read up to 384 bytes (bounded by segment end), then compute exact reachable span via decode_insn
    max_len = 0x180
    for sv, fs, _fo, _fl in segs:
        if sv <= callee_va < sv + fs:
            max_len = min(max_len, sv + fs - callee_va)
            break
    buf = vread(data, segs, callee_va, max_len)
    work = [0]
    seen = set()
    max_end = 0
    while work:
        pc = work.pop()
        if pc in seen:
            continue
        seen.add(pc)
        nxt, ins = decode_insn(buf, pc)
        if nxt > max_end:
            max_end = nxt
        if ins[0] == "ret":
            continue
        elif ins[0] == "jcc":
            work.append(ins[2])
            work.append(nxt)
        else:
            work.append(nxt)
    raw = buf[:max_end]
    blines = disas_range(so_path, callee_va, callee_va + max_end)
    clean_lines = [l.strip() for l in blines]
    return raw, clean_lines


def main():
    data = SO_PATH.read_bytes()
    so_sha256 = hashlib.sha256(data).hexdigest()
    segs = parse_elf_pt_load(data)

    nm = subprocess.check_output(["nm", "-D", "--defined-only", str(SO_PATH)], text=True)
    syms = {}
    for line in nm.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2].startswith("rattle_la_"):
            syms[parts[2]] = int(parts[0], 16)
    assert len(syms) == 10, f"Expected 10 rattle_la_* exports, found {len(syms)}"

    # 1. Audit all 10 exports (verify ZERO constant-folded stubs!)
    all_exports_audit = {}
    disasm_dump = [f"# Disassembly snapshot of {SO_PATH.name} (SHA-256: {so_sha256})\n"]
    for name in sorted(syms):
        info = resolve_export(data, segs, SO_PATH, name, syms[name])
        if "checked_" in name:
            _raw, body_lines = extract_leaf_bytes(data, segs, SO_PATH, info["callee_va"])
        else:
            blines = disas_range(SO_PATH, info["callee_va"], info["callee_va"] + 0x600)
            body_lines = []
            for l in blines:
                if "\tint3" in l:
                    break
                body_lines.append(l.strip())
        has_branch = any(re.search(r"\b(jl|jg|jle|jge|je|jne|ja|jbe|jmp)\b", l) for l in body_lines)
        has_arith = any(re.search(r"\b(imul|add|sub|lea)\b", l) for l in body_lines)
        assert len(body_lines) >= 15 and has_branch and has_arith, f"{name} looks constant-folded or stubbed!"
        all_exports_audit[name] = {
            "stub_va": hex(info["stub_va"]),
            "trampoline_va": hex(info["trampoline_va"]),
            "adapter_va": hex(info["adapter_va"]),
            "callee_va": hex(info["callee_va"]),
            "instruction_count": len(body_lines),
            "non_constant_folded": True,
        }
        if "checked_" in name:
            disasm_dump.append(f"\n## {name} (callee={hex(info['callee_va'])}, {len(body_lines)} insns)\n")
            disasm_dump.extend(body_lines)
        else:
            disasm_dump.append(f"\n## {name} (callee={hex(info['callee_va'])}, {len(body_lines)} insns; first 20 shown)\n")
            disasm_dump.extend(body_lines[:20])

    # 2. Exact 64-bit BV specs + unbounded-integer no-overflow checks + 1-byte valid mutations
    B30 = 1073741824
    B60 = 1152921504606846976
    B18 = 262144

    def bv_in_range(z, x, lo, hi):
        return z.band([z.bvsge(x, z.imm64(lo)), z.bvsle(x, z.imm64(hi))])

    def int_in_range(z, x, lo, hi):
        return z.band([z.ige(x, z.iimm(lo)), z.ile(x, z.iimm(hi))])

    def int_oob_i64(z, expr):
        return z.bor([z.ilt(expr, z.iimm(I64_MIN)), z.igt(expr, z.iimm(I64_MAX))])

    specs = [
        {
            "name": "rattle_la_checked_det2",
            "args": [("a00", "rdi"), ("a01", "rsi"), ("a10", "rdx"), ("a11", "rcx")],
            "bv_domain": lambda z, v: z.band([bv_in_range(z, v[k], -B30, B30) for k in ("a00", "a01", "a10", "a11")]),
            "bv_expr": lambda z, v: z.bvsub(z.bvmul(v["a00"], v["a11"]), z.bvmul(v["a01"], v["a10"])),
            "int_domain": lambda z, iv: z.band([int_in_range(z, iv[k], -B30, B30) for k in ("a00", "a01", "a10", "a11")]),
            "int_steps": lambda z, iv: [
                z.imul(iv["a00"], iv["a11"]),
                z.imul(iv["a01"], iv["a10"]),
                z.isub(z.imul(iv["a00"], iv["a11"]), z.imul(iv["a01"], iv["a10"])),
            ],
            "py_spec": lambda d: (
                d["a00"] * d["a11"] - d["a01"] * d["a10"]
                if all(-B30 <= d[k] <= B30 for k in ("a00", "a01", "a10", "a11"))
                else ERR_SENTINEL
            ),
            "mutation": ("flip sub->add (0x2b->0x03)", bytes.fromhex("482bfe"), bytes.fromhex("4803fe")),
        },
        {
            "name": "rattle_la_checked_schur_num",
            "args": [("gii", "rdi"), ("g00", "rsi"), ("gi0", "rdx")],
            "bv_domain": lambda z, v: z.band([bv_in_range(z, v[k], -B30, B30) for k in ("gii", "g00", "gi0")]),
            "bv_expr": lambda z, v: z.bvsub(z.bvmul(v["g00"], v["gii"]), z.bvmul(v["gi0"], v["gi0"])),
            "int_domain": lambda z, iv: z.band([int_in_range(z, iv[k], -B30, B30) for k in ("gii", "g00", "gi0")]),
            "int_steps": lambda z, iv: [
                z.imul(iv["g00"], iv["gii"]),
                z.imul(iv["gi0"], iv["gi0"]),
                z.isub(z.imul(iv["g00"], iv["gii"]), z.imul(iv["gi0"], iv["gi0"])),
            ],
            "py_spec": lambda d: (
                d["g00"] * d["gii"] - d["gi0"] * d["gi0"]
                if all(-B30 <= d[k] <= B30 for k in ("gii", "g00", "gi0"))
                else ERR_SENTINEL
            ),
            "mutation": ("flip sub->add (0x2b->0x03)", bytes.fromhex("482bfa"), bytes.fromhex("4803fa")),
        },
        {
            "name": "rattle_la_checked_schur_off",
            "args": [("gij", "rdi"), ("g00", "rsi"), ("gi0", "rdx"), ("g0j", "rcx")],
            "bv_domain": lambda z, v: z.band([bv_in_range(z, v[k], -B30, B30) for k in ("gij", "g00", "gi0", "g0j")]),
            "bv_expr": lambda z, v: z.bvsub(z.bvmul(v["g00"], v["gij"]), z.bvmul(v["gi0"], v["g0j"])),
            "int_domain": lambda z, iv: z.band([int_in_range(z, iv[k], -B30, B30) for k in ("gij", "g00", "gi0", "g0j")]),
            "int_steps": lambda z, iv: [
                z.imul(iv["g00"], iv["gij"]),
                z.imul(iv["gi0"], iv["g0j"]),
                z.isub(z.imul(iv["g00"], iv["gij"]), z.imul(iv["gi0"], iv["g0j"])),
            ],
            "py_spec": lambda d: (
                d["g00"] * d["gij"] - d["gi0"] * d["g0j"]
                if all(-B30 <= d[k] <= B30 for k in ("gij", "g00", "gi0", "g0j"))
                else ERR_SENTINEL
            ),
            "mutation": ("relax upper guard 2^30->2^30+1 (1 byte)", bytes.fromhex("4881ff00000040"), bytes.fromhex("4881ff01000040")),
        },
        {
            "name": "rattle_la_checked_dot2",
            "args": [("u0", "rdi"), ("u1", "rsi"), ("v0", "rdx"), ("v1", "rcx")],
            "bv_domain": lambda z, v: z.band([bv_in_range(z, v[k], -B30, B30) for k in ("u0", "u1", "v0", "v1")]),
            "bv_expr": lambda z, v: z.bvadd(z.bvmul(v["u0"], v["v0"]), z.bvmul(v["u1"], v["v1"])),
            "int_domain": lambda z, iv: z.band([int_in_range(z, iv[k], -B30, B30) for k in ("u0", "u1", "v0", "v1")]),
            "int_steps": lambda z, iv: [
                z.imul(iv["u0"], iv["v0"]),
                z.imul(iv["u1"], iv["v1"]),
                z.iadd(z.imul(iv["u0"], iv["v0"]), z.imul(iv["u1"], iv["v1"])),
            ],
            "py_spec": lambda d: (
                d["u0"] * d["v0"] + d["u1"] * d["v1"]
                if all(-B30 <= d[k] <= B30 for k in ("u0", "u1", "v0", "v1"))
                else ERR_SENTINEL
            ),
            "mutation": ("flip add->sub (0x03->0x2b)", bytes.fromhex("4803fe"), bytes.fromhex("482bfe")),
        },
        {
            "name": "rattle_la_checked_row_elim",
            "args": [("apj", "rdi"), ("aqj", "rsi"), ("c", "rdx")],
            "bv_domain": lambda z, v: z.band([
                bv_in_range(z, v["apj"], -B60, B60),
                bv_in_range(z, v["aqj"], -B30, B30),
                bv_in_range(z, v["c"], -B30, B30),
            ]),
            "bv_expr": lambda z, v: z.bvadd(v["apj"], z.bvmul(v["c"], v["aqj"])),
            "int_domain": lambda z, iv: z.band([
                int_in_range(z, iv["apj"], -B60, B60),
                int_in_range(z, iv["aqj"], -B30, B30),
                int_in_range(z, iv["c"], -B30, B30),
            ]),
            "int_steps": lambda z, iv: [
                z.imul(iv["c"], iv["aqj"]),
                z.iadd(iv["apj"], z.imul(iv["c"], iv["aqj"])),
            ],
            "py_spec": lambda d: (
                d["apj"] + d["c"] * d["aqj"]
                if (-B60 <= d["apj"] <= B60 and -B30 <= d["aqj"] <= B30 and -B30 <= d["c"] <= B30)
                else ERR_SENTINEL
            ),
            "mutation": ("flip add->sub (0x03->0x2b)", bytes.fromhex("4803fe"), bytes.fromhex("482bfe")),
        },
        {
            "name": "rattle_la_checked_qform2",
            "args": [("g00", "rdi"), ("g01", "rsi"), ("g11", "rdx"), ("u0", "rcx"), ("u1", "r8")],
            "bv_domain": lambda z, v: z.band([bv_in_range(z, v[k], -B18, B18) for k in ("g00", "g01", "g11", "u0", "u1")]),
            "bv_expr": lambda z, v: z.bvadd(
                z.bvadd(
                    z.bvmul(v["g00"], z.bvmul(v["u0"], v["u0"])),
                    z.bvmul(z.imm64(2), z.bvmul(v["g01"], z.bvmul(v["u0"], v["u1"]))),
                ),
                z.bvmul(v["g11"], z.bvmul(v["u1"], v["u1"])),
            ),
            "int_domain": lambda z, iv: z.band([int_in_range(z, iv[k], -B18, B18) for k in ("g00", "g01", "g11", "u0", "u1")]),
            "int_steps": lambda z, iv: [
                z.imul(iv["u0"], iv["u0"]),
                z.imul(iv["g00"], iv["u0"], iv["u0"]),
                z.imul(iv["u0"], iv["u1"]),
                z.imul(iv["g01"], iv["u0"], iv["u1"]),
                z.imul(z.iimm(2), iv["g01"], iv["u0"], iv["u1"]),
                z.imul(iv["u1"], iv["u1"]),
                z.imul(iv["g11"], iv["u1"], iv["u1"]),
                z.iadd(z.imul(iv["g00"], iv["u0"], iv["u0"]), z.imul(z.iimm(2), iv["g01"], iv["u0"], iv["u1"])),
                z.iadd(
                    z.imul(iv["g00"], iv["u0"], iv["u0"]),
                    z.imul(z.iimm(2), iv["g01"], iv["u0"], iv["u1"]),
                    z.imul(iv["g11"], iv["u1"], iv["u1"]),
                ),
            ],
            "py_spec": lambda d: (
                d["g00"] * d["u0"] * d["u0"] + 2 * d["g01"] * d["u0"] * d["u1"] + d["g11"] * d["u1"] * d["u1"]
                if all(-B18 <= d[k] <= B18 for k in ("g00", "g01", "g11", "u0", "u1"))
                else ERR_SENTINEL
            ),
            "mutation": ("flip lea scale *2->*4 (0x77->0xb7)", bytes.fromhex("488d0c77"), bytes.fromhex("488d0cb7")),
        },
    ]

    z3 = Z3()
    tv_results = []
    mutation_results = []
    for sp in specs:
        name = sp["name"]
        info = resolve_export(data, segs, SO_PATH, name, syms[name])
        arg_regs = [r for _a, r in sp["args"]]
        adapter_ok = verify_scalar_adapter_abi(info["adapter_insns"], arg_regs)
        raw, clean_lines = extract_leaf_bytes(data, segs, SO_PATH, info["callee_va"])
        leaf_sha = hashlib.sha256(raw).hexdigest()

        # Proof B1: QF_BV universal 64-bit equivalence over ALL (2^64)^k inputs
        v = {arg: z3.var64(arg) for arg, _r in sp["args"]}
        init_regs = {reg: v[arg] for arg, reg in sp["args"]}
        actual_rax = symbolic_execute_leaf(z3, raw, init_regs)
        dom_bv = sp["bv_domain"](z3, v)
        spec_bv = z3.ite(dom_bv, sp["bv_expr"](z3, v), z3.imm64(ERR_SENTINEL))
        bv_status, bv_ms, bv_cex = z3.check_bv(z3.bnot(z3.eq(actual_rax, spec_bv)), {**v, "actual_rax": actual_rax})
        assert bv_status == "UNSAT", f"B1 QF_BV FAILED for {name}: {bv_status} cex={bv_cex}"

        # Proof B2: QF_NRA exact real-algebraic zero-overflow proof over R (strictly stronger than Z!)
        iv = {arg: z3.ivar(f"real_{arg}") for arg, _r in sp["args"]}
        dom_int = sp["int_domain"](z3, iv)
        any_ovf = z3.bor([int_oob_i64(z3, st) for st in sp["int_steps"](z3, iv)])
        ovf_status, ovf_ms = z3.check_nra(z3.band([dom_int, any_ovf]))
        assert ovf_status == "UNSAT", f"B2 QF_NRA NO-OVERFLOW FAILED for {name}: {ovf_status}"

        tv_results.append({
            "function": name,
            "arity": len(sp["args"]),
            "input_space": f"2^{64 * len(sp['args'])}",
            "callee_va": hex(info["callee_va"]),
            "leaf_bytes": len(raw),
            "leaf_insns": len(clean_lines),
            "leaf_sha256": leaf_sha,
            "adapter_abi_verified": adapter_ok,
            "b1_qfbv_universal_status": bv_status,
            "b1_qfbv_ms": bv_ms,
            "b2_qfnra_no_overflow_status": ovf_status,
            "b2_qfnra_ms": ovf_ms,
        })

        # Proof B3: 1-byte valid machine-code mutation control (must return SAT + verified CEX!)
        mdesc, pat, repl = sp["mutation"]
        assert len(pat) == len(repl) and sum(a != b for a, b in zip(pat, repl)) == 1
        idx = raw.find(pat)
        assert idx >= 0, f"Pattern {pat.hex()} not found in {name}"
        mutated = raw[:idx] + repl + raw[idx + len(pat):]
        mut_rax = symbolic_execute_leaf(z3, mutated, init_regs)
        m_status, m_ms, m_cex = z3.check_bv(z3.bnot(z3.eq(mut_rax, spec_bv)), {**v, "mutated_rax": mut_rax})
        assert m_status == "SAT" and m_cex is not None, f"B3 MUTATION FAILED for {name}: {m_status}"
        expected_py = sp["py_spec"](m_cex)
        assert m_cex["mutated_rax"] != expected_py, f"CEX did not disagree with py_spec for {name}"
        mutation_results.append({
            "function": name,
            "mutation": mdesc,
            "byte_offset_in_leaf": idx + [i for i, (a, b) in enumerate(zip(pat, repl)) if a != b][0],
            "z3_status": m_status,
            "solve_ms": m_ms,
            "counterexample_inputs": {k: m_cex[k] for k, _r in sp["args"]},
            "mutated_rax": m_cex["mutated_rax"],
            "expected_spec_rax": expected_py,
            "python_verified_disagreement": True,
        })

    z3_ver = z3.version
    z3.close()

    receipt = {
        "schema": "rattle-x86_64-translation-validation-v1",
        "binary": SO_PATH.name,
        "binary_bytes": len(data),
        "binary_sha256": so_sha256,
        "z3_library": "libz3.so.4",
        "z3_version": z3_ver,
        "all_10_exports_non_constant_folded": True,
        "exports_audit": all_exports_audit,
        "scalar_leaves_proved_unsat": len(tv_results),
        "scalar_leaves_total": len(specs),
        "translation_validation": tv_results,
        "mutation_controls_caught_sat": len(mutation_results),
        "mutation_controls_total": len(specs),
        "mutation_controls": mutation_results,
        "trust_boundary": (
            "Trusts ELF64/nm parsing, our straight-line x86-64 opcode semantics decoder "
            "(cmp, jcc, movabs, mov, add, sub, imul, lea, ret), Rattle SysV-ABI adapter "
            "structural check, and libz3.so.4 (QF_BV + QF_NRA). The 4 loop-bearing matrix "
            "verifiers are proved in Rattle verdict -O3 --no-fallback and FFI-tested dynamically "
            "rather than SMT-translated at the x86-64 machine-code level."
        ),
    }
    (OUT_DIR / "z3_x86_tv_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (OUT_DIR / "leaf_disassembly.txt").write_text("\n".join(disasm_dump) + "\n")
    print(f"Z3 x86-64 TV PASSED: {len(tv_results)}/{len(specs)} UNSAT (B1 QF_BV universal + B2 QF_NRA zero-overflow) | "
          f"{len(mutation_results)}/{len(specs)} 1-byte mutations caught SAT with verified CEX | Z3 {z3_ver}")
    for r in tv_results:
        print(f"  [UNSAT] {r['function']:30s} {r['input_space']:8s} {r['leaf_bytes']:3d}B {r['leaf_insns']:2d} insns "
              f"(B1={r['b1_qfbv_ms']:.2f}ms, B2={r['b2_qfnra_ms']:.2f}ms)")
    for m in mutation_results:
        print(f"  [SAT  ] {m['function']:30s} {m['mutation']:40s} mut={m['mutated_rax']} != spec={m['expected_spec_rax']}")


if __name__ == "__main__":
    main()
