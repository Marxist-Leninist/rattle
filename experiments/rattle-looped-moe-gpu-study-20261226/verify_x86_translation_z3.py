#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Independent x86-64 Machine-Code Translation Validator via libz3.so.4
for Pure-Rattle `-O3 --no-fallback` Looped MoE Library (`out/rattle_looped_moe_cert_proved.so`).

Verifies:
  1. All 6 dynamic `rattle_lmoe_*` exports are genuine, non-constant-folded x86-64 machine code
     (with disassembly snapshot saved to `out/leaf_disassembly.txt`).
  2. For all 4 scalar leaf exports (`rattle_lmoe_beta25_mix`, `rattle_lmoe_beta25_contract_gap`,
     `rattle_lmoe_hybrid_kv_pairs2`, `rattle_lmoe_state_delta_mac`):
     - Verifies the SysV-ABI adapter saves/reloads the exact argument registers and returns `rax`.
     - Strictly decodes raw x86-64 ELF machine bytes (rejecting unsupported opcodes/cycles/escapes)
       and symbolically lifts them to 64-bit Z3 bit-vectors.
     - Proof B1 (`QF_BV` universal over all (2^64)^k inputs): proves UNSAT of any discrepancy
       between lifted machine code and guarded 64-bit spec.
     - Proof B2 (`QF_NRA` over exact unbounded reals/integers): proves UNSAT of any intermediate or
       final 64-bit signed overflow/underflow under the input guards.
  3. 4/4 valid single-byte x86-64 machine-code mutation controls yield Z3 `SAT` with concrete
     verified 64-bit counterexamples.
"""
import ctypes
import hashlib
import json
import re
import struct
import subprocess
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT_DIR = BASE / "out"
SO_PATH = OUT_DIR / "rattle_looped_moe_cert_proved.so"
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
        c_vp, c_u, c_i, c_b, c_u64, c_cp = (
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_bool, ctypes.c_uint64, ctypes.c_char_p
        )
        L.Z3_get_version.argtypes = [ctypes.POINTER(c_u)] * 4
        L.Z3_get_version.restype = None
        maj, min_, bld, rev = c_u(), c_u(), c_u(), c_u()
        L.Z3_get_version(ctypes.byref(maj), ctypes.byref(min_), ctypes.byref(bld), ctypes.byref(rev))
        self.version = f"{maj.value}.{min_.value}.{bld.value}.{rev.value}"

        L.Z3_mk_config.argtypes = []; L.Z3_mk_config.restype = c_vp
        L.Z3_del_config.argtypes = [c_vp]
        L.Z3_mk_context.argtypes = [c_vp]; L.Z3_mk_context.restype = c_vp
        L.Z3_del_context.argtypes = [c_vp]
        L.Z3_mk_bv_sort.argtypes = [c_vp, c_u]; L.Z3_mk_bv_sort.restype = c_vp
        L.Z3_mk_real_sort.argtypes = [c_vp]; L.Z3_mk_real_sort.restype = c_vp
        L.Z3_mk_string_symbol.argtypes = [c_vp, c_cp]; L.Z3_mk_string_symbol.restype = c_vp
        L.Z3_mk_const.argtypes = [c_vp, c_vp, c_vp]; L.Z3_mk_const.restype = c_vp
        L.Z3_mk_unsigned_int64.argtypes = [c_vp, c_u64, c_vp]; L.Z3_mk_unsigned_int64.restype = c_vp
        L.Z3_mk_numeral.argtypes = [c_vp, c_cp, c_vp]; L.Z3_mk_numeral.restype = c_vp

        for fn in (
            "Z3_mk_bvadd", "Z3_mk_bvsub", "Z3_mk_bvmul", "Z3_mk_bvand", "Z3_mk_bvshl",
            "Z3_mk_bvslt", "Z3_mk_bvsle", "Z3_mk_bvsgt", "Z3_mk_bvsge",
            "Z3_mk_bvult", "Z3_mk_bvule", "Z3_mk_bvugt", "Z3_mk_bvuge",
            "Z3_mk_lt", "Z3_mk_le", "Z3_mk_gt", "Z3_mk_ge", "Z3_mk_eq",
        ):
            getattr(L, fn).argtypes = [c_vp, c_vp, c_vp]
            getattr(L, fn).restype = c_vp

        L.Z3_mk_not.argtypes = [c_vp, c_vp]; L.Z3_mk_not.restype = c_vp
        L.Z3_mk_ite.argtypes = [c_vp, c_vp, c_vp, c_vp]; L.Z3_mk_ite.restype = c_vp
        for fn in ("Z3_mk_and", "Z3_mk_or", "Z3_mk_add", "Z3_mk_sub", "Z3_mk_mul"):
            getattr(L, fn).argtypes = [c_vp, c_u, ctypes.POINTER(c_vp)]
            getattr(L, fn).restype = c_vp

        L.Z3_mk_params.argtypes = [c_vp]; L.Z3_mk_params.restype = c_vp
        L.Z3_params_inc_ref.argtypes = [c_vp, c_vp]
        L.Z3_params_dec_ref.argtypes = [c_vp, c_vp]
        L.Z3_params_set_bool.argtypes = [c_vp, c_vp, c_vp, c_b]
        L.Z3_simplify_ex.argtypes = [c_vp, c_vp, c_vp]; L.Z3_simplify_ex.restype = c_vp

        L.Z3_mk_solver.argtypes = [c_vp]; L.Z3_mk_solver.restype = c_vp
        L.Z3_mk_solver_for_logic.argtypes = [c_vp, c_vp]; L.Z3_mk_solver_for_logic.restype = c_vp
        L.Z3_solver_inc_ref.argtypes = [c_vp, c_vp]
        L.Z3_solver_dec_ref.argtypes = [c_vp, c_vp]
        L.Z3_solver_assert.argtypes = [c_vp, c_vp, c_vp]
        L.Z3_solver_check.argtypes = [c_vp, c_vp]; L.Z3_solver_check.restype = c_i
        L.Z3_solver_get_model.argtypes = [c_vp, c_vp]; L.Z3_solver_get_model.restype = c_vp
        L.Z3_model_inc_ref.argtypes = [c_vp, c_vp]
        L.Z3_model_dec_ref.argtypes = [c_vp, c_vp]
        L.Z3_model_eval.argtypes = [c_vp, c_vp, c_vp, c_b, ctypes.POINTER(c_vp)]; L.Z3_model_eval.restype = c_b
        L.Z3_get_numeral_uint64.argtypes = [c_vp, c_vp, ctypes.POINTER(c_u64)]; L.Z3_get_numeral_uint64.restype = c_b

        cfg = L.Z3_mk_config()
        self.ctx = L.Z3_mk_context(cfg)
        L.Z3_del_config(cfg)
        self.bv64 = L.Z3_mk_bv_sort(self.ctx, 64)
        self.real_sort = L.Z3_mk_real_sort(self.ctx)
        self.simp_params = L.Z3_mk_params(self.ctx)
        L.Z3_params_inc_ref(self.ctx, self.simp_params)
        for flag in (b"som", b"flat", b"sort_sums"):
            L.Z3_params_set_bool(self.ctx, self.simp_params, L.Z3_mk_string_symbol(self.ctx, flag), True)

    def simplify(self, a): return self.lib.Z3_simplify_ex(self.ctx, a, self.simp_params)
    def var64(self, name): return self.lib.Z3_mk_const(self.ctx, self.lib.Z3_mk_string_symbol(self.ctx, name.encode()), self.bv64)
    def rvar(self, name): return self.lib.Z3_mk_const(self.ctx, self.lib.Z3_mk_string_symbol(self.ctx, name.encode()), self.real_sort)
    def imm64(self, val): return self.lib.Z3_mk_unsigned_int64(self.ctx, val & ((1 << 64) - 1), self.bv64)
    def iimm(self, val): return self.lib.Z3_mk_numeral(self.ctx, str(val).encode(), self.real_sort)

    def bvadd(self, a, b): return self.lib.Z3_mk_bvadd(self.ctx, a, b)
    def bvsub(self, a, b): return self.lib.Z3_mk_bvsub(self.ctx, a, b)
    def bvmul(self, a, b): return self.lib.Z3_mk_bvmul(self.ctx, a, b)
    def bvand(self, a, b): return self.lib.Z3_mk_bvand(self.ctx, a, b)
    def bvshl(self, a, b): return self.lib.Z3_mk_bvshl(self.ctx, a, b)
    def bvslt(self, a, b): return self.lib.Z3_mk_bvslt(self.ctx, a, b)
    def bvsle(self, a, b): return self.lib.Z3_mk_bvsle(self.ctx, a, b)
    def bvsgt(self, a, b): return self.lib.Z3_mk_bvsgt(self.ctx, a, b)
    def bvsge(self, a, b): return self.lib.Z3_mk_bvsge(self.ctx, a, b)
    def bvugt(self, a, b): return self.lib.Z3_mk_bvugt(self.ctx, a, b)
    def bvuge(self, a, b): return self.lib.Z3_mk_bvuge(self.ctx, a, b)
    def bvult(self, a, b): return self.lib.Z3_mk_bvult(self.ctx, a, b)
    def bvule(self, a, b): return self.lib.Z3_mk_bvule(self.ctx, a, b)

    def iadd(self, *xs): return self.lib.Z3_mk_add(self.ctx, len(xs), (ctypes.c_void_p * len(xs))(*xs))
    def isub(self, *xs): return self.lib.Z3_mk_sub(self.ctx, len(xs), (ctypes.c_void_p * len(xs))(*xs))
    def imul(self, *xs): return self.lib.Z3_mk_mul(self.ctx, len(xs), (ctypes.c_void_p * len(xs))(*xs))
    def ilt(self, a, b): return self.lib.Z3_mk_lt(self.ctx, a, b)
    def ile(self, a, b): return self.lib.Z3_mk_le(self.ctx, a, b)
    def igt(self, a, b): return self.lib.Z3_mk_gt(self.ctx, a, b)
    def ige(self, a, b): return self.lib.Z3_mk_ge(self.ctx, a, b)
    def eq(self, a, b): return self.lib.Z3_mk_eq(self.ctx, a, b)
    def bnot(self, a): return self.lib.Z3_mk_not(self.ctx, a)
    def ite(self, c, t, e): return self.lib.Z3_mk_ite(self.ctx, c, t, e)
    def band(self, xs): return self.lib.Z3_mk_and(self.ctx, len(xs), (ctypes.c_void_p * len(xs))(*xs))
    def bor(self, xs): return self.lib.Z3_mk_or(self.ctx, len(xs), (ctypes.c_void_p * len(xs))(*xs))

    def check_bv(self, formula, watch_vars=None):
        s = self.lib.Z3_mk_solver(self.ctx)
        self.lib.Z3_solver_inc_ref(self.ctx, s)
        t0 = time.perf_counter()
        self.lib.Z3_solver_assert(self.ctx, s, self.simplify(formula))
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
                model_vals[k] = u64.value - (1 << 64) if u64.value >= (1 << 63) else u64.value
            self.lib.Z3_model_dec_ref(self.ctx, m)
        self.lib.Z3_solver_dec_ref(self.ctx, s)
        return {Z3_L_FALSE: "UNSAT", Z3_L_TRUE: "SAT", Z3_L_UNDEF: "UNKNOWN"}[res], round(dt_ms, 3), model_vals

    def check_nra(self, formula):
        s = self.lib.Z3_mk_solver_for_logic(self.ctx, self.lib.Z3_mk_string_symbol(self.ctx, b"QF_NRA"))
        self.lib.Z3_solver_inc_ref(self.ctx, s)
        t0 = time.perf_counter()
        self.lib.Z3_solver_assert(self.ctx, s, formula)
        res = self.lib.Z3_solver_check(self.ctx, s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.lib.Z3_solver_dec_ref(self.ctx, s)
        return {Z3_L_FALSE: "UNSAT", Z3_L_TRUE: "SAT", Z3_L_UNDEF: "UNKNOWN"}[res], round(dt_ms, 3)


REG_NAMES = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
]


def decode_insn(code: bytes, pc: int):
    p = pc
    rex = 0
    if 0x40 <= code[p] <= 0x4F:
        rex = code[p]; p += 1
    rex_w = (rex >> 3) & 1
    rex_r = (rex >> 2) & 1
    rex_x = (rex >> 1) & 1
    rex_b = rex & 1
    b0 = code[p]; p += 1

    if b0 == 0xC3 and rex == 0:
        return p, ("ret",)
    if b0 in (0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7C, 0x7D, 0x7E, 0x7F) and rex == 0:
        rel8 = struct.unpack_from("<b", code, p)[0]; p += 1
        cc = {
            0x72: "jb", 0x73: "jae", 0x74: "je", 0x75: "jne", 0x76: "jbe", 0x77: "ja",
            0x78: "js", 0x79: "jns", 0x7C: "jl", 0x7D: "jge", 0x7E: "jle", 0x7F: "jg",
        }[b0]
        return p, ("jcc", cc, p + rel8)

    if rex_w != 1:
        raise ValueError(f"Unsupported non-REX.W opcode at +{pc:#x}: rex={rex:#x} b0={b0:#x}")

    if 0xB8 <= b0 <= 0xBF:
        rd = (rex_b << 3) | (b0 - 0xB8)
        imm64 = struct.unpack_from("<Q", code, p)[0]; p += 8
        return p, ("movabs", REG_NAMES[rd], imm64)

    if b0 == 0x0F:
        b1 = code[p]; p += 1
        if b1 == 0xAF:
            modrm = code[p]; p += 1
            if ((modrm >> 6) & 3) != 3:
                raise ValueError(f"Unsupported mem imul at +{pc:#x}")
            return p, ("imul", REG_NAMES[(rex_r << 3) | ((modrm >> 3) & 7)], REG_NAMES[(rex_b << 3) | (modrm & 7)])
        raise ValueError(f"Unsupported 0f {b1:#x} at +{pc:#x}")

    if b0 in (0x81, 0x83):
        modrm = code[p]; p += 1
        mod, ext, rm = (modrm >> 6) & 3, (modrm >> 3) & 7, (rex_b << 3) | (modrm & 7)
        if mod != 3 or ext != 7:
            raise ValueError(f"Unsupported {b0:#x} modrm={modrm:#x} at +{pc:#x}")
        imm = struct.unpack_from("<i" if b0 == 0x81 else "<b", code, p)[0]
        p += 4 if b0 == 0x81 else 1
        return p, ("cmp_imm", REG_NAMES[rm], imm)

    if b0 == 0xC1:
        modrm = code[p]; p += 1
        mod, ext, rm = (modrm >> 6) & 3, (modrm >> 3) & 7, (rex_b << 3) | (modrm & 7)
        if mod != 3 or ext != 4:
            raise ValueError(f"Unsupported c1 modrm={modrm:#x} at +{pc:#x}")
        imm8 = code[p]; p += 1
        return p, ("shl_imm", REG_NAMES[rm], imm8)

    if b0 in (0x39, 0x3B, 0x85):
        modrm = code[p]; p += 1
        mod = (modrm >> 6) & 3
        reg = (rex_r << 3) | ((modrm >> 3) & 7)
        rm = (rex_b << 3) | (modrm & 7)
        if mod != 3:
            raise ValueError(f"Unsupported mem cmp/test {b0:#x} at +{pc:#x}")
        if b0 == 0x39: return p, ("cmp_reg", REG_NAMES[rm], REG_NAMES[reg])
        if b0 == 0x3B: return p, ("cmp_reg", REG_NAMES[reg], REG_NAMES[rm])
        return p, ("test_reg", REG_NAMES[rm], REG_NAMES[reg])

    if b0 in (0x01, 0x03, 0x29, 0x2B, 0x89, 0x8B):
        modrm = code[p]; p += 1
        mod = (modrm >> 6) & 3
        reg = (rex_r << 3) | ((modrm >> 3) & 7)
        rm = (rex_b << 3) | (modrm & 7)
        if mod != 3:
            raise ValueError(f"Unsupported mem arith {b0:#x} at +{pc:#x}")
        op_map = {
            0x03: ("add", REG_NAMES[reg], REG_NAMES[rm]),
            0x01: ("add", REG_NAMES[rm], REG_NAMES[reg]),
            0x2B: ("sub", REG_NAMES[reg], REG_NAMES[rm]),
            0x29: ("sub", REG_NAMES[rm], REG_NAMES[reg]),
            0x8B: ("mov", REG_NAMES[reg], REG_NAMES[rm]),
            0x89: ("mov", REG_NAMES[rm], REG_NAMES[reg]),
        }
        return p, op_map[b0]

    if b0 == 0x8D:
        modrm = code[p]; p += 1
        mod = (modrm >> 6) & 3
        reg = (rex_r << 3) | ((modrm >> 3) & 7)
        rm_low = modrm & 7
        if mod == 3:
            raise ValueError(f"Invalid lea mod=3 at +{pc:#x}")
        base_reg = index_reg = None
        scale = 1
        disp = 0
        if rm_low == 4:
            sib = code[p]; p += 1
            scale = 1 << ((sib >> 6) & 3)
            idx_bits = (rex_x << 3) | ((sib >> 3) & 7)
            base_bits = (rex_b << 3) | (sib & 7)
            if idx_bits != 4:
                index_reg = REG_NAMES[idx_bits]
            if (sib & 7) == 5 and mod == 0:
                disp = struct.unpack_from("<i", code, p)[0]; p += 4
            else:
                base_reg = REG_NAMES[base_bits]
                if mod == 1:
                    disp = struct.unpack_from("<b", code, p)[0]; p += 1
                elif mod == 2:
                    disp = struct.unpack_from("<i", code, p)[0]; p += 4
        else:
            if mod == 0 and rm_low == 5:
                raise ValueError(f"RIP-relative lea unsupported at +{pc:#x}")
            base_reg = REG_NAMES[(rex_b << 3) | rm_low]
            if mod == 1:
                disp = struct.unpack_from("<b", code, p)[0]; p += 1
            elif mod == 2:
                disp = struct.unpack_from("<i", code, p)[0]; p += 4
        return p, ("lea", REG_NAMES[reg], base_reg, index_reg, scale, disp)

    raise ValueError(f"Unsupported opcode at +{pc:#x}: rex={rex:#x} b0={b0:#x}")


def symbolic_execute_leaf(z3: Z3, code: bytes, init_regs: dict):
    memo = {}

    def get_insn(pc):
        if pc not in memo:
            memo[pc] = decode_insn(code, pc)
        return memo[pc]

    def run(pc, regs, flags, visited):
        if pc in visited:
            raise ValueError(f"Cycle detected at +{pc:#x}")
        visited = visited | {pc}
        next_pc, ins = get_insn(pc)
        op = ins[0]
        if op == "ret":
            return regs["rax"]
        if op == "cmp_imm":
            _, r, imm = ins
            return run(next_pc, regs, ("cmp", regs[r], z3.imm64(imm)), visited)
        if op == "cmp_reg":
            _, r1, r2 = ins
            return run(next_pc, regs, ("cmp", regs[r1], regs[r2]), visited)
        if op == "test_reg":
            _, r1, r2 = ins
            return run(next_pc, regs, ("test", z3.bvand(regs[r1], regs[r2])), visited)
        if op == "jcc":
            _, cc, target = ins
            if flags is None:
                raise ValueError(f"Branch {cc} without flags at +{pc:#x}")
            if not (0 <= target < len(code)):
                raise ValueError(f"Branch target {target:#x} escapes leaf")
            if flags[0] == "cmp":
                a, b = flags[1], flags[2]
                cond = {
                    "jl": z3.bvslt(a, b), "jle": z3.bvsle(a, b),
                    "jg": z3.bvsgt(a, b), "jge": z3.bvsge(a, b),
                    "jb": z3.bvult(a, b), "jbe": z3.bvule(a, b),
                    "ja": z3.bvugt(a, b), "jae": z3.bvuge(a, b),
                    "je": z3.eq(a, b),    "jne": z3.bnot(z3.eq(a, b)),
                }[cc]
            elif flags[0] == "test":
                v = flags[1]
                zero = z3.imm64(0)
                cond = {
                    "js": z3.bvslt(v, zero), "jns": z3.bvsge(v, zero),
                    "je": z3.eq(v, zero),    "jne": z3.bnot(z3.eq(v, zero)),
                }[cc]
            else:
                raise ValueError(f"Unknown flags {flags[0]}")
            return z3.ite(cond, run(target, dict(regs), flags, visited), run(next_pc, dict(regs), flags, visited))

        nr = dict(regs)
        if op == "movabs":
            nr[ins[1]] = z3.imm64(ins[2])
            return run(next_pc, nr, flags, visited)
        if op == "mov":
            nr[ins[1]] = regs[ins[2]]
            return run(next_pc, nr, flags, visited)
        if op == "add":
            nr[ins[1]] = z3.bvadd(regs[ins[1]], regs[ins[2]])
            return run(next_pc, nr, None, visited)
        if op == "sub":
            nr[ins[1]] = z3.bvsub(regs[ins[1]], regs[ins[2]])
            return run(next_pc, nr, None, visited)
        if op == "imul":
            nr[ins[1]] = z3.bvmul(regs[ins[1]], regs[ins[2]])
            return run(next_pc, nr, None, visited)
        if op == "shl_imm":
            k = ins[2] & 63
            nr[ins[1]] = z3.bvmul(regs[ins[1]], z3.imm64(1 << k))
            return run(next_pc, nr, None, visited)
        if op == "lea":
            _, dst, base_reg, index_reg, scale, disp = ins
            acc = regs[base_reg] if base_reg is not None else None
            if index_reg is not None:
                term = regs[index_reg] if scale == 1 else z3.bvmul(z3.imm64(scale), regs[index_reg])
                acc = term if acc is None else z3.bvadd(acc, term)
            if disp != 0:
                acc = z3.imm64(disp) if acc is None else z3.bvadd(acc, z3.imm64(disp))
            nr[dst] = z3.imm64(0) if acc is None else acc
            return run(next_pc, nr, flags, visited)
        raise ValueError(f"Unhandled op {ins}")

    return run(0, dict(init_regs), None, frozenset())


def parse_elf_pt_load(data: bytes):
    assert data[:4] == b"\x7fELF" and data[4] == 2
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    segs = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, _flags, p_offset, p_vaddr, _pa, p_filesz, p_memsz, _al = struct.unpack_from("<IIQQQQQQ", data, off)
        if p_type == 1:
            segs.append((p_vaddr, p_vaddr + p_filesz, p_offset))
    return segs


def vread(data: bytes, segs, va: int, n: int) -> bytes:
    for lo, hi, foff in segs:
        if lo <= va and va + n <= hi:
            return data[foff + (va - lo): foff + (va - lo) + n]
    raise ValueError(f"VA {va:#x}+{n} not mapped")


def disas_range(so_path: Path, start: int, stop: int):
    out = subprocess.check_output(
        ["objdump", "-d", "-M", "intel", f"--start-address={hex(start)}", f"--stop-address={hex(stop)}", str(so_path)],
        text=True,
    )
    return [l for l in out.splitlines() if re.match(r"^\s*[0-9a-f]+:\s", l)]


def resolve_export(data: bytes, segs, so_path: Path, name: str, va: int):
    stub = vread(data, segs, va, 20)
    assert stub[:12] == bytes.fromhex("488d0505000000480300ffe0"), f"Unexpected stub for {name}: {stub.hex()}"
    rel = struct.unpack_from("<q", stub, 12)[0]
    tramp_va = va + 12 + rel
    tramp = vread(data, segs, tramp_va, 8)
    assert tramp[0] == 0xE9
    adapter_va = tramp_va + 5 + struct.unpack_from("<i", tramp, 1)[0]
    lines = disas_range(so_path, adapter_va, adapter_va + 0x100)
    call_va = None
    adapter_insns = []
    for l in lines:
        adapter_insns.append(l)
        m = re.search(r"\bcall\s+([0-9a-f]+)\b", l)
        if m:
            call_va = int(m.group(1), 16)
        if "\tret" in l:
            break
    assert call_va is not None, f"No call found in adapter of {name}"
    return {"stub_va": va, "trampoline_va": tramp_va, "adapter_va": adapter_va, "callee_va": call_va, "adapter_insns": adapter_insns}


def verify_scalar_adapter_abi(adapter_insns, arg_regs):
    joined = "\n".join(adapter_insns)
    for r in arg_regs:
        assert re.search(rf"mov\s+QWORD PTR \[r10-0x[0-9a-f]+\],{r}\b", joined), f"Adapter missing save of {r}"
        assert re.search(rf"mov\s+{r},QWORD PTR \[r10-0x[0-9a-f]+\]", joined), f"Adapter missing reload of {r}"
    assert "mov    QWORD PTR [r10-0x20],rax" in joined and "mov    rax,QWORD PTR [r10-0x20]" in joined


def extract_leaf_bytes(data: bytes, segs, so_path: Path, callee_va: int):
    buf = vread(data, segs, callee_va, 512)
    pc = 0
    end_pc = 0
    max_target = 0
    while pc < len(buf):
        if buf[pc] == 0xCC:
            break
        nxt, ins = decode_insn(buf, pc)
        if ins[0] == "jcc":
            max_target = max(max_target, ins[2])
        end_pc = nxt
        if ins[0] == "ret" and nxt > max_target:
            break
        pc = nxt
    raw = buf[:end_pc]
    blines = disas_range(so_path, callee_va, callee_va + end_pc)
    return raw, [l.strip() for l in blines]


def main():
    data = SO_PATH.read_bytes()
    so_sha256 = hashlib.sha256(data).hexdigest()
    segs = parse_elf_pt_load(data)

    nm = subprocess.check_output(["nm", "-D", "--defined-only", str(SO_PATH)], text=True)
    syms = {}
    for line in nm.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2].startswith("rattle_lmoe_"):
            syms[parts[2]] = int(parts[0], 16)
    assert len(syms) == 6, f"Expected 6 rattle_lmoe_* exports, found {len(syms)}"

    scalar_names = {
        "rattle_lmoe_beta25_mix",
        "rattle_lmoe_beta25_contract_gap",
        "rattle_lmoe_hybrid_kv_pairs2",
        "rattle_lmoe_state_delta_mac",
    }

    all_exports_audit = {}
    disasm_dump = [f"# Disassembly snapshot of {SO_PATH.name} (SHA-256: {so_sha256})\n"]
    for name in sorted(syms):
        info = resolve_export(data, segs, SO_PATH, name, syms[name])
        if name in scalar_names:
            _raw, body_lines = extract_leaf_bytes(data, segs, SO_PATH, info["callee_va"])
        else:
            blines = disas_range(SO_PATH, info["callee_va"], info["callee_va"] + 0x700)
            body_lines = []
            for l in blines:
                if "\tint3" in l:
                    break
                body_lines.append(l.strip())
        has_branch = any(re.search(r"\b(jl|jg|jle|jge|je|jne|ja|jbe|js|jb|jmp)\b", l) for l in body_lines)
        has_arith = any(re.search(r"\b(imul|add|sub|lea|shl)\b", l) for l in body_lines)
        assert len(body_lines) >= 15 and has_branch and has_arith, f"{name} looks constant-folded or stubbed!"
        all_exports_audit[name] = {
            "stub_va": hex(info["stub_va"]),
            "trampoline_va": hex(info["trampoline_va"]),
            "adapter_va": hex(info["adapter_va"]),
            "callee_va": hex(info["callee_va"]),
            "instruction_count": len(body_lines),
            "non_constant_folded": True,
        }
        disasm_dump.append(f"\n## {name} (callee={hex(info['callee_va'])}, {len(body_lines)} insns)\n")
        disasm_dump.extend(body_lines if name in scalar_names else body_lines[:24])

    B60 = 1152921504606846976
    B56 = 72057594037927936
    B58 = 288230376151711744
    B28 = 268435456

    def bv_in(z, x, lo, hi):
        return z.band([z.bvsge(x, z.imm64(lo)), z.bvsle(x, z.imm64(hi))])

    def r_in(z, x, lo, hi):
        return z.band([z.ige(x, z.iimm(lo)), z.ile(x, z.iimm(hi))])

    def r_oob(z, expr):
        return z.bor([z.ilt(expr, z.iimm(I64_MIN)), z.igt(expr, z.iimm(I64_MAX))])

    specs = [
        {
            "name": "rattle_lmoe_beta25_mix",
            "args": [("y", "rdi"), ("x0", "rsi")],
            "bv_domain": lambda z, v: z.band([bv_in(z, v["y"], -B60, B60), bv_in(z, v["x0"], -B60, B60)]),
            "bv_expr": lambda z, v: z.bvadd(z.bvmul(z.imm64(3), v["y"]), v["x0"]),
            "int_domain": lambda z, iv: z.band([r_in(z, iv["y"], -B60, B60), r_in(z, iv["x0"], -B60, B60)]),
            "int_steps": lambda z, iv: [z.imul(z.iimm(3), iv["y"]), z.iadd(z.imul(z.iimm(3), iv["y"]), iv["x0"])],
            "py_spec": lambda d: 3 * d["y"] + d["x0"] if (-B60 <= d["y"] <= B60 and -B60 <= d["x0"] <= B60) else ERR_SENTINEL,
            "mutation": ("flip add->sub in 3*y+x0 (0x03->0x2b)", bytes.fromhex("4803f1"), bytes.fromhex("482bf1")),
        },
        {
            "name": "rattle_lmoe_beta25_contract_gap",
            "args": [("d_in_sq", "rdi"), ("d_out_sq", "rsi")],
            "bv_domain": lambda z, v: z.band([bv_in(z, v["d_in_sq"], 0, B56), bv_in(z, v["d_out_sq"], 0, B56)]),
            "bv_expr": lambda z, v: z.bvsub(z.bvmul(z.imm64(16), v["d_out_sq"]), z.bvmul(z.imm64(9), v["d_in_sq"])),
            "int_domain": lambda z, iv: z.band([r_in(z, iv["d_in_sq"], 0, B56), r_in(z, iv["d_out_sq"], 0, B56)]),
            "int_steps": lambda z, iv: [
                z.imul(z.iimm(16), iv["d_out_sq"]),
                z.imul(z.iimm(9), iv["d_in_sq"]),
                z.isub(z.imul(z.iimm(16), iv["d_out_sq"]), z.imul(z.iimm(9), iv["d_in_sq"])),
            ],
            "py_spec": lambda d: 16 * d["d_out_sq"] - 9 * d["d_in_sq"] if (0 <= d["d_in_sq"] <= B56 and 0 <= d["d_out_sq"] <= B56) else ERR_SENTINEL,
            "mutation": ("mutate shl rsi,4 -> shl rsi,3 (16*d_out -> 8*d_out)", bytes.fromhex("48c1e604"), bytes.fromhex("48c1e603")),
        },
        {
            "name": "rattle_lmoe_hybrid_kv_pairs2",
            "args": [("t_len", "rdi"), ("w_len", "rsi")],
            "bv_domain": lambda z, v: z.band([
                z.bvsge(v["w_len"], z.imm64(1)),
                z.bvsle(v["w_len"], v["t_len"]),
                z.bvsle(v["t_len"], z.imm64(65536)),
            ]),
            "bv_expr": lambda z, v: z.bvadd(
                z.bvsub(
                    z.bvmul(z.imm64(6), z.bvmul(v["t_len"], v["w_len"])),
                    z.bvmul(z.imm64(3), z.bvmul(v["w_len"], z.bvsub(v["w_len"], z.imm64(1)))),
                ),
                z.bvmul(v["t_len"], z.bvadd(v["t_len"], z.imm64(1))),
            ),
            "int_domain": lambda z, iv: z.band([
                z.ige(iv["w_len"], z.iimm(1)),
                z.ile(iv["w_len"], iv["t_len"]),
                z.ile(iv["t_len"], z.iimm(65536)),
            ]),
            "int_steps": lambda z, iv: [
                z.imul(iv["t_len"], iv["w_len"]),
                z.imul(iv["w_len"], z.isub(iv["w_len"], z.iimm(1))),
                z.imul(iv["t_len"], z.iadd(iv["t_len"], z.iimm(1))),
                z.iadd(
                    z.isub(
                        z.imul(z.iimm(6), z.imul(iv["t_len"], iv["w_len"])),
                        z.imul(z.iimm(3), z.imul(iv["w_len"], z.isub(iv["w_len"], z.iimm(1)))),
                    ),
                    z.imul(iv["t_len"], z.iadd(iv["t_len"], z.iimm(1))),
                ),
            ],
            "py_spec": lambda d: (
                6 * d["t_len"] * d["w_len"] - 3 * d["w_len"] * (d["w_len"] - 1) + d["t_len"] * (d["t_len"] + 1)
                if (1 <= d["w_len"] <= d["t_len"] <= 65536)
                else ERR_SENTINEL
            ),
            "mutation": ("flip sub->add in 6*T*W - 3*W*(W-1) (0x2b->0x03)", bytes.fromhex("482bca"), bytes.fromhex("4803ca")),
        },
        {
            "name": "rattle_lmoe_state_delta_mac",
            "args": [("acc", "rdi"), ("w", "rsi"), ("x", "rdx"), ("d", "rcx"), ("dx", "r8")],
            "bv_domain": lambda z, v: z.band([
                bv_in(z, v["acc"], -B58, B58),
                bv_in(z, v["w"], -B28, B28),
                bv_in(z, v["x"], -B28, B28),
                bv_in(z, v["d"], -B28, B28),
                bv_in(z, v["dx"], -B28, B28),
            ]),
            "bv_expr": lambda z, v: z.bvadd(z.bvadd(v["acc"], z.bvmul(v["w"], v["x"])), z.bvmul(v["d"], v["dx"])),
            "int_domain": lambda z, iv: z.band([
                r_in(z, iv["acc"], -B58, B58),
                r_in(z, iv["w"], -B28, B28),
                r_in(z, iv["x"], -B28, B28),
                r_in(z, iv["d"], -B28, B28),
                r_in(z, iv["dx"], -B28, B28),
            ]),
            "int_steps": lambda z, iv: [
                z.imul(iv["w"], iv["x"]),
                z.iadd(iv["acc"], z.imul(iv["w"], iv["x"])),
                z.imul(iv["d"], iv["dx"]),
                z.iadd(iv["acc"], z.imul(iv["w"], iv["x"]), z.imul(iv["d"], iv["dx"])),
            ],
            "py_spec": lambda d: (
                d["acc"] + d["w"] * d["x"] + d["d"] * d["dx"]
                if (-B58 <= d["acc"] <= B58 and all(-B28 <= d[k] <= B28 for k in ("w", "x", "d", "dx")))
                else ERR_SENTINEL
            ),
            "mutation": ("flip add->sub on +d*dx (0x03->0x2b)", bytes.fromhex("4803f9"), bytes.fromhex("482bf9")),
        },
    ]

    z3 = Z3()
    tv_results = []
    for sp in specs:
        name = sp["name"]
        info = resolve_export(data, segs, SO_PATH, name, syms[name])
        verify_scalar_adapter_abi(info["adapter_insns"], [r for _, r in sp["args"]])
        raw, blines = extract_leaf_bytes(data, segs, SO_PATH, info["callee_va"])

        v = {k: z3.var64(k) for k, _ in sp["args"]}
        init_regs = {r: v[k] for k, r in sp["args"]}
        lifted_rax = symbolic_execute_leaf(z3, raw, init_regs)
        spec_rax = z3.ite(sp["bv_domain"](z3, v), sp["bv_expr"](z3, v), z3.imm64(ERR_SENTINEL))
        bv_status, bv_ms, _ = z3.check_bv(z3.bnot(z3.eq(lifted_rax, spec_rax)))
        assert bv_status == "UNSAT", f"{name} BV TV failed: {bv_status}"

        iv = {k: z3.rvar(f"r_{k}") for k, _ in sp["args"]}
        oob_any = z3.bor([r_oob(z3, st) for st in sp["int_steps"](z3, iv)])
        nra_status, nra_ms = z3.check_nra(z3.band([sp["int_domain"](z3, iv), oob_any]))
        assert nra_status == "UNSAT", f"{name} NRA zero-overflow failed: {nra_status}"

        m_desc, old_b, new_b = sp["mutation"]
        assert raw.count(old_b) == 1, f"{name} mutation pattern {old_b.hex()} count={raw.count(old_b)}"
        mut_raw = raw.replace(old_b, new_b, 1)
        mut_rax = symbolic_execute_leaf(z3, mut_raw, init_regs)
        m_status, m_ms, cex = z3.check_bv(z3.bnot(z3.eq(mut_rax, spec_rax)), watch_vars=v)
        assert m_status == "SAT" and cex is not None, f"{name} mutation was not caught: {m_status}"

        tv_results.append({
            "export": name,
            "callee_va": hex(info["callee_va"]),
            "leaf_bytes": len(raw),
            "leaf_sha256": hashlib.sha256(raw).hexdigest(),
            "leaf_insns": len(blines),
            "adapter_abi_verified": True,
            "qf_bv_universal_status": bv_status,
            "qf_bv_ms": bv_ms,
            "qf_nra_no_overflow_status": nra_status,
            "qf_nra_ms": nra_ms,
            "mutation_control": {
                "description": m_desc,
                "status": m_status,
                "ms": m_ms,
                "counterexample_inputs": cex,
                "expected_spec_value": sp["py_spec"](cex),
            },
        })
        print(f"[Z3 TV PASS] {name:32s} | {len(raw):3d}B {len(blines):2d} insns | BV={bv_status} ({bv_ms:.1f}ms) | NRA={nra_status} ({nra_ms:.1f}ms) | mut={m_status} ({m_ms:.1f}ms)", flush=True)

    (OUT_DIR / "leaf_disassembly.txt").write_text("\n".join(disasm_dump) + "\n")
    receipt = {
        "schema": "rattle-x86-z3-translation-validation-v1",
        "z3_version": z3.version,
        "so_file": SO_PATH.name,
        "so_sha256": so_sha256,
        "exports_audited_non_constant_folded": all_exports_audit,
        "scalar_leaves_verified": len(tv_results),
        "all_qf_bv_unsat": all(r["qf_bv_universal_status"] == "UNSAT" for r in tv_results),
        "all_qf_nra_no_overflow_unsat": all(r["qf_nra_no_overflow_status"] == "UNSAT" for r in tv_results),
        "all_mutations_caught_sat": all(r["mutation_control"]["status"] == "SAT" for r in tv_results),
        "leaves": tv_results,
    }
    (OUT_DIR / "z3_x86_tv_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("ALL 4/4 SCALAR LEAVES Z3-PROVED (BV UNSAT + NRA UNSAT + 4/4 1-BYTE MUTATIONS SAT) + 6/6 EXPORTS AUDITED!")


if __name__ == "__main__":
    main()
