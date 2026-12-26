# SPDX-License-Identifier: Apache-2.0
"""Symbolically evaluate the register-only forms that occur in the 14 integer leaves."""
from ctypes import CDLL, c_char_p, c_void_p
from ctypes.util import find_library


def word(x):
    return f"#x{x % (1 << 64):016x}"


def select(test, yes, no):
    return f"(ite {test} {yes} {no})"


def condition(compare, code):
    x, y = compare
    op = {2: "bvult", 3: "bvuge", 4: "=", 6: "bvule", 7: "bvugt"}[code]
    return f"({op} {x} {y})"


def execute(code, arity):
    # ModR/M codes for rdi, rsi, rdx, rcx. Unknown registers are deliberately absent.
    state = dict(zip((7, 6, 2, 1), "abcd"[:arity]))
    starts = {}
    returns = 0

    def visit(pc, regs, flags, path):
        nonlocal returns
        if pc in path or not 0 <= pc < len(code):
            raise ValueError("cycle or body escape")
        path = path | {pc}
        regs = dict(regs)
        b = code[pc:]
        op = b[0]

        def advance(n):
            if pc + n > len(code):
                raise ValueError("truncated")
            starts[pc] = n
            return pc + n

        def imm(start, n):
            return int.from_bytes(b[start:start + n], "little", signed=True)

        if op == 0xc3:
            advance(1)
            returns += 1
            return regs[0]
        if op in (0x76, 0x77, 0xeb):
            after = advance(2)
            jump = visit(after + imm(1, 1), regs, flags, path)
            if op == 0xeb:
                return jump
            return select(condition(flags, op & 15), jump, visit(after, regs, flags, path))
        if op in (0xb8, 0xb9):  # mov eax/ecx, imm32 zero extends
            regs[op - 0xb8] = word(imm(1, 4) & 0xffffffff)
            n = 5
        elif b[:3] in (b"\x0f\x93\xc0", b"\x0f\x97\xc0"):  # setae/seta al
            low = select(condition(flags, b[1] & 15), "#x01", "#x00")
            regs[0] = f"(concat ((_ extract 63 8) {regs[0]}) {low})"
            n = 3
        elif b[:2] == b"\x2b\xfe":  # sub edi,esi, zero extend result
            regs[7] = f"((_ zero_extend 32) ((_ extract 31 0) (bvsub {regs[7]} {regs[6]})))"
            flags = None
            n = 2
        elif b[:3] in (b"\x48\x8d\x4f", b"\x48\x8d\x47"):
            regs[(b[2] >> 3) & 7] = f"(bvadd {regs[7]} {word(imm(3, 1))})"
            n = 4
        elif b[:4] == b"\x48\x8d\x04\x37":
            regs[0] = f"(bvadd {regs[7]} {regs[6]})"
            n = 4
        elif op == 0x48:
            two = b[1] == 0x0f
            kind = b[2] if two else b[1]
            mod = b[3] if two else b[2]
            dst, src = (mod >> 3) & 7, mod & 7
            if mod < 192 or src not in (0, 1, 2, 6, 7):
                raise ValueError("unsupported addressing")
            n = 4 if two else 3
            if two and kind == 0xaf:
                regs[dst] = f"(bvmul {regs[dst]} {regs[src]})"
                flags = None
            elif two and kind in (0x42, 0x44, 0x46):
                regs[dst] = select(condition(flags, kind & 15), regs[src], regs[dst])
            elif not two and kind == 0xc7 and dst == 0:
                regs[src] = word(imm(3, 4))
                n += 4
            elif not two and kind in (0x81, 0x83) and dst == 7:
                n += 4 if kind == 0x81 else 1
                flags = (regs[src], word(imm(3, n - 3)))
            elif not two and kind == 0x8b:
                regs[dst] = regs[src]
            elif not two and kind == 0x3b:
                flags = (regs[dst], regs[src])
            elif not two and kind in (0x03, 0x2b):
                # sub sets CF and ZF as a compare of the unmodified operands.
                flags = (regs[dst], regs[src]) if kind == 0x2b else None
                operator = "bvadd" if kind == 0x03 else "bvsub"
                regs[dst] = f"({operator} {regs[dst]} {regs[src]})"
            else:
                raise ValueError(f"unsupported REX.W instruction at {pc}")
        else:
            raise ValueError(f"unsupported opcode at {pc}")
        return visit(advance(n), regs, flags, path)

    expr = visit(0, state, None, set())
    covered = sorted(i for p, size in starts.items() for i in range(p, p + size))
    if covered != list(range(len(code))):
        raise ValueError("overlapping or uncovered bytes")
    return expr, len(starts), returns


def solve(text):
    lib = CDLL(find_library("z3"))

    def call(name, result, params, *values):
        f = getattr(lib, "Z3_" + name)
        f.argtypes, f.restype = params, result
        return f(*values)

    ptr, string = c_void_p, c_char_p
    cfg = call("mk_config", ptr, [])
    ctx = call("mk_context", ptr, [ptr], cfg)
    call("del_config", None, [ptr], cfg)
    try:
        verdict = call("eval_smtlib2_string", string, [ptr, string], ctx, text.encode())
        version = call("get_full_version", string, [])
        return verdict.decode().strip(), version.decode()
    finally:
        call("del_context", None, [ptr], ctx)
