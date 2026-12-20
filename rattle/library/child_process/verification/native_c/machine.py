# SPDX-License-Identifier: Apache-2.0
"""Small, rejecting x86 decoder and symbolic C-bridge contract validator.

This is a trusted validator, not a proved general x86 interpreter. The accepted
instruction subset and external summaries are intentionally explicit.
"""
from dataclasses import dataclass
from pathlib import Path
from struct import unpack_from, iter_unpack
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "abi"))
from image import Image, require


REGS = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
SAVED = ("rbx", "rbp", "r12", "r13", "r14", "r15")
VOLATILE = tuple(r for r in REGS if r not in SAVED and r != "rsp")


def bv(value, width=64):
    return f"(_ bv{value % (1 << width)} {width})"


def extract(value, width, low=0):
    return f"((_ extract {low+width-1} {low}) {value})"


def zext(value, width):
    return value if width == 64 else f"((_ zero_extend {64-width}) {value})"


def eq(a, b):
    return f"(= {a} {b})"


def plus(a, offset):
    return f"(bvadd {a} {bv(offset)})"


def both(*args):
    return "true" if not args else "(and " + " ".join(args) + ")"


def either(*args):
    return "false" if not args else "(or " + " ".join(args) + ")"


def negate(x):
    return f"(not {x})"


def sign(value, width):
    return eq(extract(value, 1, width-1), "#b1")


class Imports:
    """Follow reviewed SysV PLT entries through actual JUMP_SLOT records."""

    def __init__(self, image):
        self.image = image
        self.resolved = {}
        names = image.names
        require(names.count(".plt") == names.count(".rela.plt") == 1,
                "unsupported PLT/relocation layout")
        self.plt = image.sections[names.index(".plt")]
        reloc_index = names.index(".rela.plt")
        section = image.sections[reloc_index]
        require(section[1] == 4 and section[2] & 2 and section[9] == 24,
                "unsupported PLT relocation section")
        dynamic_index = section[6]
        dynamic = image.sections[dynamic_index]
        require(dynamic[1] == 11 and dynamic[9] == 24,
                "PLT relocations do not reference dynamic symbols")
        require(0 <= dynamic[6] < len(image.sections), "invalid dynamic string table")
        string_section = image.sections[dynamic[6]]
        require(string_section[1] == 3, "invalid dynamic string-table section")
        for metadata in (section, dynamic, string_section):
            self.mapped(metadata[3], metadata[4], metadata[5])
        # The loader follows PT_DYNAMIC, not ELF section names. Bind each table
        # parsed below to the mapped dynamic tags the real loader consumes.
        header = unpack_from("<16sHHIQQQIHHHHHH", image.raw)
        programs = [unpack_from("<II6Q", image.raw, header[5]+header[9]*i)
                    for i in range(header[10])]
        dynamics = [p for p in programs if p[0] == 2]
        require(len(dynamics) == 1, "expected one PT_DYNAMIC segment")
        program = dynamics[0]
        self.mapped(program[3], program[2], program[5])
        require(program[5] % 16 == 0, "malformed PT_DYNAMIC size")
        self.dynamic_entries = {}
        terminated = False
        for offset in range(program[2], program[2]+program[5], 16):
            tag, value = unpack_from("<qQ", image.raw, offset)
            if tag == 0:
                terminated = True
                break
            if tag in (2, 5, 6, 10, 11, 20, 23):
                require(tag not in self.dynamic_entries, "duplicate loader table tag")
                self.dynamic_entries[tag] = (value, offset)
        require(terminated, "unterminated PT_DYNAMIC")
        expected = {2: section[5], 5: string_section[3], 6: dynamic[3],
                    10: string_section[5], 11: 24, 20: 7, 23: section[3]}
        require({tag: row[0] for tag, row in self.dynamic_entries.items()} == expected,
                "loader dynamic tables differ from checked PLT metadata")
        strings = image.data(dynamic[6])
        symbols = list(iter_unpack("<IBBHQQ", image.data(dynamic_index)))
        self.slots = {}
        for index, (offset, info, addend) in enumerate(iter_unpack("<QQq", image.data(reloc_index))):
            require(info & 0xffffffff == 7 and addend == 0, "expected JUMP_SLOT relocation")
            symbol = info >> 32
            require(symbol < len(symbols), "invalid dynamic symbol index")
            n, kind, _, shndx, _, _ = symbols[symbol]
            require(kind & 15 == 2 and shndx == 0 and n < len(strings),
                    "unexpected imported function symbol")
            end = strings.find(b"\0", n)
            require(end >= n, "unterminated import name")
            name = strings[n:end].decode("ascii")
            require(offset not in self.slots, "duplicate PLT slot")
            require(offset % 8 == 0 and any(
                p[1] == 6 and p[3] <= offset and offset+8 <= p[3]+p[6]
                for p in image.loads), "unmapped PLT slot")
            require(image.relocations.get(offset) == (info, addend),
                    "inconsistent allocated relocation")
            self.slots[offset] = (name, index, info)

    def mapped(self, address, offset, size):
        require(size > 0 and offset+size <= len(self.image.raw), "truncated loader metadata")
        hits = [p for p in self.image.loads
                if p[3] <= address and address+size <= p[3]+p[5]]
        require(len(hits) == 1 and hits[0][1] & 4 and
                hits[0][2]+address-hits[0][3] == offset,
                "loader metadata has an inconsistent file mapping")

    def resolve(self, address):
        require(address >= self.plt[3]+16 and (address-self.plt[3]) % 16 == 0,
                "unsupported PLT entry boundary")
        raw, _ = self.image.code(".plt", address, 16)
        require(raw[:2] == b"\xff\x25" and raw[6] == 0x68 and raw[11] == 0xe9,
                "unsupported PLT instruction sequence")
        slot = address + 6 + unpack_from("<i", raw, 2)[0]
        require(slot in self.slots, "PLT jump lacks a JUMP_SLOT record")
        name, index, info = self.slots[slot]
        require(unpack_from("<I", raw, 7)[0] == index,
                "wrong lazy-binding relocation index")
        require(address + 16 + unpack_from("<i", raw, 12)[0] == self.plt[3],
                "wrong lazy-binding resolver entry")
        self.resolved[address] = {"name": name, "plt_address": address,
                                  "slot": slot, "relocation_info": info}
        return name


@dataclass(frozen=True)
class Instruction:
    address: int
    size: int
    op: str
    args: tuple = ()


def decode(code, base):
    """Decode every byte, including padding; reject anything outside this subset."""
    decoded = {}
    pos = 0
    nops = (bytes.fromhex("660f1f840000000000"), bytes.fromhex("0f1f8000000000"),
            bytes.fromhex("0f1f00"), bytes.fromhex("6690"), b"\x90")
    while pos < len(code):
        b = code[pos:]
        op, args, length = None, (), 0
        def integer(at, size, signed=True):
            require(at+size <= len(b), "truncated x86 operand")
            return int.from_bytes(b[at:at+size], "little", signed=signed)
        if b.startswith(bytes.fromhex("f30f1efa")):
            op, length = "nop", 4
        elif any(b.startswith(n) for n in nops):
            length = next(len(n) for n in nops if b.startswith(n))
            op = "nop"
        elif b[:1] == b"\xc3":
            op, length = "ret", 1
        elif b[:1] in (b"\xe8", b"\xe9", b"\xeb"):
            width = 1 if b[0] == 0xeb else 4
            length = width+1
            op = "call" if b[0] == 0xe8 else "jump"
            args = (base+pos+length+integer(1, width),)
        elif b[0] in (0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
                      0x7c, 0x7d, 0x7e, 0x7f):
            op, length = "branch", 2
            args = (b[0], base+pos+2+integer(1, 1))
        elif b[0] in range(0x50, 0x60) or (b[0] == 0x41 and len(b) > 1 and b[1] in range(0x50, 0x60)):
            prefix = 1 if b[0] == 0x41 else 0
            byte = b[prefix]
            op, length = ("push" if byte < 0x58 else "pop"), prefix+1
            args = (REGS[(byte & 7)+(8 if prefix else 0)],)
        elif b.startswith(bytes.fromhex("64488b042528000000")):
            op, args, length = "tls_load", ("rax",), 9
        elif b.startswith(bytes.fromhex("64482b142528000000")):
            op, args, length = "tls_sub", ("rdx",), 9
        elif b.startswith((b"\x48\x83\xec", b"\x48\x83\xc4")):
            op, args, length = "arith", ("rsp", 64, "sub" if b[2] == 0xec else "add", integer(3, 1)), 4
        elif b.startswith(b"\x48\x89\x44\x24"):
            op, args, length = "store_stack", ("rax", 64, integer(4, 1)), 5
        elif b.startswith(b"\x48\x8b\x54\x24"):
            op, args, length = "load_stack", ("rdx", 64, integer(4, 1)), 5
        elif b.startswith(b"\x8b\x54\x24"):
            op, args, length = "load_stack", ("rdx", 32, integer(3, 1)), 4
        elif b.startswith(b"\x48\x8d\x6c\x24"):
            op, args, length = "lea_stack", ("rbp", integer(4, 1)), 5
        elif b.startswith((b"\x31\xc0", b"\x45\x31\xe4")):
            op, args, length = "zero", ("r12",) if b[0] == 0x45 else ("rax",), 3 if b[0] == 0x45 else 2
        elif b.startswith(b"\x85"):
            require(len(b) >= 2 and b[1] >> 6 == 3 and (b[1] >> 3 & 7) == (b[1] & 7),
                    "unsupported test operand")
            op, args, length = "test", (REGS[b[1] & 7], 32), 2
        elif b.startswith((b"\x41\x0f\x95\xc4", b"\x41\x0f\x94\xc4")):
            op, args, length = "set", ("r12", b[2]-0x20), 4
        elif b.startswith(b"\x44\x89"):
            require(len(b) >= 3 and b[2] >> 6 == 3, "unsupported register move")
            op, args, length = "move", (REGS[b[2] & 7], REGS[(b[2] >> 3 & 7)+8], 32), 3
        elif b.startswith(b"\x48\x89"):
            require(len(b) >= 3 and b[2] >> 6 == 3, "unsupported 64-bit move")
            op, args, length = "move", (REGS[b[2] & 7], REGS[b[2] >> 3 & 7], 64), 3
        elif b.startswith(b"\x89"):
            require(len(b) >= 2 and b[1] >> 6 == 3, "unsupported 32-bit move")
            op, args, length = "move", (REGS[b[1] & 7], REGS[b[1] >> 3 & 7], 32), 2
        elif b.startswith(b"\x83\xe0"):
            op, args, length = "and", ("rax", 32, integer(2, 1)), 3
        elif b.startswith((b"\x8d\x50", b"\x8d\x42")):
            dst, src = ("rdx", "rax") if b[1] == 0x50 else ("rax", "rdx")
            op, args, length = "lea32", (dst, src, integer(2, 1)), 3
        elif b.startswith(b"\x80\xfa"):
            op, args, length = "cmp", ("rdx", 8, integer(2, 1, False)), 3
        elif b.startswith(b"\x83\xf8"):
            op, args, length = "cmp", ("rax", 32, integer(2, 1)), 3
        elif b[:1] == b"\x05":
            op, args, length = "arith", ("rax", 32, "add", integer(1, 4)), 5
        elif b.startswith(b"\x8b\x00"):
            op, length = "errno_load", 2
        elif b.startswith(b"\xf7\xd8"):
            op, length = "neg", 2
        elif b.startswith(b"\x0f\xb6\xd6"):
            op, length = "high_byte", 3
        elif b[:1] == b"\xb8":
            op, args, length = "immediate", ("rax", 32, integer(1, 4)), 5
        else:
            raise ValueError(f"unsupported instruction at {base+pos:#x}: {b[:10].hex()}")
        require(length > 0 and pos+length <= len(code), "truncated instruction")
        decoded[base+pos] = Instruction(base+pos, length, op, args)
        pos += length
    for ins in decoded.values():
        if ins.op == "branch":
            require(ins.args[1] in decoded, "branch into undecoded bytes")
        if ins.op == "jump" and base <= ins.args[0] < base+len(code):
            require(ins.args[0] in decoded, "jump into undecoded bytes")
    return decoded


@dataclass
class State:
    registers: dict
    memory: str
    flags: dict
    guard: str = "true"
    wait_calls: int = 0
    close_calls: int = 0
    last_wait: tuple = None
    call_floor: str = None

    def copy(self):
        return State(self.registers.copy(), self.memory, self.flags.copy(), self.guard,
                     self.wait_calls, self.close_calls, self.last_wait, self.call_floor)


class Proof:
    def __init__(self, image, function, phase):
        self.image, self.function, self.phase = image, function, phase
        self.imports = Imports(image)
        self.address, self.code, self.offset = image.function(function, ".text")
        self.instructions = decode(self.code, self.address)
        self.lines, self.goals, self.ends = [], [], []
        self.reached = {}
        self.serial = 0
        self.inputs = {r: self.var("in_"+r) for r in REGS}
        self.mem0 = self.var("memory_entry", sort="(Array (_ BitVec 64) (_ BitVec 8))")
        self.tls = self.var("tls_canary")
        self.errptr = self.var("errno_pointer")
        self.pid, self.poll = extract(self.inputs["rdi"], 32), extract(self.inputs["rsi"], 32)
        self.rsp0 = self.inputs["rsp"]
        self.assume(eq(f"(bvand {self.rsp0} {bv(15)})", bv(8)))
        self.assume(f"(bvuge {self.rsp0} {bv(4096)})")
        self.assume(f"(bvult {self.rsp0} {bv((1 << 47)-512)})")
        self.assume(f"(bvuge {self.errptr} {bv(4096)})")
        self.assume(f"(bvult {self.errptr} {bv((1 << 47)-512)})")
        self.assume(eq(f"(bvand {self.errptr} {bv(3)})", bv(0)))
        self.assume(either(f"(bvule {plus(self.errptr, 4)} {plus(self.rsp0, -512)})",
                           f"(bvuge {self.errptr} {plus(self.rsp0, 8)})"))
        self.return_pc = self.read_memory(self.mem0, self.rsp0, 64)
        self.cutpoint = None
        if function == "rt_child_wait":
            calls = [i for i in self.instructions.values() if i.op == "call"
                     and self.imports.resolve(i.args[0]) == "waitpid"]
            require(len(calls) == 1, "expected one static waitpid call")
            targets = {i.args[1] for i in self.instructions.values() if i.op == "branch"
                       and i.args[1] < i.address and i.args[1] < calls[0].address}
            require(len(targets) == 1, "unsupported wait loop cutpoint")
            self.cutpoint = targets.pop()
            # Two reviewed stack layouts. The second starts with the invalid-PID
            # fast return guard and has no compiler-inserted TLS canary. Select
            # it from the complete fixed frame setup before consulting the
            # status-address instruction. A damaged canary cannot select it.
            plain_prefix = bytes.fromhex("85ff7e7441544531e4555389fb4883ec1085f6")
            self.plain_frame = (len(self.code) == 126 and
                                self.cutpoint == self.address + 28 and
                                self.code.startswith(plain_prefix))
            if self.plain_frame:
                require(not any(i.op in ("tls_load", "tls_sub", "store_stack")
                                for i in self.instructions.values()), "inconsistent plain frame")
                self.status_offset = -28
            else:
                self.status_offset = -36

    def var(self, name, width=64, sort=None):
        self.lines.append(f"(declare-const {name} {sort or f'(_ BitVec {width})'})")
        return name

    def fresh(self, label, width=64, sort=None):
        self.serial += 1
        return self.var(f"{label}_{self.serial}", width, sort)

    def let(self, value, width=64, sort=None):
        self.serial += 1
        name = f"value_{self.serial}"
        self.lines.append(f"(define-fun {name} () {sort or f'(_ BitVec {width})'} {value})")
        return name

    def assume(self, condition):
        self.lines.append(f"(assert {condition})")

    def goal(self, group, condition, state):
        self.goals.append((group, f"(=> {state.guard} {condition})"))

    def read_memory(self, memory, address, width):
        parts = [f"(select {memory} {plus(address, i)})" for i in reversed(range(width//8))]
        return self.let(parts[0] if len(parts) == 1 else "(concat " + " ".join(parts) + ")", width)

    def write_memory(self, state, address, value, width):
        memory = state.memory
        for i in range(width//8):
            memory = f"(store {memory} {plus(address, i)} {extract(value, 8, i*8)})"
        state.memory = self.let(memory, sort="(Array (_ BitVec 64) (_ BitVec 8))")

    def stack_access(self, state, address, width, write=False):
        # The caller's PC is readable but no instruction may overwrite it.
        bound = self.rsp0 if write else plus(self.rsp0, 8)
        self.goal("memory_access", both(
            f"(bvuge {address} {plus(self.rsp0, -512)})",
            f"(bvule {plus(address, width//8)} {bound})",
            f"(bvuge {plus(address, width//8)} {address})"), state)
        if state.call_floor is not None and not write:
            self.goal("memory_access", f"(bvuge {address} {state.call_floor})", state)

    def low(self, state, reg, width):
        return state.registers[reg] if width == 64 else extract(state.registers[reg], width)

    def put(self, state, reg, value, width):
        if width == 8:
            state.registers[reg] = self.let(f"(concat {extract(state.registers[reg], 56, 8)} {value})")
        else:
            state.registers[reg] = self.let(zext(value, width))

    def flags(self, state, value, width, carry="false", overflow="false"):
        state.flags = {"zf": eq(value, bv(0, width)), "sf": sign(value, width),
                       "cf": carry, "of": overflow}

    def arithmetic(self, state, x, y, width, op):
        result = self.let(f"(bv{op} {x} {y})", width)
        sx, sy, sr = sign(x, width), sign(y, width), sign(result, width)
        carry = f"(bvult {result} {x})" if op == "add" else f"(bvult {x} {y})"
        overflow = both(eq(sx, sy) if op == "add" else negate(eq(sx, sy)), negate(eq(sr, sx)))
        self.flags(state, result, width, carry, overflow)
        return result

    def condition(self, state, opcode):
        f = state.flags
        signed_less = negate(eq(f["sf"], f["of"]))
        return {0x72:f["cf"], 0x73:negate(f["cf"]), 0x74:f["zf"], 0x75:negate(f["zf"]),
                0x76:either(f["cf"], f["zf"]), 0x77:both(negate(f["cf"]), negate(f["zf"])),
                0x78:f["sf"], 0x79:negate(f["sf"]), 0x7c:signed_less, 0x7d:negate(signed_less),
                0x7e:either(f["zf"], signed_less),
                0x7f:both(negate(f["zf"]), negate(signed_less))}[opcode]

    def havoc(self, state):
        for reg in VOLATILE:
            state.registers[reg] = self.fresh("callee_"+reg)
        state.flags = {k:self.fresh("callee_"+k, sort="Bool") for k in ("zf", "sf", "cf", "of")}

    def foreign_memory(self, state, preserve_errno=False):
        # A callee may modify every byte outside the caller's live private frame.
        # Preserve only the bytes this local contract owns, not arbitrary globals
        # or dead callee-stack contents. errno_location also preserves errno.
        previous = state.memory
        memory = self.fresh("foreign_memory", sort="(Array (_ BitVec 64) (_ BitVec 8))")
        first = -40 if self.function == "rt_child_wait" else 0
        for offset in range(first, 8):
            address = plus(self.rsp0, offset)
            memory = f"(store {memory} {address} (select {previous} {address}))"
        if preserve_errno:
            for offset in range(4):
                address = plus(self.errptr, offset)
                memory = f"(store {memory} {address} (select {previous} {address}))"
        state.memory = self.let(memory, sort="(Array (_ BitVec 64) (_ BitVec 8))")

    def external(self, state, address, tail=False):
        name = self.imports.resolve(address)
        allowed = {"rt_child_wait": {"waitpid", "__errno_location", "__stack_chk_fail"},
                   "rt_child_release": {"close"}}[self.function]
        require(name in allowed, "unexpected foreign target: " + name)
        r = state.registers
        self.goal("call_alignment", eq(f"(bvand {r['rsp']} {bv(15)})", bv(8 if tail else 0)), state)
        if name == "__stack_chk_fail":
            self.goal("stack_canary", "false", state)
            self.ends.append((state.guard, "stack_failure"))
            return False
        if name == "waitpid":
            require(not tail and state.wait_calls == 0, "unexpected repeated/static wait call")
            actual_pid, actual_options = extract(r["rdi"], 32), extract(r["rdx"], 32)
            self.goal("foreign_arguments", eq(actual_pid, self.pid), state)
            self.goal("foreign_arguments", eq(extract(r["rdx"], 32),
                f"(ite {eq(self.poll, bv(0,32))} {bv(0,32)} {bv(1,32)})"), state)
            self.goal("foreign_arguments", eq(r["rsi"], plus(self.rsp0, self.status_offset)), state)
            self.goal("foreign_frame", eq(r["rsp"], plus(self.rsp0, -40)), state)
            self.stack_access(state, r["rsi"], 32, write=True)
            ret = self.fresh("wait_result", 32)
            status = self.fresh("wait_status", 32)
            err = self.fresh("wait_errno", 32)
            valid = both(f"(bvsgt {actual_pid} {bv(0,32)})",
                         either(eq(actual_options,bv(0,32)),eq(actual_options,bv(1,32))))
            self.goal("foreign_arguments", valid, state)
            contract = both(f"(=> {valid} " + either(eq(ret, bv(-1,32)), eq(ret, actual_pid),
                both(eq(ret,bv(0,32)), negate(eq(actual_options,bv(0,32))))) + ")",
                f"(=> {eq(ret,bv(-1,32))} (and (bvuge {err} {bv(1,32)}) (bvule {err} {bv(4095,32)})))")
            self.assume(f"(=> {state.guard} {contract})")
            self.foreign_memory(state)
            previous = state.memory
            self.write_memory(state, r["rsi"], status, 32)
            written = state.memory
            state.memory = self.let(f"(ite (bvsgt {ret} {bv(0,32)}) {written} {previous})",
                                    sort="(Array (_ BitVec 64) (_ BitVec 8))")
            previous = state.memory
            self.write_memory(state, self.errptr, err, 32)
            written = state.memory
            state.memory = self.let(f"(ite {eq(ret,bv(-1,32))} {written} {previous})",
                                    sort="(Array (_ BitVec 64) (_ BitVec 8))")
            state.wait_calls += 1
            state.last_wait = (ret, status, err)
            state.call_floor = r["rsp"]
            self.havoc(state)
            state.registers["rax"] = self.let(f"(concat {self.fresh('return_high',32)} {ret})")
        elif name == "__errno_location":
            require(not tail and state.last_wait is not None, "unexpected errno access")
            self.goal("foreign_frame", eq(r["rsp"], plus(self.rsp0, -40)), state)
            state.call_floor = r["rsp"]
            self.foreign_memory(state, preserve_errno=True)
            self.havoc(state)
            state.registers["rax"] = self.errptr
        elif name == "close":
            require(tail, "unsupported non-tail close")
            self.goal("release_arguments", eq(extract(r["rdi"], 32), self.pid), state)
            self.goal("foreign_frame", eq(r["rsp"], self.rsp0), state)
            state.close_calls += 1
            self.foreign_memory(state)
            self.havoc(state)
            self.finish(state)
            return False
        return True

    def invariant(self, state):
        r = state.registers
        clauses = [f"(bvsgt {self.pid} {bv(0,32)})",
                   eq(r["rsp"], plus(self.rsp0,-40)), eq(r["rbp"],plus(self.rsp0,self.status_offset)),
                   eq(r["rbx"],zext(self.pid,32)),
                   eq(r["r12"],f"(ite {eq(self.poll,bv(0,32))} {bv(0)} {bv(1)})")]
        for reg, off in (("r12",-8),("rbp",-16),("rbx",-24)):
            clauses.append(eq(self.read_memory(state.memory,plus(self.rsp0,off),64),self.inputs[reg]))
        if self.plain_frame:
            # All twelve bytes between RSP and the four-byte wait slot are
            # unconstrained at entry and must stay intact across each retry.
            for off, bits in ((-40, 64), (-32, 32)):
                slot = plus(self.rsp0,off)
                clauses.append(eq(self.read_memory(state.memory,slot,bits),
                                  self.read_memory(self.mem0,slot,bits)))
        else:
            clauses.append(eq(self.read_memory(state.memory,plus(self.rsp0,-32),64),self.tls))
        clauses.append(eq(self.read_memory(state.memory,self.rsp0,64),self.return_pc))
        clauses.extend(eq(r[reg], self.inputs[reg]) for reg in ("r13","r14","r15"))
        return both(*clauses)

    def retry(self, state):
        require(state.last_wait is not None and state.wait_calls == 1, "backedge without one wait")
        ret, status, err = state.last_wait
        expected = either(both(eq(ret,bv(-1,32)),eq(err,bv(4,32))),
                          both(f"(bvsgt {ret} {bv(0,32)})",eq(f"(bvand {status} {bv(127,32)})",bv(127,32))))
        self.goal("retry_contract", expected, state)
        self.goal("loop_invariant", self.invariant(state), state)
        self.ends.append((state.guard,"retry"))

    def finish(self, state):
        r = state.registers
        self.stack_access(state,r["rsp"],64)
        pc = self.read_memory(state.memory,r["rsp"],64)
        r["rsp"] = self.let(plus(r["rsp"],8))
        self.goal("return_abi",eq(pc,self.return_pc),state)
        self.goal("return_abi",eq(r["rsp"],plus(self.rsp0,8)),state)
        for reg in SAVED:
            self.goal("return_abi",eq(r[reg],self.inputs[reg]),state)
        result = extract(r["rax"],32)
        if self.function == "rt_child_release":
            expected = f"(ite (bvsge {self.pid} {bv(0,32)}) {bv(1,32)} {bv(0,32)})"
            self.goal("release_dispatch",eq(bv(state.close_calls,32),expected),state)
        elif self.phase == "entry":
            require(state.wait_calls == 0,"entry check must stop before first wait")
            self.goal("return_contract",both(f"(bvsle {self.pid} {bv(0,32)})",eq(result,bv(-22,32))),state)
        else:
            require(state.last_wait is not None and state.wait_calls == 1,"return without one wait")
            ret,status,err = state.last_wait
            low = f"(bvand {status} {bv(127,32)})"
            exitcode = zext(extract(status,8,8),8)
            exitcode32 = extract(exitcode,32)
            relation = either(
                both(eq(ret,bv(0,32)),eq(result,bv(0,32))),
                both(eq(ret,bv(-1,32)),negate(eq(err,bv(4,32))),eq(result,f"(bvneg {err})")),
                both(f"(bvsgt {ret} {bv(0,32)})",eq(low,bv(0,32)),eq(result,f"(bvadd {exitcode32} {bv(1,32)})")),
                both(f"(bvsgt {ret} {bv(0,32)})",f"(bvuge {low} {bv(1,32)})",f"(bvule {low} {bv(126,32)})",
                     eq(result,f"(bvadd {low} {bv(256,32)})")))
            self.goal("return_contract",relation,state)
        self.ends.append((state.guard,"return"))

    def execute(self, pc, state, visited=(), from_cutpoint=False):
        while True:
            if pc == self.cutpoint and (visited or not from_cutpoint):
                if self.phase == "entry":
                    self.goal("loop_invariant",self.invariant(state),state)
                    self.ends.append((state.guard,"enter_loop"))
                else:
                    self.retry(state)
                return
            require(pc not in visited, "cycle not covered by the loop cutpoint")
            require(pc in self.instructions, "execution outside decoded function")
            require(len(visited) < 128 and len(self.ends) < 40, "unsupported control-flow complexity")
            visited = (*visited,pc)
            ins = self.instructions[pc]
            self.reached.setdefault(pc, []).append(state.guard)
            op,args = ins.op,ins.args
            r = state.registers
            next_pc = pc+ins.size
            if op == "branch":
                cond = self.condition(state,args[0])
                branch = state.copy()
                branch.guard = both(state.guard,cond)
                self.execute(args[1],branch,visited)
                state.guard = both(state.guard,negate(cond))
            elif op == "jump":
                if args[0] not in self.instructions:
                    self.external(state,args[0],tail=True)
                    return
                pc = args[0]
                continue
            elif op == "call":
                if not self.external(state,args[0]):
                    return
            elif op == "ret":
                self.finish(state)
                return
            elif op == "push":
                pushed = r[args[0]]
                r["rsp"] = self.let(plus(r["rsp"],-8))
                self.stack_access(state,r["rsp"],64,True)
                self.write_memory(state,r["rsp"],pushed,64)
            elif op == "pop":
                self.stack_access(state,r["rsp"],64)
                popped = self.read_memory(state.memory,r["rsp"],64)
                r["rsp"] = self.let(plus(r["rsp"],8))
                r[args[0]] = popped
            elif op == "tls_load":
                r[args[0]] = self.tls
            elif op == "tls_sub":
                r[args[0]] = self.arithmetic(state,r[args[0]],self.tls,64,"sub")
            elif op == "store_stack":
                reg,width,offset = args
                address = self.let(plus(r["rsp"],offset))
                self.stack_access(state,address,width,True)
                self.write_memory(state,address,self.low(state,reg,width),width)
            elif op == "load_stack":
                reg,width,offset = args
                address = self.let(plus(r["rsp"],offset))
                self.stack_access(state,address,width)
                self.put(state,reg,self.read_memory(state.memory,address,width),width)
            elif op == "lea_stack":
                r[args[0]] = self.let(plus(r["rsp"],args[1]))
            elif op == "lea32":
                dst,src,offset = args
                self.put(state,dst,extract(plus(r[src],offset),32),32)
            elif op == "move":
                dst,src,width = args
                self.put(state,dst,self.low(state,src,width),width)
            elif op == "immediate":
                reg,width,value = args
                self.put(state,reg,bv(value,width),width)
            elif op == "zero":
                self.put(state,args[0],bv(0,32),32)
                self.flags(state,bv(0,32),32)
            elif op == "test":
                self.flags(state,self.low(state,*args),args[1])
            elif op == "and":
                reg,width,value = args
                result = self.let(f"(bvand {self.low(state,reg,width)} {bv(value,width)})",width)
                self.put(state,reg,result,width)
                self.flags(state,result,width)
            elif op == "set":
                self.put(state,args[0],f"(ite {self.condition(state,args[1])} {bv(1,8)} {bv(0,8)})",8)
            elif op == "cmp":
                reg,width,value = args
                self.arithmetic(state,self.low(state,reg,width),bv(value,width),width,"sub")
            elif op == "arith":
                reg,width,kind,value = args
                self.put(state,reg,self.arithmetic(state,self.low(state,reg,width),bv(value,width),width,kind),width)
            elif op == "neg":
                self.put(state,"rax",self.arithmetic(state,bv(0,32),self.low(state,"rax",32),32,"sub"),32)
            elif op == "high_byte":
                self.put(state,"rdx",zext(extract(r["rdx"],8,8),8),64)
            elif op == "errno_load":
                self.goal("errno_pointer",eq(r["rax"],self.errptr),state)
                self.put(state,"rax",self.read_memory(state.memory,r["rax"],32),32)
            elif op != "nop":
                raise ValueError("missing symbolic semantics for " + op)
            pc = next_pc

    def build(self):
        state = State(self.inputs.copy(),self.mem0,
                      {k:self.fresh("initial_"+k,sort="Bool") for k in ("zf","sf","cf","of")})
        if self.phase == "iteration":
            self.assume(f"(bvsgt {self.pid} {bv(0,32)})")
            r = state.registers
            for reg in VOLATILE:
                r[reg] = self.fresh("loop_"+reg)
            r["rsp"],r["rbp"],r["rbx"] = plus(self.rsp0,-40),plus(self.rsp0,self.status_offset),zext(self.pid,32)
            r["r12"] = f"(ite {eq(self.poll,bv(0,32))} {bv(0)} {bv(1)})"
            for reg,off in (("r12",-8),("rbp",-16),("rbx",-24)):
                self.write_memory(state,plus(self.rsp0,off),self.inputs[reg],64)
            if not self.plain_frame:
                self.write_memory(state,plus(self.rsp0,-32),self.tls,64)
            self.execute(self.cutpoint,state,from_cutpoint=True)
        else:
            self.execute(self.address,state)
        self.goals.append(("path_coverage",either(*(g for g,_ in self.ends))))
        require(self.goals and self.ends,"empty proof")
        return self

    def query(self, group=None):
        goals = [condition for label,condition in self.goals if group is None or label == group]
        require(goals,"missing selected obligation group")
        return "\n".join(["(set-logic QF_AUFBV)",*self.lines,"(check-sat)",
                          "(assert (not " + both(*goals) + "))","(check-sat)"])+"\n"

    def reachability_query(self):
        commands = ["(set-logic QF_AUFBV)", *self.lines]
        for address in sorted(self.reached):
            commands.extend(["(push 1)", "(assert " + either(*self.reached[address]) + ")",
                             "(check-sat)", "(pop 1)"])
        return "\n".join(commands)+"\n"
