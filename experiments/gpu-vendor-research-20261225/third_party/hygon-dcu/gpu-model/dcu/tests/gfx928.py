# Read a kernel written in the assembly of gfx928, as the tools of DTK print it, into the instructions of the model
# (`Dcu.Insn.Insn`). What it takes is what the model has; anything else it refuses by name, with the line, so that a
# listing it reads is one the model can run. `asmcheck.py` reads the listings beside it (`../asm`) with this and holds
# the code of `Dcu/Examples/Code.antt` to what this makes of them.
#
# The listing is what `clang -S` and the disassembler of DTK write for gfx928: a mnemonic, with `_e32` or `_e64` where
# the instruction has the two forms; operands apart by commas; `v[n:m]` and `s[n:m]` for pairs; `vcc` and `exec` for
# the two special registers; `off` where a global access has no scalar base and `offset:N` for its offset; a label by
# its name; a branch to a label, or to the count of words it goes from the next instruction. Comments start with `;`,
# `//` or `#`, and so does a note set after an instruction behind `←`. The directives of a code object (`.text`,
# `.p2align`, `.amdhsa_kernel`, ...) are passed over, `.set NAME, N` names a constant, and the instructions are the
# kernel's from its first label. `s_movk_i32` is read as the `s_mov_b32` of a word that it is, and a mnemonic that
# stands for a model instruction with its operands apart (`v_lshrrev_b32`, `s_andn2_b32`) is turned on the way.
#
# Two things stand for what is not one instruction, and are marked as such:
#   .fence workgroup | system   the instructions a compiler writes for a fence, which `s-fence` keeps together
#   {...}                        an expression of AnTT where a constant goes, for a kernel that takes its places as
#                                parameters
#
# Usage: python -I -B gfx928.py <listing>...       prints the instructions of each listing as a list of AnTT
#        python -I -B gfx928.py --census <file>...  of the instruction lines of the files: how many this takes, and
#                                                  what it refuses, by family and by mnemonic, most first
#                                                  (`corpus.py` writes such a file from a folder of records)
import collections
import os
import re
import sys

WORD = 2 ** 32


class Refused(Exception):
    # A line that the model has no instruction for: its text, its number, and why.
    def __init__(self, where, line, why):
        super().__init__("%d: %s: %s" % (where, line, why))
        self.where, self.line, self.why = where, line, why


NUMBER = re.compile(r"^-?(?:0[xX][0-9a-fA-F]+|[0-9]+)$")
MNEMONIC = re.compile(r"^[a-z][a-z0-9_]*$")
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
LABEL = re.compile(r"^\.?[A-Za-z_$][A-Za-z0-9_.$]*$")
VREG = re.compile(r"^v(\d+)$")
SREG = re.compile(r"^s(\d+)$")
VPAIR = re.compile(r"^v\[(\d+):(\d+)\]$")
SPAIR = re.compile(r"^s\[(\d+):(\d+)\]$")
FORM = re.compile(r"^(.*)_(e32|e64)$")
# Directives that could hold instructions of their own are refused; the others are passed over.
DIRECTIVES_NOT_PASSED = (".macro", ".include", ".irp", ".irpc", ".rept", ".altmacro")

# The arithmetic of a scalar instruction on bits, which sets `scc` to whether its result is 0, by mnemonic: the `SOp` of
# the model, and whether the operands change places on the way. `s_andn2_b32 a, b` is `a & ~b`, and the model's
# `andn a b` is `~a & b`. In the text the `SOp` has `s-` in front (`s-lshr`), which is how `Dcu/Examples/Code.antt`
# names it apart from the `Op`. `s_mul_i32` says nothing in `scc` and is an instruction of its own in the model.
SALU = {
    "s_and_b32": ("and", False), "s_or_b32": ("or", False), "s_xor_b32": ("xor", False),
    "s_andn2_b32": ("andn", True), "s_lshl_b32": ("lshl", False), "s_lshr_b32": ("lshr", False),
    "s_ashr_i32": ("ashr", False),
}
# The arithmetic of a vector instruction, by mnemonic: the `Op` of the model, and whether the operands change places.
VALU = {
    "v_add_u32": ("add", False), "v_sub_u32": ("sub", False), "v_subrev_u32": ("sub", True),
    "v_mul_lo_u32": ("mul", False), "v_min_u32": ("min", False), "v_max_u32": ("max", False),
    "v_and_b32": ("and", False), "v_or_b32": ("or", False), "v_xor_b32": ("xor", False),
    "v_andn2_b32": ("andn", True), "v_andn1_b32": ("andn", False),
    "v_lshlrev_b32": ("lshl", True), "v_lshrrev_b32": ("lshr", True), "v_ashrrev_i32": ("ashr", True),
}
# A compare, by the part of its mnemonic after `s_cmp_`, `v_cmp_` or `v_cmpx_`: the `Cmp` of the model. `lg` is less
# or greater, which is not equal. `i32` compares are the signed ones where the model has them; it has no `u64`.
CMP_U = {"eq": "eq", "lg": "neq", "lt": "lt", "le": "le", "gt": "gt", "ge": "ge"}
CMP_I = {"eq": "eq", "lg": "neq", "lt": "slt", "le": "sle", "gt": "sgt", "ge": "sge"}
SCOND = {"scc0": "scc0", "scc1": "scc1", "vccz": "vccz", "vccnz": "vccnz", "execz": "execz", "execnz": "execnz"}
# An atomic, by the part of its mnemonic after `global_atomic_` or `ds_`: the `Atom` of the model as `Code` names it.
ATOM = {"add": "atom-add", "sub": "atom-sub", "min": "atom-min", "max": "atom-max", "and": "atom-and", "or": "atom-or",
        "xor": "atom-xor", "swap": "atom-swap"}
NOT_IN_MODEL = "not an instruction of the model"


def clean(line):
    # A line without its comment and without the blanks at its ends. A note that a record set after an instruction,
    # behind an arrow, is a comment too.
    for mark in (";", "//", "#", "←"):
        i = line.find(mark)
        if i >= 0:
            line = line[:i]
    return line.strip()


def number(tok, consts):
    # The number a constant names: a numeral, or a name that `.set` gave one. A negative numeral is the word that
    # the instruction takes for it, in two's complement.
    if tok in consts:
        return consts[tok]
    if NUMBER.match(tok):
        return int(tok, 0) % WORD
    raise Refused(0, tok, "not a number")


def constant(tok, consts):
    # A constant as the model's `Src`: 0 and 1 are its inline constants.
    if tok.startswith("{") and tok.endswith("}"):
        expr = tok[1:-1].strip()
        return "(k %s)" % expr if NAME.match(expr) else "(k (%s))" % expr
    n = number(tok, consts)
    if n == 0:
        return "zero"
    if n == 1:
        return "one"
    if 0 < n < WORD:
        return "(k %d)" % n
    raise Refused(0, tok, "a constant past a word")


def ssrc(tok, consts):
    if SREG.match(tok):
        return "(sreg %d)" % int(tok[1:])
    return constant(tok, consts)


def vsrc(tok, consts):
    # An operand of a vector instruction: a register of each lane, or what every lane takes alike.
    if VREG.match(tok):
        return "(vreg %d)" % int(tok[1:])
    return "(same %s)" % ssrc(tok, consts)


def sdst(tok):
    if SREG.match(tok):
        return "(sgpr %d)" % int(tok[1:])
    raise Refused(0, tok, "not a scalar register")


def sreg(tok):
    if SREG.match(tok):
        return int(tok[1:])
    raise Refused(0, tok, "not a scalar register")


def vreg(tok):
    if VREG.match(tok):
        return int(tok[1:])
    raise Refused(0, tok, "not a vector register")


def spair(tok):
    m = SPAIR.match(tok)
    if not m or int(m.group(2)) != int(m.group(1)) + 1:
        raise Refused(0, tok, "not a pair of scalar registers")
    return int(m.group(1))


def vpair(tok):
    m = VPAIR.match(tok)
    if not m or int(m.group(2)) != int(m.group(1)) + 1:
        raise Refused(0, tok, "not a pair of vector registers")
    return int(m.group(1))


def s64(tok):
    # A 64-bit source: VCC, EXEC, or a pair of scalar registers. The model has no 64-bit constant.
    if tok == "vcc":
        return "vcc-of"
    if tok == "exec":
        return "exec-of"
    return "(spair %d)" % spair(tok)


def operands(tail):
    # The operands of an instruction line: apart by commas or blanks. A `{...}` is one operand, blanks or no.
    held, parts = [], []
    while "{" in tail:
        i, j = tail.index("{"), tail.index("}")
        held.append(tail[i:j + 1])
        tail = tail[:i] + "\x00%d\x00" % (len(held) - 1) + tail[j + 1:]
    for tok in tail.replace(",", " ").split():
        m = re.match(r"^\x00(\d+)\x00$", tok)
        parts.append(held[int(m.group(1))] if m else tok)
    return parts


def need(tokens, k, line):
    if len(tokens) != k:
        raise Refused(0, line, "%d operands, where the model's instruction takes %d" % (len(tokens), k))


def compare(c, t, line):
    # The `Cmp` for the compare `c` on words of the kind `t`, where the model has it.
    if t == "u32" and c in CMP_U:
        return CMP_U[c]
    if t == "i32" and c in CMP_I:
        return CMP_I[c]
    raise Refused(0, line, "a compare the model does not have")


class Reader:
    # One listing: its labels, its constants, and the instructions so far. While `first` holds, a branch to a label
    # that is not met yet goes nowhere: the listing is read once for its labels before it is read for its terms.
    def __init__(self):
        self.labels, self.consts, self.terms, self.first = {}, {}, [], False

    def place(self, tok, index, line):
        # Where a branch goes: to a label of the listing, or by a count of words from the next instruction.
        if NUMBER.match(tok):
            n = int(tok, 0)
            if n >= 2 ** 15:
                n -= 2 ** 16
            at = index + 1 + n
        elif tok in self.labels:
            at = self.labels[tok]
        elif self.first:
            return 0
        else:
            raise Refused(0, line, "no label of that name")
        if at < 0:
            raise Refused(0, line, "a branch out of the listing")
        return at

    def term(self, mnem, tokens, line, index):
        # The instruction as the text of an `Insn`; `index` is its place in the listing.
        if mnem in ("s_add_u32", "s_addc_u32", "s_mul_i32"):
            need(tokens, 3, line)
            return "%s %s %s %s" % (mnem.replace("_", "-"), sdst(tokens[0]), ssrc(tokens[1], self.consts),
                                    ssrc(tokens[2], self.consts))
        if mnem == "s_mov_b32":
            need(tokens, 2, line)
            return "s-mov-b32 %s %s" % (sdst(tokens[0]), ssrc(tokens[1], self.consts))
        if mnem == "s_movk_i32":
            # `D = signext(SIMM16)`: a constant of 16 bits, sign-extended to a word, which is a `s_mov_b32` of a word.
            need(tokens, 2, line)
            n = number(tokens[1], self.consts)
            if n >= 2 ** 31:
                n -= WORD
            if not -2 ** 15 <= n < 2 ** 16:
                raise Refused(0, line, "not a constant of 16 bits")
            return "s-mov-b32 %s %s" % (sdst(tokens[0]), constant(str(n % WORD), self.consts))
        if mnem == "s_mov_b64":
            need(tokens, 2, line)
            d = {"vcc": "vcc-to", "exec": "exec-to"}.get(tokens[0])
            if d is None:
                d = "(dpair %d)" % spair(tokens[0])
            return "s-mov-b64 %s %s" % (d, s64(tokens[1]))
        if mnem in SALU:
            need(tokens, 3, line)
            op, swap = SALU[mnem]
            a, b = (tokens[2], tokens[1]) if swap else (tokens[1], tokens[2])
            return "s-alu s-%s %s %s %s" % (op, sdst(tokens[0]), ssrc(a, self.consts), ssrc(b, self.consts))
        if mnem.startswith("s_cmp_"):
            c, _, t = mnem[6:].partition("_")
            need(tokens, 2, line)
            return "s-cmp %s %s %s" % (compare(c, t, line), ssrc(tokens[0], self.consts), ssrc(tokens[1], self.consts))
        if mnem == "s_and_saveexec_b64":
            need(tokens, 2, line)
            d = sreg(tokens[0]) if SREG.match(tokens[0]) else spair(tokens[0])
            return "s-and-saveexec-b64 %d %s" % (d, s64(tokens[1]))
        if mnem == "s_branch":
            need(tokens, 1, line)
            return "s-branch %d" % self.place(tokens[0], index, line)
        if mnem.startswith("s_cbranch_"):
            need(tokens, 1, line)
            if mnem[10:] not in SCOND:
                raise Refused(0, line, "a branch the model does not have")
            return "s-cbranch %s %d" % (SCOND[mnem[10:]], self.place(tokens[0], index, line))
        if mnem == "s_waitcnt":
            return "s-waitcnt"
        if mnem == "s_barrier":
            need(tokens, 0, line)
            return "s-barrier"
        if mnem == "s_nop":
            if len(tokens) > 1:
                raise Refused(0, line, "one operand at most")
            return "s-nop"
        if mnem == "s_endpgm":
            need(tokens, 0, line)
            return "s-endpgm"
        if mnem == "s_load_dwordx2":
            need(tokens, 3, line)
            off = number(tokens[2], self.consts)
            if not 0 <= off < WORD:
                raise Refused(0, line, "an offset past a word")
            return "s-load-dwordx2 %d %d %d" % (spair(tokens[0]), spair(tokens[1]), off)
        if mnem in VALU:
            need(tokens, 3, line)
            op, swap = VALU[mnem]
            a, b = (tokens[2], tokens[1]) if swap else (tokens[1], tokens[2])
            return "v-alu %s %d %s %s" % (op, vreg(tokens[0]), vsrc(a, self.consts), vsrc(b, self.consts))
        if mnem in ("v_add_co_u32", "v_addc_co_u32"):
            need(tokens, 4 if mnem == "v_add_co_u32" else 5, line)
            if tokens[1] != "vcc" or (len(tokens) == 5 and tokens[4] != "vcc"):
                raise Refused(0, line, "the carry goes to or comes from another register than VCC")
            name = "v-add-co-u32" if mnem == "v_add_co_u32" else "v-addc-co-u32"
            return "%s %d %s %s" % (name, vreg(tokens[0]), vsrc(tokens[2], self.consts), vsrc(tokens[3], self.consts))
        if mnem == "v_mov_b32":
            need(tokens, 2, line)
            return "v-mov-b32 %d %s" % (vreg(tokens[0]), vsrc(tokens[1], self.consts))
        if mnem.startswith("v_cmp_") or mnem.startswith("v_cmpx_"):
            x = mnem.startswith("v_cmpx_")
            c, _, t = mnem[7 if x else 6:].partition("_")
            need(tokens, 3, line)
            if tokens[0] != "vcc":
                raise Refused(0, line, "the result goes to another register than VCC")
            return "v-cmp %s %s %s %s" % ("true" if x else "false", compare(c, t, line), vsrc(tokens[1], self.consts),
                                          vsrc(tokens[2], self.consts))
        if mnem == "v_cndmask_b32":
            need(tokens, 4, line)
            if tokens[3] != "vcc":
                raise Refused(0, line, "the mask comes from another register than VCC")
            return "v-cndmask-b32 %d %s %s" % (vreg(tokens[0]), vsrc(tokens[1], self.consts),
                                               vsrc(tokens[2], self.consts))
        if mnem == "v_readfirstlane_b32":
            need(tokens, 2, line)
            return "v-readfirstlane-b32 %d %d" % (sreg(tokens[0]), vreg(tokens[1]))
        # Memory: a load, a store or an atomic of one word, in device memory (`global_`) or in the share (`ds_`).
        load = {"global_load_dword": "vm", "ds_read_b32": "lds"}.get(mnem)
        store = {"global_store_dword": "vm", "ds_write_b32": "lds"}.get(mnem)
        atomic, rtn = None, False
        a = None
        if mnem.startswith("global_atomic_"):
            a = mnem[len("global_atomic_"):]
        elif mnem.startswith("ds_"):
            a = mnem[3:]
        if a is not None and a.endswith("_rtn_u32"):
            atomic, rtn = a[:-8], True
        elif a is not None and a in ATOM:
            atomic = a
        elif a is not None and a.endswith("_u32"):
            atomic = a[:-4]
        if load is None and store is None and atomic is None:
            raise Refused(0, line, NOT_IN_MODEL)
        rest, off = [], 0
        for t in tokens:
            if t in ("off", "null"):
                continue
            if t.startswith("offset:"):
                off = int(t[7:], 0)
                continue
            rest.append(t)
        if atomic is not None:
            # Only an atomic that answers the word that was there is in the model (`*_rtn_u32`); only these changes.
            if not rtn:
                raise Refused(0, line, "an atomic that keeps no result")
            if atomic not in ATOM:
                raise Refused(0, line, "an atomic the model does not have")
            need(rest, 3, line)
            addr = vreg(rest[1]) if mnem.startswith("ds_") else vpair(rest[1])
            return "v-atomic %d %s %d %d %s %s" % (vreg(rest[0]), "vm" if mnem[0] == "g" else "lds", addr, off,
                                                   ATOM[atomic], vsrc(rest[2], self.consts))
        need(rest, 2, line)
        if load is not None:
            addr = vpair(rest[1]) if load == "vm" else vreg(rest[1])
            return "v-load-dword %d %s %d %d" % (vreg(rest[0]), load, addr, off)
        addr = vpair(rest[0]) if store == "vm" else vreg(rest[0])
        return "v-store-dword %s %d %d %s" % (store, addr, off, vsrc(rest[1], self.consts))

    def read(self, text, name="<listing>"):
        # The instructions of the listing, as the text of their terms, in order.
        started = False
        for n, raw in enumerate(text.split("\n"), 1):
            line = clean(raw)
            if not line:
                continue
            if line.endswith(":") and " " not in line:
                if not LABEL.match(line[:-1]):
                    raise Refused(n, line, "not a label")
                self.labels[line[:-1]] = len(self.terms)
                started = True
                continue
            if line.startswith("."):
                d = line.split(None, 1)
                if d[0] in DIRECTIVES_NOT_PASSED:
                    raise Refused(n, line, "a directive that could hold instructions")
                if d[0] == ".fence":
                    if len(d) != 2 or d[1] not in ("workgroup", "system"):
                        raise Refused(n, line, "`.fence workgroup` or `.fence system`")
                    self.terms.append("s-fence %s" % d[1])
                    started = True
                elif d[0] == ".set":
                    p = [x.strip() for x in d[1].split(",")] if len(d) == 2 else []
                    if len(p) != 2 or not p[0]:
                        raise Refused(n, line, "`.set NAME, N`")
                    try:
                        self.consts[p[0]] = number(p[1], self.consts)
                    except Refused:
                        raise Refused(n, line, "`.set NAME, N` with N a number")
                continue
            head, _, tail = line.partition(" ")
            m = FORM.match(head)
            mnem = m.group(1) if m else head
            if not MNEMONIC.match(mnem):
                raise Refused(n, line, "not an instruction")
            tokens = operands(tail) if tail else []
            if not started:
                raise Refused(n, line, "an instruction before the kernel's label")
            try:
                term = self.term(mnem, tokens, line, len(self.terms))
            except Refused as e:
                raise Refused(n, line, e.why)
            self.terms.append(term)
        return self.terms


def load(text, name="<listing>"):
    # The instructions of a listing of gfx928 as the text of their terms in `Dcu.Insn.Insn`; raises `Refused`. A
    # forward branch needs every label first, so the listing is read twice.
    reader = Reader()
    reader.first = True
    reader.read(text, name)
    reader.first, reader.terms = False, []
    return reader.read(text, name)


def items(terms):
    # A list as the text of AnTT: each term on its own line, as `Dcu/Examples/Code.antt` writes them.
    if not terms:
        return "[ ]"
    return "[\n  " + ",\n  ".join(terms) + " ]"


def family(mnem, why, line):
    # What a line the model refuses lacks, put in a family: said by the census, to show at one glance what is not in
    # the model. A line goes to the first family that takes it.
    if re.search(r"f(16|32|64)$|_f(16|32|64)_|f16$|_d16$|_bf16", mnem) or re.match(
            r"v_(cvt_.*f|div_|rcp_|sqrt_|floor_|ceil_|fract|fma|mad_.*f|ldexp|sin|cos|log|exp|trig|alignbit|bfi)", mnem):
        return "floating point"
    if re.match(r"v_(mmac|mfma|dot)", mnem):
        return "matrix and dot products"
    if re.match(r"(flat|buffer|scratch)_", mnem):
        return "the flat, buffer and scratch spaces"
    if "another register than VCC" in why or re.search(r"_u64$|_i64$|_b64$|_b128$|i64|u64", mnem):
        return "64-bit operands, or a carry, a compare or a mask in an SGPR pair"
    if re.match(r"(global|ds)_(load|store|read|write|atomic)", mnem) and re.search(
            r"x[2-9]|x1[0-6]|short|byte|b16|d16|_u8|u16", mnem):
        return "a width other than one word"
    if mnem.startswith("s_"):
        return "scalar instructions the model does not have"
    if mnem.startswith("v_"):
        return "vector instructions the model does not have"
    if "operands" in why:
        if re.search(r"\b(glc|slc|sc0|sc1|dlc|nt|samp)\b", line):
            return "modifiers such as glc and slc"
        if "s[" in line:
            return "an SGPR pair as the base of a global access"
        return "lines with more operands than the instruction takes"
    return "other"


def census(paths):
    # Of the lines of the files that a disassembler wrote, each begun by a tab: how many the model takes, and which it
    # refuses, most first, by family and by mnemonic. A line is taken where the model has the instruction and can read
    # its operands. The label that a branch names is not at hand among lines apart, so a branch to one is taken by its
    # form alone.
    taken, refused, families = 0, collections.Counter(), collections.Counter()
    line_rx = re.compile(r"^\t+([a-z][a-z0-9_]*)(?:[ \t]+(.*?))?[ \t]*$")
    loose = Reader()
    loose.first = True
    for p in paths:
        for raw in open(p, encoding="utf-8", errors="replace"):
            line = clean(raw)
            if not line or line.startswith(".") or line.endswith(":"):
                continue
            m = None
            text = raw
            for mark in ("//", ";", "#", "←"):
                text = text.split(mark)[0]
            m = line_rx.match(text.rstrip("\n"))
            if not m or not MNEMONIC.match(m.group(1)):
                continue
            if not m.group(1).startswith(("s_", "v_", "ds_", "global_", "flat_", "buffer_", "scratch_")):
                continue
            mnem = re.sub(r"_(e32|e64)$", "", m.group(1))
            try:
                loose.term(mnem, operands(m.group(2)) if m.group(2) else [], line, 32768)
                taken += 1
            except Refused as e:
                refused["%s: %s" % (mnem, e.why) if e.why != NOT_IN_MODEL else mnem] += 1
                families[family(mnem, e.why, line)] += 1
    total = taken + sum(refused.values())
    print("%d instruction lines: %d taken (%.1f%%), %d refused" % (total, taken, 100.0 * taken / max(total, 1),
                                                                  total - taken))
    print("refused, by what the line lacks:")
    for f, k in families.most_common():
        print("%8d  %s" % (k, f))
    print("refused, by mnemonic, most first:")
    for mnem, k in refused.most_common():
        print("%8d  %s" % (k, mnem))
    return taken, refused


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "--census":
        census(argv[1:])
        return 0
    bad = 0
    for p in argv:
        try:
            text = open(p, encoding="utf-8").read()
        except OSError as e:
            print("%s: %s" % (p, e.strerror))
            bad += 1
            continue
        try:
            print("%s = %s" % (os.path.basename(p), items(load(text, p))))
        except Refused as e:
            print("%s:%d: refused: %s\n    %s" % (p, e.where, e.line, e.why))
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main(sys.argv[1:]))
