# Makes the listings of one instruction each (`../asm/u-*.s`), the lines that the device harness takes for them
# (`device/units.args`, `device/units.batch`, `device/paths.batch`) and the lines of the claims of
# `Dcu/Examples/Units.antt`, and, without `--write`, says whether those files hold what it makes. The words that a
# listing leaves come of a reference in
# Python here (`Ref`), read from the manual of gfx928 beside the model in AnTT: a listing says the same on three
# sides, in the card (`units.batch`), in the reference, and in the model (`Units.antt`, by the checker). A listing the
# card does not run (`NOT_ON_CARD`) has the reference and the model alone.
#
# The listings write `s0` to `s5`: the kernel that the harness makes of them has a private segment of no byte and a
# kernarg segment of no byte, whose pointer and buffer those hold, and takes nothing from them. They leave alone what
# that kernel keeps for itself (`s[10:11]`, `s[16:17]`, `s[20]`, `s[24:25]`, `v30` and `v31`).
#
# Usage: python -I units.py [--write]
import io
import os
import re
import sys
import textwrap

W = 1 << 32
OUT = 100  # the first word of the report of every listing


def w(x):
    return x % W


def s32(x):
    return x - W if x >= 1 << 31 else x


def lit(x):
    # How a word is written in a listing: negative where that is shorter.
    x = w(x)
    return str(s32(x)) if x >= W - 64 else str(x)


class Listing:
    # The lines of a listing after its label: instructions, with the mnemonic in a field of 20.
    def __init__(self, name, lanes, comment):
        self.name, self.lanes, self.comment = name, lanes, comment
        self.text, self.labels, self.n, self.k, self.high = [], set(), 0, 0, set()

    def i(self, mnem, ops=""):
        self.text.append("\t%-20s%s" % (mnem, ops))

    def l(self, label):
        assert label not in self.labels, label
        self.labels.add(label)
        self.text.append(label + ":")

    def fresh(self, stem):
        self.n += 1
        return ".L%s%d" % (stem, self.n)

    def word(self):
        # The next word of the report.
        self.k += 1
        return OUT + self.k - 1

    def at(self, word, a="v2"):
        self.i("v_mov_b32_e32", "%s, {4 * %s}" % (a, "out" if word == OUT else "(out + %d)" % (word - OUT)))

    def put(self, word, src, v="v1", a="v2"):
        # What `src` holds, an SGPR, a literal or the register `v`, goes to `word` of device memory by the lanes at
        # work (all hold the same). The high word of the place is written once, as gen.py looks for: it stands for the
        # high half of the address of the device memory.
        if a not in self.high:
            self.high.add(a)
            self.i("v_mov_b32_e32", "v%d, 0" % (int(a[1:]) + 1))
        if src != v:
            self.i("v_mov_b32_e32", "%s, %s" % (v, src))
        self.at(word, a)
        self.i("global_store_dword", "v[%d:%d], %s, off" % (int(a[1:]), int(a[1:]) + 1, v))

    def scc(self, reg="s9"):
        # `reg` takes 0 or 1 as `scc` says. Nothing in it changes `scc`, so it may stand anywhere after.
        a = self.fresh("c")
        self.i("s_mov_b32", "%s, 0" % reg)
        self.i("s_cbranch_scc0", a)
        self.i("s_mov_b32", "%s, 1" % reg)
        self.l(a)

    def scc_word(self, word, reg="s9"):
        self.scc(reg)
        self.put(word, reg)

    def lane(self):
        # The place of the lane's own first word: `v28 v29`, at `out` and on by one a lane.
        self.i("v_lshlrev_b32_e32", "v28, 2, v0")
        self.i("v_add_u32_e32", "v28, {4 * out}, v28")
        self.i("v_mov_b32_e32", "v29, 0")

    def put_lane(self, vreg, k):
        # The lane's `vreg` goes to its `k`-th word: `k` lanes' worth of words from where `v28 v29` say.
        self.i("global_store_dword", "v[28:29], %s, off%s" % (vreg, " offset:%d" % (4 * self.lanes * k) if k else ""))

    def mask(self, lo, hi, value):
        # A 64-bit mask in a pair of SGPRs.
        self.i("s_mov_b32", "%s, %s" % (lo, lit(value)))
        self.i("s_mov_b32", "%s, %s" % (hi, lit(value >> 32)))

    def file(self):
        # The comment at the head, in lines of at most 118 letters, as the other listings.
        said = []
        for c in self.comment:
            said += textwrap.wrap(c, 116, break_long_words=False, break_on_hyphens=False) or [""]
        head = "\n".join("; " + c for c in said) + "\n"
        return head + self.name.replace("-", "_") + ":\n" + "\n".join(self.text) + "\n"


# ----------------------------------------------------------------------------------------------
# The reference: what the instructions of the unit listings do, read from the manual, in Python.

class Ref:
    def __init__(self, listing, mem):
        self.l, self.mem, self.place = listing, dict(mem), {}
        self.s = [0] * 40
        self.v = [[0] * 40 for _ in range(64)]
        for lane in range(64):
            self.v[lane][0] = lane
        self.exec, self.vcc, self.scc, self.steps = (1 << listing.lanes) - 1, 0, False, 0
        # What the fuel of a claim counts, as the model does: a load or a store is a request for each lane at work, and
        # `s_load_dwordx2` makes two.
        self.requests = 0
        for k, line in enumerate(listing.text):
            if line.endswith(":"):
                self.place[line[:-1]] = k

    def val(self, tok, lane):
        tok = tok.strip()
        if tok[0] == "v":
            return self.v[lane][int(tok[1:])]
        if tok[0] == "s":
            return self.s[int(tok[1:])]
        return w(int(tok, 0))

    def pair(self, tok, lane):
        # The 64 bits a name stands for: `s[a:b]`, `v[a:b]`, `vcc`, `exec`.
        m = re.match(r"^[sv]\[(\d+):(\d+)\]$", tok)
        if not m:
            return self.vcc if tok == "vcc" else self.exec
        a = int(m.group(1))
        one = (lambda r: self.val("v%d" % r, lane)) if tok[0] == "v" else (lambda r: self.val("s%d" % r, 0))
        return one(a) | (one(a + 1) << 32)

    def put64(self, tok, value):
        m = re.match(r"^s\[(\d+):(\d+)\]$", tok)
        if not m:
            if tok == "vcc":
                self.vcc = value & ((1 << 64) - 1)
            else:
                self.exec = value & ((1 << 64) - 1)
            return
        a = int(m.group(1))
        self.s[a], self.s[a + 1] = w(value), w(value >> 32)

    def live(self):
        return [l for l in range(64) if self.exec >> l & 1]

    def word(self, toks, lane):
        # The word that `[v[a:b],] off [offset:N]` names.
        at = self.pair(toks[0], lane) if re.match(r"^v\[\d+:\d+\]$", toks[0]) else 0
        for t in toks:
            if t.startswith("offset:"):
                at += int(t[7:], 0)
        return at // 4

    def step(self, m, t):
        # One instruction by its name without `_e32`/`_e64`, and its operands as written. Where it goes, or None.
        s, v = self.s, self.v
        if m == "s_mov_b32":
            s[int(t[0][1:])] = self.val(t[1], 0)
        elif m == "s_mov_b64":
            self.put64(t[0], self.pair(t[1], 0))
        elif m in ("s_add_u32", "s_addc_u32"):
            a, b = self.val(t[1], 0), self.val(t[2], 0)
            c = 1 if m == "s_addc_u32" and self.scc else 0
            s[int(t[0][1:])] = w(a + b + c)
            self.scc = a + b + c >= W
        elif m == "s_mul_i32":
            s[int(t[0][1:])] = w(s32(self.val(t[1], 0)) * s32(self.val(t[2], 0)))
        elif m in ("s_and_b32", "s_or_b32", "s_xor_b32", "s_andn2_b32", "s_lshl_b32", "s_lshr_b32", "s_ashr_i32"):
            a, b = self.val(t[1], 0), self.val(t[2], 0)
            r = {"s_and_b32": lambda: a & b, "s_or_b32": lambda: a | b, "s_xor_b32": lambda: a ^ b,
                 "s_andn2_b32": lambda: a & ~b, "s_lshl_b32": lambda: w(a << (b & 31)),
                 "s_lshr_b32": lambda: a >> (b & 31), "s_ashr_i32": lambda: w(s32(a) >> (b & 31))}[m]()
            s[int(t[0][1:])] = w(r)
            self.scc = r != 0
        elif m.startswith("s_cmp_"):
            c, _, kind = m[6:].partition("_")
            a, b = self.val(t[0], 0), self.val(t[1], 0)
            x, y = (s32(a), s32(b)) if kind == "i32" else (a, b)
            self.scc = {"eq": x == y, "lg": x != y, "lt": x < y, "le": x <= y, "gt": x > y, "ge": x >= y}[c]
        elif m == "s_and_saveexec_b64":
            old = self.exec
            self.put64(t[0], old)
            self.exec = old & self.pair(t[1], 0)
            self.scc = self.exec != 0
        elif m == "s_branch":
            return self.place[t[0]]
        elif m.startswith("s_cbranch_"):
            holds = {"scc0": not self.scc, "scc1": self.scc, "vccz": self.vcc == 0, "vccnz": self.vcc != 0,
                     "execz": self.exec == 0, "execnz": self.exec != 0}[m[10:]]
            return self.place[t[0]] if holds else None
        elif m in ("s_waitcnt", "s_nop"):
            pass
        elif m == "s_endpgm":
            return "end"
        elif m == "s_load_dwordx2":
            self.requests += 2
            at = self.pair(t[1], 0) + int(t[2], 0)
            a = int(t[0][2:t[0].index(":")])
            s[a], s[a + 1] = self.mem.get(at // 4, 0), self.mem.get(at // 4 + 1, 0)
        elif m == "v_mov_b32":
            for l in self.live():
                v[l][int(t[0][1:])] = self.val(t[1], l)
        elif m in ("v_add_u32", "v_sub_u32", "v_subrev_u32", "v_mul_lo_u32", "v_min_u32", "v_max_u32", "v_and_b32",
                   "v_or_b32", "v_xor_b32", "v_andn2_b32", "v_andn1_b32", "v_lshlrev_b32", "v_lshrrev_b32",
                   "v_ashrrev_i32"):
            f = {"v_add_u32": lambda a, b: w(a + b), "v_sub_u32": lambda a, b: w(a - b),
                 "v_subrev_u32": lambda a, b: w(b - a), "v_mul_lo_u32": lambda a, b: w(a * b),
                 "v_min_u32": lambda a, b: min(a, b), "v_max_u32": lambda a, b: max(a, b),
                 "v_and_b32": lambda a, b: a & b, "v_or_b32": lambda a, b: a | b, "v_xor_b32": lambda a, b: a ^ b,
                 "v_andn2_b32": lambda a, b: a & ~b, "v_andn1_b32": lambda a, b: ~a & b,
                 "v_lshlrev_b32": lambda a, b: w(b << (a & 31)), "v_lshrrev_b32": lambda a, b: b >> (a & 31),
                 "v_ashrrev_i32": lambda a, b: w(s32(b) >> (a & 31))}[m]
            for l in self.live():
                v[l][int(t[0][1:])] = w(f(self.val(t[1], l), self.val(t[2], l)))
        elif m in ("v_add_co_u32", "v_addc_co_u32"):
            old = self.vcc
            for l in self.live():
                a, b = self.val(t[2], l), self.val(t[3], l)
                c = ((old >> l) & 1) if m == "v_addc_co_u32" else 0
                v[l][int(t[0][1:])] = w(a + b + c)
                self.vcc = (self.vcc & ~(1 << l)) | ((1 if a + b + c >= W else 0) << l)
            self.vcc &= self.exec  # the lanes not at work say 0
        elif m == "global_load_dword":
            self.requests += len(self.live())
            for l in self.live():
                v[l][int(t[0][1:])] = self.mem.get(self.word(t[1:], l), 0)
        elif m == "global_store_dword":
            self.requests += len(self.live())
            for l in self.live():
                self.mem[self.word(t[0:1] + t[2:], l)] = self.val(t[1], l)
        elif m.startswith("v_cmpx_") or m.startswith("v_cmp_"):
            x = m.startswith("v_cmpx_")
            c, _, kind = (m[7:] if x else m[6:]).partition("_")
            bits = 0
            for l in self.live():
                a, b = self.val(t[1], l), self.val(t[2], l)
                p, q = (s32(a), s32(b)) if kind == "i32" else (a, b)
                if {"eq": p == q, "lg": p != q, "lt": p < q, "le": p <= q, "gt": p > q, "ge": p >= q}[c]:
                    bits |= 1 << l
            self.vcc = bits
            if x:
                self.exec &= bits
        elif m == "v_cndmask_b32":
            for l in self.live():
                v[l][int(t[0][1:])] = self.val(t[2], l) if self.vcc >> l & 1 else self.val(t[1], l)
        elif m == "v_readfirstlane_b32":
            self.s[int(t[0][1:])] = v[(self.live() or [0])[0]][int(t[1][1:])]
        else:
            raise SystemExit("the reference does not know " + m)
        return None

    def run(self):
        pc = 0
        while True:
            if pc >= len(self.l.text):
                raise SystemExit("ran past the end: " + self.l.name)
            line = self.l.text[pc].strip()
            pc += 1
            if line.endswith(":"):
                continue
            # What the `{...}` of the listing stand for: `out`, as gen.py sets it, and `high`, which is 0 in the model.
            line = re.sub(r"\{([^}]*)\}", lambda m: str(eval(m.group(1), {"__builtins__": {}}, dict(MODEL))), line)
            m, _, ops = line.partition(" ")
            self.steps += 1
            where = self.step(re.sub(r"_e(32|64)$", "", m), [x for x in re.split(r"[,\s]+", ops.strip()) if x])
            if where == "end":
                return self.mem
            if where is not None:
                pc = where


def unit(name, lanes, comment, mem, body):
    # A listing with its `s_endpgm`, what the reference says it leaves, and how far it ran.
    L = Listing(name, lanes, comment)
    body(L)
    L.i("s_endpgm")
    ref = Ref(L, mem)
    left = ref.run()
    L.words = [left.get(OUT + k, 0) for k in range(max([x for x in left if x >= OUT] + [OUT]) - OUT + 1)] \
        if any(x >= OUT for x in left) else []
    L.steps = ref.steps
    L.requests = ref.requests
    return L


def salu(L):
    L.mask("s0", "s1", 33 << 32 | 0x80000001)
    for m, d, a, b in [
            ("s_and_b32", "s2", "s0", "s1"), ("s_or_b32", "s3", "s0", "s1"), ("s_xor_b32", "s4", "s0", "s1"),
            ("s_andn2_b32", "s5", "s0", "s1"), ("s_andn2_b32", "s6", "s1", "s1"), ("s_lshl_b32", "s2", "s1", "s1"),
            ("s_lshr_b32", "s3", "s0", "s1"), ("s_ashr_i32", "s4", "s0", "s1"), ("s_lshr_b32", "s5", "s0", "32"),
            ("s_and_b32", "s6", "s1", "2"), ("s_ashr_i32", "s7", "s1", "31"), ("s_ashr_i32", "s8", "s0", "31"),
            ("s_lshl_b32", "s2", "s0", "1"), ("s_xor_b32", "s3", "s1", "s1")]:
        L.i(m, "%s, %s, %s" % (d, a, b))
        L.put(L.word(), d)
        L.scc_word(L.word())


def sadd(L):
    L.i("s_mov_b32", "s0, -1")
    L.i("s_mov_b32", "s1, 1")
    L.i("s_mov_b32", "s2, 2")
    L.i("s_mov_b32", "s3, 1")
    for kind, text in [
            ("op", "s_add_u32 s4, s0, s2"), ("op", "s_addc_u32 s5, s1, s3"), ("op", "s_add_u32 s6, s1, s3"),
            ("cmp", "s_cmp_eq_u32 s1, s1"), ("op", "s_addc_u32 s7, s1, s3"), ("op", "s_add_u32 s8, s0, s0"),
            ("op", "s_mul_i32 s4, s0, s3"), ("cmp", "s_cmp_lt_u32 s1, s1"), ("op", "s_mul_i32 s5, s0, s0"),
            ("set", "s_mov_b32 s2, -2"), ("op", "s_mul_i32 s6, s2, 3"), ("set", "s_mov_b32 s7, 0x7fffffff"),
            ("op", "s_mul_i32 s8, s7, 2"), ("op", "s_add_u32 s4, s0, 2"), ("op", "s_addc_u32 s5, s1, s3")]:
        m, _, ops = text.partition(" ")
        L.i(m, ops)
        if kind == "cmp":
            L.scc_word(L.word())
        elif kind == "op":
            L.put(L.word(), ops.split(",")[0])
            L.scc_word(L.word())


def scmp(L):
    L.mask("s0", "s1", 1 << 32 | 0x80000000)            # 0x80000000 and 1
    L.mask("s2", "s3", 0xFFFFFFFF << 32 | 0x80000000)   # 0x80000000 and 0xffffffff
    for m, a, b in [("s_cmp_eq_u32", "s0", "s2"), ("s_cmp_eq_u32", "s0", "s1"), ("s_cmp_lg_u32", "s0", "s1"),
                    ("s_cmp_lg_u32", "s0", "s2"), ("s_cmp_lt_u32", "s0", "s1"), ("s_cmp_lt_u32", "s1", "s0"),
                    ("s_cmp_le_u32", "s0", "s2"), ("s_cmp_le_u32", "s0", "s1"), ("s_cmp_gt_u32", "s0", "s1"),
                    ("s_cmp_gt_u32", "s1", "s0"), ("s_cmp_ge_u32", "s0", "s1"), ("s_cmp_ge_u32", "s1", "s0"),
                    ("s_cmp_lt_i32", "s0", "s1"), ("s_cmp_lt_i32", "s1", "s3"), ("s_cmp_gt_i32", "s3", "s1"),
                    ("s_cmp_gt_i32", "s1", "s3"), ("s_cmp_le_i32", "s3", "s1"), ("s_cmp_ge_i32", "s0", "s2"),
                    ("s_cmp_eq_i32", "s3", "s3"), ("s_cmp_lg_i32", "s0", "s3"), ("s_cmp_le_i32", "s0", "s3"),
                    ("s_cmp_ge_i32", "s1", "s3")]:
        L.i(m, "%s, %s" % (a, b))
        L.scc_word(L.word())


def cbranch(L):
    # Each test: the condition set, `s8` told 2, the branch taken or not to where it is told 1, and the word says.
    def test(setup, m, back=None):
        t, n = L.fresh("t"), L.fresh("n")
        if setup:
            setup()
        L.i("s_mov_b32", "s8, 2")
        L.i(m, t)
        L.i("s_branch", n)
        L.l(t)
        L.i("s_mov_b32", "s8, 1")
        L.l(n)
        if back:
            back()
        L.put(L.word(), "s8")

    def vcc(value):
        L.mask("s4", "s5", value)
        L.i("s_mov_b64", "vcc, s[4:5]")

    def no_exec():
        # No lane at work: nothing vector runs until `exec` is back from `s12 s13`.
        L.mask("s6", "s7", 0)
        L.i("s_and_saveexec_b64", "s[12:13], s[6:7]")

    def exec_back():
        L.i("s_mov_b64", "exec, s[12:13]")

    test(lambda: L.i("s_cmp_lt_u32", "s0, s0"), "s_cbranch_scc0")
    test(lambda: L.i("s_cmp_eq_u32", "s0, s0"), "s_cbranch_scc0")
    test(lambda: L.i("s_cmp_eq_u32", "s0, s0"), "s_cbranch_scc1")
    test(lambda: L.i("s_cmp_lt_u32", "s0, s0"), "s_cbranch_scc1")
    test(lambda: vcc(0), "s_cbranch_vccz")
    test(lambda: vcc(1), "s_cbranch_vccz")
    test(lambda: vcc(1), "s_cbranch_vccnz")
    test(lambda: vcc(0), "s_cbranch_vccnz")
    test(None, "s_cbranch_execz")
    test(no_exec, "s_cbranch_execz", exec_back)
    test(None, "s_cbranch_execnz")
    test(no_exec, "s_cbranch_execnz", exec_back)
    L.i("s_mov_b32", "s8, 4")
    b = L.fresh("b")
    L.i("s_branch", b)
    L.i("s_mov_b32", "s8, 3")
    L.l(b)
    L.put(L.word(), "s8")


def savexec(L):
    # The lanes at work begin at 8. `s2 s3` keeps that mask, `s8 s9` the mask of lane 0.
    L.mask("s6", "s7", (1 << 64) - 1)
    L.i("s_and_saveexec_b64", "s[2:3], s[6:7]")
    L.mask("s8", "s9", 1)
    for m in (0x0F, 0xF0, 0x100, 0xFF):
        L.mask("s0", "s1", m)
        L.i("s_and_saveexec_b64", "s[4:5], s[0:1]")
        tail(L)
    # Two in a row: the lanes at work after the first are cut again by the second.
    L.mask("s0", "s1", 3)
    L.i("s_and_saveexec_b64", "s[4:5], s[0:1]")
    L.mask("s0", "s1", 2)
    L.i("s_and_saveexec_b64", "s[4:5], s[0:1]")
    tail(L)


def tail(L):
    # Tells of the last `s_and_saveexec_b64`: `scc`, what it saved, and the lanes at work after it. `s14` takes `scc`:
    # `s9` is the high word of the mask of lane 0.
    L.i("s_mov_b64", "s[12:13], exec")
    L.scc("s14")
    L.i("s_mov_b64", "exec, s[8:9]")
    for r in ("s14", "s4", "s5", "s12", "s13"):
        L.put(L.word(), r)
    L.i("s_mov_b64", "exec, s[2:3]")


def vaddco(L):
    # 64 lanes, `v0` the lane's number. `vcc` after each sum is kept in a pair, and told by lane 0 alone at
    # `out + 64`, `out + 164` and `out + 264`; then the lanes are all at work again, and each puts its three sums
    # at `out + l`, `out + 100 + l` and `out + 200 + l`.
    L.mask("s6", "s7", (1 << 64) - 1)
    L.i("s_and_saveexec_b64", "s[4:5], s[6:7]")
    L.i("v_mov_b32_e32", "v1, -48")
    L.i("v_add_co_u32_e32", "v2, vcc, v0, v1")
    L.i("s_mov_b64", "s[0:1], vcc")
    L.i("v_mov_b32_e32", "v5, -49")
    L.i("v_addc_co_u32_e32", "v3, vcc, v0, v5, vcc")
    L.i("s_mov_b64", "s[12:13], vcc")
    # A carry in that makes a carry out: `v0 + ~v0 + 1` turns over on the lanes `vcc` names, and nowhere else.
    L.i("v_mov_b32_e32", "v4, -1")
    L.i("v_subrev_u32_e32", "v9, v0, v4")
    L.mask("s8", "s9", 0xF0)
    L.i("s_mov_b64", "vcc, s[8:9]")
    L.i("v_addc_co_u32_e32", "v10, vcc, v0, v9, vcc")
    L.i("s_mov_b64", "s[14:15], vcc")
    L.mask("s2", "s3", 1)
    L.i("s_mov_b64", "exec, s[2:3]")
    for word, lo, hi in ((164, "s0", "s1"), (264, "s12", "s13"), (364, "s14", "s15")):
        L.put(word, lo, v="v20", a="v21")
        L.put(word + 1, hi, v="v20", a="v21")
    L.i("s_mov_b64", "exec, s[4:5]")
    L.lane()
    L.i("global_store_dword", "v[28:29], v2, off")
    L.i("global_store_dword", "v[28:29], v3, off offset:400")
    L.i("global_store_dword", "v[28:29], v10, off offset:800")


def vcmp(L):
    # `vcc` is set to all ones before each compare: a lane not at work loses its bit or keeps it.
    L.mask("s0", "s1", (1 << 64) - 1)
    L.i("s_and_saveexec_b64", "s[4:5], s[0:1]")
    L.mask("s8", "s9", 1)
    L.i("v_mov_b32_e32", "v9, -1")
    for m, ops in [("v_cmp_gt_u32_e32", "vcc, 4, v0"), ("v_cmp_eq_u32_e32", "vcc, 5, v0"),
                   ("v_cmp_gt_i32_e32", "vcc, v9, v0"), ("v_cmp_lt_i32_e32", "vcc, v9, v0"),
                   ("v_cmp_le_u32_e32", "vcc, 6, v0"), ("v_cmpx_gt_u32_e32", "vcc, 4, v0"),
                   ("v_cmpx_eq_u32_e32", "vcc, 5, v0")]:
        L.i("s_mov_b64", "vcc, s[0:1]")
        L.i(m, ops)
        L.i("s_mov_b64", "s[2:3], vcc")
        L.i("s_mov_b64", "s[12:13], exec")
        L.i("s_mov_b64", "exec, s[8:9]")
        for r in ("s2", "s3", "s12", "s13"):
            L.put(L.word(), r)
        L.i("s_mov_b64", "exec, s[4:5]")


def cndmask(L):
    # The mask is VCC, which counts as an SGPR: the assembler takes no other SGPR among the words of the instruction
    # (the constant bus), so the words are registers and numbers.
    L.i("v_mov_b32_e32", "v1, 0x11111111")
    L.i("v_mov_b32_e32", "v2, 0x22222222")
    L.i("v_cmp_gt_u32_e32", "vcc, 4, v0")
    L.lane()
    for d, a, b in (("v3", "v1", "v2"), ("v4", "0", "1"), ("v5", "v2", "v1"), ("v6", "-1", "0")):
        L.i("v_cndmask_b32_e64", "%s, %s, %s, vcc" % (d, a, b))
    for k, d in enumerate(("v3", "v4", "v5", "v6")):
        L.put_lane(d, k)


def valu(L):
    # A number as the first word of `v_mul_lo_u32` is taken in the VOP3 form alone (`_e64`); the others are taken in
    # the VOP2 form, and the assembler makes VOP3 of them there. The two `andn` instructions are apart (`vandn`).
    L.lane()
    L.i("v_mov_b32_e32", "v15, 0x80000000")
    for m, d, a, b in [("v_and_b32", "v2", "63", "v0"), ("v_or_b32", "v3", "64", "v0"),
                       ("v_xor_b32", "v4", "63", "v0"), ("v_sub_u32", "v5", "63", "v0"),
                       ("v_subrev_u32", "v6", "63", "v0"), ("v_mul_lo_u32_e64", "v7", "7", "v0"),
                       ("v_min_u32", "v8", "40", "v0"), ("v_max_u32", "v9", "40", "v0"),
                       ("v_add_u32", "v10", "-1", "v0"), ("v_lshlrev_b32", "v13", "3", "v0"),
                       ("v_lshrrev_b32", "v14", "2", "v0"), ("v_or_b32", "v16", "v15", "v0"),
                       ("v_ashrrev_i32", "v17", "1", "v16"), ("v_lshlrev_b32", "v18", "32", "v0")]:
        L.i(m if m.endswith("_e64") else m + "_e32", "%s, %s, %s" % (d, a, b))
    for k, d in enumerate(("v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v13", "v14", "v17", "v18")):
        L.put_lane(d, k)


def vandn(L):
    # A number as the first word is taken in the VOP3 form alone (`_e64`).
    L.lane()
    L.i("v_andn2_b32_e64", "v11, 63, v0")
    L.i("v_andn1_b32_e64", "v12, 40, v0")
    L.put_lane("v11", 0)
    L.put_lane("v12", 1)


def smov64(L):
    L.mask("s0", "s1", 0x01234567 << 32 | 0x89ABCDEF)
    L.i("s_mov_b64", "s[2:3], s[0:1]")
    L.i("s_mov_b64", "vcc, s[2:3]")
    L.i("s_mov_b64", "s[4:5], vcc")
    L.i("s_mov_b64", "s[6:7], exec")
    for r in ("s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"):
        L.put(L.word(), r)


def waitcnt(L):
    # The word at 2 comes through a load and the listing's own `s_waitcnt`.
    L.i("v_mov_b32_e32", "v1, 8")
    L.i("v_mov_b32_e32", "v2, 0")
    L.i("global_load_dword", "v3, v[1:2], off")
    L.i("s_waitcnt", "vmcnt(0) lgkmcnt(0)")
    L.i("v_add_u32_e32", "v4, v3, 1")
    L.at(OUT, "v5")
    L.i("v_mov_b32_e32", "v6, 0")
    L.i("global_store_dword", "v[5:6], v4, off")


def nop(L):
    # The assembler takes the count of `s_nop` as it stands: 0 is one, 1 two.
    L.i("s_nop", "0")
    L.i("s_mov_b32", "s0, 7")
    L.i("s_nop", "1")
    L.put(L.word(), "s0")


def sload(L):
    # The pair holds the address of the word 0 of the model, from which the instruction's offset counts: the low word is
    # 0, and the high word is 0 in the model (`{high}`) and on the card what the harness says.
    L.i("s_mov_b32", "s2, 0")
    L.i("s_mov_b32", "s3, {high}")
    L.i("s_load_dwordx2", "s[4:5], s[2:3], 8")
    L.put(L.word(), "s4")
    L.put(L.word(), "s5")


def spaths(L):
    # The words 2 and 3 by the scalar path and by the vector path; then the vector path writes them, and both read
    # them again. The words 10 and 11, which nothing wrote, come by the scalar path. The wait after the two stores is
    # the listing's own: the harness puts none after a store. The pair `s2 s3` is as in `sload`.
    def pair():
        L.i("s_mov_b32", "s2, 0")
        L.i("s_mov_b32", "s3, {high}")

    def scalar(offset):
        L.i("s_load_dwordx2", "s[4:5], s[2:3], %d" % offset)
        L.put(L.word(), "s4")
        L.put(L.word(), "s5")

    def vector(word, vreg):
        L.i("v_mov_b32_e32", "v1, %d" % (4 * word))
        L.i("v_mov_b32_e32", "v2, 0")
        L.i("global_load_dword", "%s, v[1:2], off" % vreg)
        L.put(L.word(), vreg)

    def store(word, vreg):
        L.i("v_mov_b32_e32", "v1, %d" % (4 * word))
        L.i("v_mov_b32_e32", "v2, 0")
        L.i("global_store_dword", "v[1:2], %s, off" % vreg)

    pair()
    scalar(8)
    vector(2, "v7")
    vector(3, "v8")
    L.i("v_mov_b32_e32", "v5, 0xCAFEBABE")
    store(2, "v5")
    L.i("v_mov_b32_e32", "v6, 0x0BADC0DE")
    store(3, "v6")
    L.i("s_waitcnt", "vmcnt(0)")
    scalar(8)
    scalar(40)
    vector(2, "v7")


def readfirst(L):
    # The lanes at work begin at 48.
    L.mask("s4", "s5", (1 << 64) - 1)
    L.i("s_and_saveexec_b64", "s[2:3], s[4:5]")
    L.mask("s12", "s13", 1)
    L.i("v_add_u32_e32", "v5, 1000, v0")
    L.mask("s4", "s5", 0xFFFF << 32 | 0xFFFF0000)
    L.i("s_and_saveexec_b64", "s[8:9], s[4:5]")
    L.i("v_readfirstlane_b32", "s0, v5")
    L.i("s_mov_b64", "exec, s[12:13]")
    L.put(L.word(), "s0")
    L.i("s_mov_b64", "exec, s[8:9]")
    L.mask("s6", "s7", 0)
    L.i("s_and_saveexec_b64", "s[14:15], s[6:7]")
    L.i("v_readfirstlane_b32", "s1, v5")
    L.i("s_mov_b64", "exec, s[12:13]")
    L.put(L.word(), "s1")
    L.i("s_mov_b64", "exec, s[2:3]")
    L.i("v_readfirstlane_b32", "s8, v5")
    L.i("s_mov_b64", "exec, s[12:13]")
    L.put(L.word(), "s8")


UNITS = [
    # The name, the lanes at work in the wave, what the listing is, the words of device memory that it reads, its
    # body, the memory of `Units.antt` that holds those words, and whether the harness adds no wait after its loads:
    # `u-waitcnt`, whose subject is the wait, and no other.
    ("u-salu", 1, ["`s_alu`: the seven bit-wise operations of the scalar unit, each with `scc`, which says whether the "
                   "result is not 0. The shift counts are cut to five bits: 33 shifts by one, and 32 by nothing."],
     {}, salu, "empty", False),
    ("u-sadd", 1, ["`s_add_u32`, `s_addc_u32` and `s_mul_i32`: a sum of 64 bits in two words, `scc` as the carry out "
                   "and the carry in, and a product that leaves `scc` as it was."], {}, sadd, "empty", False),
    ("u-scmp", 1, ["`s_cmp`: the twelve comparisons, on words that differ as signed and as unsigned; each word of the "
                   "report is `scc` after one."], {}, scmp, "empty", False),
    ("u-cbranch", 1, ["`s_cbranch` on the six conditions and `s_branch`: each word says 1 where the branch was taken "
                      "and 2 where it was not; the last, 4, says `s_branch` skipped the 3."], {}, cbranch, "empty",
     False),
    ("u-savexec", 8, ["`s_and_saveexec_b64` from the lanes 0 to 7: `scc`, the lanes that were at work, and the lanes "
                      "at work after, for four masks and for two in a row."], {}, savexec, "empty", False),
    ("u-vaddco", 64, ["`v_add_co_u32` and `v_addc_co_u32` over the 64 lanes, `v0` the lane's number: the carries go to "
                      "`vcc`, and to its high word from lane 48; the carry in is `vcc` as it stands; a carry in makes "
                      "a carry out where the sum turns over."], {}, vaddco, "empty", False),
    ("u-vcmp", 8, ["`v_cmp` and `v_cmpx` with `vcc` set to all ones before each: the lanes not at work lose their "
                   "bits; `v_cmpx` cuts the lanes at work to those that hold."], {}, vcmp, "empty", False),
    ("u-cndmask", 8, ["`v_cndmask_b32` on the lanes 0 to 7, `vcc` the four lowest: the second word where `vcc` is "
                      "set and the first where it is not; from registers and from numbers."], {}, cndmask, "empty",
     False),
    ("u-valu", 8, ["Fourteen instructions of `v_alu` on the lanes 0 to 7, `v0` the lane's number, eleven operations of "
                   "the vector unit among them; the shift count 32 shifts by nothing."], {}, valu, "empty", False),
    ("u-vandn", 8, ["`v_andn2_b32` and `v_andn1_b32`, `a & ~b` and `~a & b`, on the lanes 0 to 7. The card does not "
                    "run this one: the assembler of DTK 26.04 takes neither instruction on gfx928."], {}, vandn,
     "empty", False),
    ("u-smov64", 1, ["`s_mov_b64` from a pair to a pair, to `vcc`, from `vcc`, and from `exec`."], {}, smov64, "empty",
     False),
    ("u-waitcnt", 1, ["`s_waitcnt` after a load: the word at 2 comes as it was, and one more."], {2: 100}, waitcnt,
     "(word2 100)", True),
    ("u-nop", 1, ["`s_nop`: nothing comes of it, before and after a word is set."], {}, nop, "empty", False),
    ("u-sload", 1, ["`s_load_dwordx2`: the words at 2 and 3 come into a pair of SGPRs."],
     {2: 0x12345678, 3: 0xDEADBEEF}, sload, "(words23 305419896 3735928559)", False),
    ("u-spaths", 1, ["`s_load_dwordx2` and `global_load_dword` on the same words: what the one reads, the other "
                     "reads; after `global_store_dword` wrote them, both read what it wrote; and the words nothing "
                     "wrote come as 0. The card does not leave this: its scalar data cache keeps the words from before "
                     "the stores."],
     {2: 0x12345678, 3: 0xDEADBEEF}, spaths, "(words23 305419896 3735928559)", False),
    ("u-readfirst", 48, ["`v_readfirstlane_b32` from the lowest lane at work: lane 16 where the lanes at work are 16 "
                         "to 47, lane 0 where none is, and lane 0 of all 48."], {}, readfirst, "empty", False),
]

# The listings the card does not run, and why. They have their claims as the others have: the reference and the model
# say the same of them; the card says nothing.
NOT_ON_CARD = {"u-vandn": "the assembler of DTK 26.04 takes neither `v_andn1_b32` nor `v_andn2_b32` on gfx928"}

# The listings the card runs in a batch apart from the count of the run (`device/paths.batch`), because what the card
# leaves is the finding: the model allows one line, and the card leaves another.
APART = {"u-spaths": "the scalar data cache of the card keeps what a line held when the scalar path first read it, "
                     "and the stores of the wave do not change it (DEVICE.md, section 8)"}

tests_dir = os.path.dirname(os.path.abspath(__file__))
asm_dir = os.path.normpath(os.path.join(tests_dir, "..", "asm"))
device_dir = os.path.join(tests_dir, "device")
units_antt = os.path.normpath(os.path.join(tests_dir, "..", "antt", "Dcu", "Examples", "Units.antt"))
# How many times the card runs a listing: one wave runs alone, so two launches cannot differ but by a fault of the card.
REPEATS = 100
# What the `{...}` of a listing stand for in the model: the word the report begins at, and the high word of the address
# of the word 0, which is 0 in the model (`device/gen.py` gives the card the one it measures).
MODEL = {"out": OUT, "high": 0}


def code_args(listing):
    # The parameters of the listing's list in `Code`, as `asmcheck` names them: the names that stand in `{...}`, each
    # once, in the order of their first coming; and what each is in the model.
    params = []
    for expr in re.findall(r"\{([^}]*)\}", "\n".join(listing.text)):
        for p in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr):
            if p not in params:
                params.append(p)
    return " ".join(str(MODEL[p]) for p in params)


def claim(name, u, mem):
    # The line of the claim of `Units.antt` that says which words the listing leaves from the memory `mem`, and no
    # others.
    cells = ", ".join(str(OUT + k) for k in range(len(u["words"])))
    words = ", ".join(str(x) for x in u["words"])
    return ("pub %s : alike (leaves {M = Interleave} %d [ %s ] solo (running %d (%s-code %s) %d) %s) [ [ %s ] ] ≡ true"
            % (name, u["fuel"], cells, u["lanes"], name, u["args"], u["fuel"], mem, words))


def ends(name, u, mem):
    return ("pub %s-ends : all-ended %d (launch-of {M = Interleave} solo (running %d (%s-code %s) %d) %s) ≡ true"
            % (name, u["fuel"], u["lanes"], name, u["args"], u["fuel"], mem))


def batch_lines(u):
    # The launch of the listing as the harness's batch file says it: a block of 64 threads, the lanes at work being
    # what the generator of the code object makes of `--lanes`.
    return ["%s %s 1 64 %s %d %d %d" % (
                u["name"], u["name"].replace("-", "_"),
                ",".join("%d=%d" % kv for kv in sorted(u["input"].items())) or "-", OUT, REPEATS, len(u["words"])),
            "expect [%s]" % ", ".join(str(x) for x in u["words"]), ""]


def make():
    # Each listing with what the reference says of it, the line of `units.args`, those of `units.batch`, and the
    # lines of its claims.
    made = []
    for name, lanes, comment, mem, body, mem_term, nowait in UNITS:
        L = unit(name, lanes, comment, mem, body)
        # The fuel, which bounds the instructions a wave runs and the requests it makes, both: the more of the two, and
        # two past it, after which the run is one that ended.
        u = {"name": name, "lanes": lanes, "words": L.words, "fuel": max(L.steps, L.requests) + 2, "steps": L.steps,
             "requests": L.requests, "input": mem, "args": code_args(L), "card": name not in NOT_ON_CARD,
             "counted": name not in NOT_ON_CARD and name not in APART}
        # A listing with a wait of its own has no other from the harness (`--no-wait`), so that the wait that stands
        # after its load is the listing's.
        made.append((u, L.file(), "%s%s%s --set out=%d" % (
            name, " --lanes %d" % lanes if lanes != 64 else "", " --no-wait" if nowait else "", OUT),
            batch_lines(u), claim(name, u, mem_term), ends(name, u, mem_term)))
    return made


def said(text, width=116):
    # A paragraph as the comment at the head of a file of the harness: lines of at most `width`, each after `# `.
    return "".join("# %s\n" % line for line in textwrap.wrap(
        text, width - 2, break_long_words=False, break_on_hyphens=False))


def files_of(made):
    # The path of each file that this makes, and its text. `units.args` and `units.batch` speak of the listings the card
    # runs; `paths.batch` of those apart from the count, whose `OUTSIDE` is the finding; and the files say of the rest
    # why they are not there.
    files = {}
    for u, text, _, _, _, _ in made:
        files[os.path.join(asm_dir, u["name"] + ".s")] = text
    not_on_card = "".join(said("Not on the card: %s, which %s." % (n, why)) for n, why in sorted(NOT_ON_CARD.items()))
    files[os.path.join(device_dir, "units.args")] = said(
        "The listings of one instruction each, with the lanes at work in a wave and the numbers the {...} of a listing "
        "stand for, as `tests/units.py` makes them. `build.sh` makes a code object of each.")
    files[os.path.join(device_dir, "units.args")] += (
        "\n".join(arg for u, _, arg, _, _, _ in made if u["card"]) + "\n" + not_on_card)
    files[os.path.join(device_dir, "units.batch")] = said(
        "The listings of one instruction each on the card, as `tests/units.py` makes them. A line a launch: the "
        "listing, the kernel's symbol, the grid, the block, the words at the start, the word the report begins at, how "
        "many times, how many words. The line after says what the reference and the model say the card leaves there: "
        "one line, as one wave runs alone.")
    files[os.path.join(device_dir, "units.batch")] += (
        "\n".join(line for u, _, _, batch, _, _, in made if u["counted"] for line in batch).rstrip("\n") + "\n")
    files[os.path.join(device_dir, "paths.batch")] = said(
        "The listings of one instruction each whose `OUTSIDE` on the card is the finding, in a batch apart from the "
        "count of the run (`apart.sh`), as `waits.batch` is: the model allows the line after `expect`, and the card "
        "leaves another, for the reason said here.")
    files[os.path.join(device_dir, "paths.batch")] += "".join(
        said("%s: %s." % (n, why)) for n, why in sorted(APART.items()))
    files[os.path.join(device_dir, "paths.batch")] += (
        "\n".join(line for u, _, _, batch, _, _ in made if u["card"] and not u["counted"]
                  for line in batch).rstrip("\n") + "\n")
    return files


def main():
    write = "--write" in sys.argv[1:]
    made, files, bad = make(), files_of(make()), 0
    for path, text in sorted(files.items()):
        have = io.open(path, encoding="utf-8", newline="").read() if os.path.exists(path) else None
        if write:
            if have != text:
                with io.open(path, "w", encoding="utf-8", newline="") as f:
                    f.write(text)
                print("written: %s" % os.path.relpath(path, tests_dir).replace(os.sep, "/"))
        elif have != text:
            print("%s: %s" % (os.path.relpath(path, tests_dir).replace(os.sep, "/"),
                              "is not what `units.py` makes" if have is not None else "is not there"))
            bad += 1
    # The claims of `Units.antt`: the two lines of each listing must stand in it as they are made here.
    said = set()
    if os.path.exists(units_antt):
        said = set(io.open(units_antt, encoding="utf-8", newline="").read().split("\n"))
    for _, _, _, _, claim_line, ends_line in made:
        for line in (claim_line, ends_line):
            if line not in said:
                print("Units.antt: no line `%s : …` with the numbers of `units.py`" % line.split(" : ")[0][4:])
                bad += 1
    for u, _, _, _, _, _ in made:
        print("%-12s lanes %2d  %3d steps  %4d requests  %4d words%s" % (
            u["name"], u["lanes"], u["steps"], u["requests"], len(u["words"]),
            "" if u["counted"] else "  apart from the count" if u["card"] else "  not on the card"))
    print("%d listings, %d of them on the card and %d of those apart from the count, 3 files for the harness, "
          "%d lines of claims: %s" % (
              len(made), sum(u["card"] for u, *_ in made), sum(u["card"] and not u["counted"] for u, *_ in made),
              2 * len(made), "written" if write else "the same" if not bad else "%d apart" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
