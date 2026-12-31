# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Closed scalar subset for a Windows function contract.

No project code is imported or executed. Unsupported syntax fails parsing.
The accepted language is deliberately small: u64, bool, named parameters,
let, if/else, comparisons, Boolean operators, unsigned arithmetic and calls
to earlier total functions. The parser and the instruction model are part
of this independent checker's trusted base.
"""

from __future__ import annotations

import re
import z3 as z

from machine import word, require, theorem, resize, symbol
from captions import flag
from entries import MAX, BOOL, Function, prove_function

TOKEN = re.compile(
    r"\s+|//[^\n]*|[a-zA-Z_][a-zA-Z_0-9]*|[0-9]+|->|<=|>=|==|!=|&&|\|\||[→×≤≡≢<>{}()\[\],:=;#+*/%!-]"
)
PREC = {
    "→": 1,
    "×": 2,
    "||": 3,
    "&&": 4,
    "≡": 5,
    "≢": 5,
    "==": 5,
    "!=": 5,
    "<": 5,
    ">": 5,
    "≤": 5,
    "<=": 5,
    ">=": 5,
    "+": 6,
    "-": 6,
    "*": 7,
    "/": 7,
    "%": 7,
}
ARITH = ("+", "-", "*", "/", "%")


def tokenize(text):
    require(len(text) < 200000, "large source")
    index = 0
    tokens = []
    while index < len(text):
        match = TOKEN.match(text, index)
        require(match is not None, "unsupported token at character " + str(index))
        item = match.group(0)
        if not item.isspace() and not item.startswith("//"):
            tokens.append(item)
        index = match.end()
    return tokens + ["<end>"]


def is_name(s):
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,90}", s))


class Parser:
    def __init__(self, text):
        self.items = tokenize(text)
        self.i = 0
        self.functions = {}

    def peek(self):
        return self.items[self.i]

    def take(self, want=None):
        s = self.peek()
        require(s != "<end>" and (want is None or want == s), "expected " + str(want) + ", got " + s)
        self.i += 1
        return s

    def name(self):
        s = self.take()
        require(
            is_name(s) and s not in ("true", "false", "result", "if", "fn", "let", "else"),
            "invalid identifier",
        )
        return s

    def kind(self):
        s = self.take()
        require(s in ("u64", "bool"), "only u64 and bool")
        return s

    def comma_list(self, one):
        out = []
        self.take("(")
        while self.peek() != ")":
            out.append(one())
            if self.peek() == ")":
                break
            self.take(",")
        self.take(")")
        return out

    def function(self):
        attrs = set()
        while self.peek() == "#":
            self.take("#")
            self.take("[")
            attr = self.take()
            require(attr in ("total", "inline") and attr not in attrs, "unsupported or duplicate attribute")
            attrs.add(attr)
            if attr == "inline":
                self.take("(")
                self.take("never")
                self.take(")")
            self.take("]")
        require("total" in attrs, "expected #[total]")
        if self.peek() == "pub":
            self.take()
        self.take("fn")
        name = self.name()
        require(name not in self.functions, "duplicate definition")

        def param():
            n = self.name()
            self.take(":")
            return n, self.kind()

        params = self.comma_list(param)
        require(len(params) <= 40 and len({k for k, t in params}) == len(params), "invalid parameters")
        self.take("->")
        result = self.kind()
        pre = []
        post = []
        while self.peek() in ["requires", "ensures"]:
            dest = pre if self.take() == "requires" else post
            if self.peek() != "{":
                self.name()
            self.take("{")
            dest.append(self.expr())
            self.take("}")
        require(bool(post), "missing result contract for " + name)
        body = self.block()
        self.functions[name] = (params, result, pre, post, body)

    def block(self):
        self.take("{")
        bindings = []
        while self.peek() == "let":
            self.take("let")
            name = self.name()
            kind = None
            if self.peek() == ":":
                self.take()
                kind = self.kind()
            self.take("=")
            bindings.append((name, kind, self.expr()))
            self.take(";")
        ans = self.expr()
        self.take("}")
        return ("block", bindings, ans)

    def expr(self, precedence=1):
        t = self.take()
        if t == "(":
            item = self.expr()
            self.take(")")
        elif t == "!":
            item = ("!", self.expr(8))
        elif t == "if":
            test = self.expr()
            yes = self.block()
            self.take("else")
            if self.peek() == "if":
                other = self.expr(8)
            else:
                other = self.block()
            item = ("if", test, yes, other)
        elif t.isdecimal():
            require(t == str(int(t)) and 0 <= int(t) <= MAX, "invalid decimal literal")
            item = ("number", int(t))
        elif t in ("false", "true"):
            item = ("bool", t == "true")
        elif is_name(t) and self.peek() == "(":
            require(t in self.functions, "only earlier pure functions may be called")
            item = ("call", t, self.comma_list(self.expr))
        else:
            require(is_name(t), "expected expression")
            item = ("name", t)
        while PREC.get(self.peek(), 0) >= precedence:
            op = self.take()
            rhs = self.expr(PREC[op] + int(op != "→"))
            item = (op, item, rhs)
        return item

    def parse(self):
        while self.peek() != "<end>":
            self.function()
        require(0 < len(self.functions) <= 128, "number of scalar functions")
        return self.functions


def typed(x, kind):
    require(
        (kind == "bool" and z.is_bool(x)) or (kind == "u64" and z.is_bv(x) and x.size() == 64),
        "expected " + kind,
    )
    return x


def boolean(x):
    return typed(x, "bool")


class Semantics:
    """Accumulate safety obligations only on the branches that execute."""

    def __init__(self, definitions):
        self.defs = definitions
        self.checks = []
        self.budget = 24000

    def value(self, e, env, path, *, before=False):
        self.budget -= 1
        require(self.budget >= 0, "expression budget exceeded")
        op = e[0]

        def sub(expr, guard=path):
            return self.value(expr, env, guard, before=before)

        if op == "number":
            return word(e[1])
        if op == "bool":
            return z.BoolVal(e[1])
        if op == "name":
            require(e[1] in env, "unknown identifier " + e[1])
            return env[e[1]]
        if op == "block":
            nested = dict(env)
            for k, typ, rhs in e[1]:
                v = self.value(rhs, nested, path)
                nested[k] = typed(v, typ) if typ else v
            return self.value(e[2], nested, path)
        if op == "call":
            require(not before, "calls inside preconditions are not supported")
            return self.call(e[1], [sub(x) for x in e[2]], path)
        if op == "!":
            return z.Not(boolean(sub(e[1])))
        if op == "if":
            require(not before, "conditional precondition")
            pred = boolean(sub(e[1]))
            x = sub(e[2], z.And(path, pred))
            y = sub(e[3], z.And(path, z.Not(pred)))
            require(x.sort() == y.sort(), "different branch types")
            return z.If(pred, x, y)
        a = sub(e[1])
        if op in ("→", "×", "&&", "||"):
            boolean(a)
            guard = path if op == "×" else z.And(path, z.Not(a) if op == "||" else a)
            b = boolean(sub(e[2], guard))
            return z.Or(a, b) if op == "||" else (z.Implies(a, b) if op == "→" else z.And(a, b))
        b = sub(e[2])
        require(a.sort() == b.sort(), "different operand types")
        if op in ("==", "≡"):
            return a == b
        if op in ("!=", "≢"):
            return a != b
        typed(a, "u64")
        if op in ("<=", "≤"):
            return z.ULE(a, b)
        if op == "<":
            return z.ULT(a, b)
        if op == ">=":
            return z.UGE(a, b)
        if op == ">":
            return z.UGT(a, b)
        require(not before and op in ARITH, "arithmetic in a precondition or unsupported operation")
        if op == "+":
            safe, val = z.BVAddNoOverflow(a, b, False), a + b
        if op == "-":
            safe, val = z.UGE(a, b), a - b
        if op == "*":
            safe, val = z.BVMulNoOverflow(a, b, False), a * b
        if op == "/":
            safe, val = b != 0, z.UDiv(a, b)
        if op == "%":
            safe, val = b != 0, z.URem(a, b)
        self.checks.append(z.Implies(path, safe))
        return val

    def call(self, name, args, path, root=False):
        params, kind, pre, post, body = self.defs[name]
        require(len(params) == len(args), "wrong argument count")
        env = {n: typed(arg, t) for (n, t), arg in zip(params, args)}
        cond = z.And(*[boolean(self.value(e, env, path, before=True)) for e in pre])
        if root:
            self.domain = cond
        else:
            self.checks.append(z.Implies(path, cond))
        value = typed(self.value(body, env, path), kind)
        env["result"] = value
        for e in post:
            self.checks.append(z.Implies(path, boolean(self.value(e, env, path))))
        return value


def prove_scalar(image, defs, row, save=None):
    """Prove the parsed contract, then prove x86 refines the parsed body."""
    require(
        isinstance(row, dict) and set(row) == {"name", "entry", "end", "tail", "frame"},
        "wrong layout fields",
    )
    name = row["name"]
    require(name in defs and is_name(name), "unknown layout function")
    params, kind, *_ = defs[name]
    require(
        type(row["frame"]) is int and 0 <= row["frame"] <= 4096 and row["frame"] % 8 == 0, "invalid frame"
    )
    require(isinstance(row["tail"], list) and len(row["tail"]) <= 20, "bad tail-call ranges")
    intervals = [(row["entry"], row["end"])] + [tuple(b) for b in row["tail"]]
    for start, end in intervals:
        require(
            type(start) is type(end) is int
            and start < end
            and image.in_text(start)
            and image.in_text(end - 1),
            "invalid code interval",
        )
    kinds = tuple(BOOL if t == BOOL else (0, MAX) for _, t in params)

    def lift(args):
        prog = Semantics(defs)
        vals = [resize(x, 8) != 0 if t == BOOL else x for x, t in zip(args, kinds, strict=True)]
        val = prog.call(name, vals, z.BoolVal(True), root=True)
        return prog, flag(val) if kind == BOOL else val

    args = [symbol("source_arg_" + str(i)) for i in range(len(params))]
    sem, _ = lift(args)
    from bounded import simplify_checked

    safety = theorem(name + "_source", sem.domain, [simplify_checked(e, []) for e in sem.checks], save=save)
    fn = Function(
        name,
        row["entry"],
        row["end"],
        kinds,
        lambda *x: lift(x)[1],
        lambda *x: lift(x)[0].domain,
        kind == BOOL,
        tuple(intervals[1:]),
        row["frame"],
    )
    proof = prove_function(image, fn, save)
    proof["source"] = safety
    return proof
