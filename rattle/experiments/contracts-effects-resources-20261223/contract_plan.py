#!/usr/bin/env python3
"""First-order effect rows and scoped resource plans (experimental, not a verifier)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys

MAX_U64 = (1 << 64) - 1
MAX_FUNCTIONS = 256
MAX_NODES = 20000
MAX_DEPTH = 64
BUILTINS = {
    "panic": "panics", "syscall:*": "system_calls", "spawn": "spawns",
    "futex": "futexes", "map": "maps_pages", "unmap": "unmaps_pages",
    "heap_abort": "runs_out_of_heap", "*": "any_effects",
}
NAME = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]{0,63}\Z")
SYSCALL = re.compile(r"syscall:[a-z][a-z0-9_]{0,63}\Z")


class PlanError(ValueError):
    """A malformed or inadmissible model, not a proved program."""


def record(value, keys, where):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise PlanError(f"{where}: expected precisely these fields: {', '.join(sorted(keys))}")
    return value


def uint(value, where):
    if type(value) is not int or not 0 <= value <= MAX_U64:
        raise PlanError(f"{where}: expected an unsigned 64-bit integer")
    return value


def checked_add(a, b):
    return uint(a + b, "resource sum")


def name(value, where):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise PlanError(f"{where}: invalid identifier")
    return value


def operation(value):
    if not isinstance(value, str) or not (value in BUILTINS or SYSCALL.fullmatch(value)):
        raise PlanError(f"unknown effect: {value!r}")
    return value


def normalize(ops):
    ops = frozenset(operation(x) for x in ops)
    if "*" in ops:
        return frozenset({"*"})
    if "syscall:*" in ops:
        return frozenset(x for x in ops if not (x.startswith("syscall:") and x != "syscall:*"))
    return ops


def covers(allowed, used):
    if "*" in allowed:
        return True
    return all(
        x in allowed or (x.startswith("syscall:") and x != "syscall:*" and "syscall:*" in allowed)
        for x in used
    )


@dataclass(frozen=True)
class Row:
    allows: frozenset[str]
    may_diverge: bool

    @classmethod
    def parse(cls, raw):
        record(raw, {"allows", "termination"}, "effect row")
        if not isinstance(raw["allows"], list):
            raise PlanError("allows must be a list")
        ops = [operation(x) for x in raw["allows"]]
        if len(set(ops)) != len(ops):
            raise PlanError("duplicate effect")
        if raw["termination"] not in ("total", "partial"):
            raise PlanError("termination must be total or partial")
        return cls(normalize(ops), raw["termination"] == "partial")

    def join(self, other):
        return Row(normalize(self.allows | other.allows),
                   self.may_diverge or other.may_diverge)

    def admits(self, other):
        return covers(self.allows, other.allows) and (self.may_diverge or not other.may_diverge)

    def json(self):
        return {"allows": sorted(self.allows),
                "termination": "partial" if self.may_diverge else "total"}

    def render(self, arity):
        """Emit one existing named-clause spec, for ordinary first-order functions only."""
        arity = uint(arity, "parameter arity")
        if arity > 32:
            raise PlanError("arity exceeds prototype scope")
        # Do not equate total with merely forbidding user_abort. Start with pure total.
        if not self.may_diverge and self.allows:
            raise PlanError("only no_effects is supported for total prototype rows")
        terms = []
        for token in sorted(self.allows):
            terms.append(BUILTINS[token] if token in BUILTINS else
                         f'call_named "{token.split(":", 1)[1]}"')
        expression = "no_effects" if not terms else " ∪ ".join(terms)
        if len(terms) > 1:
            expression = f"({expression})"
        markers = " ".join(["_"] * (arity + 1))
        triple = "partial" if self.may_diverge else "total"
        return f"spec {{ λ run. {triple} (λ {markers}. {expression}) requires run ensures }}"

    def explain(self):
        text = "Must terminate under Rattle's existing progress assumptions" if not self.may_diverge else "May fail to terminate"
        if not self.allows:
            return text + "; no listed observable built-in effects."
        if self.allows == frozenset({"*"}):
            return text + "; all modeled built-in effects allowed."
        return text + "; allowed built-in effects: " + ", ".join(sorted(self.allows)) + "."


EMPTY = Row(frozenset(), False)


@dataclass(frozen=True)
class Summary:
    row: Row
    # None is unknown/unbounded, distinct from a proven/modelled zero.
    stack: int | None
    arena: int | None

    def join(self, other):
        def maximum(a, b):
            return None if a is None or b is None else max(a, b)
        return Summary(self.row.join(other.row), maximum(self.stack, other.stack),
                       maximum(self.arena, other.arena))

    def json(self):
        return {"row": self.row.json(), "peak_stack_bytes_including_frame": self.stack,
                "arena_peak_bytes": self.arena}


ZERO = Summary(EMPTY, 0, 0)


def parse_json(text):
    def unique(items):
        d = {}
        for k, v in items:
            if k in d:
                raise PlanError(f"duplicate JSON key: {k}")
            d[k] = v
        return d

    def no_constant(value):
        raise PlanError(f"nonfinite JSON constant: {value}")

    try:
        return json.loads(text, object_pairs_hook=unique, parse_constant=no_constant)
    except (ValueError, RecursionError) as e:
        raise PlanError(str(e)) from e


class Checker:
    """Closed, acyclic first-order call graph; scoped caller-owned arena only."""
    def __init__(self, plan):
        record(plan, {"schema", "target", "artifact_sha256", "entry", "budget", "functions"}, "plan")
        if type(plan["schema"]) is not int or plan["schema"] != 1:
            raise PlanError("unsupported plan schema")
        if plan["target"] != "x86_64-linux":
            raise PlanError("unsupported target")
        material = plan["artifact_sha256"]
        if material is not None and (not isinstance(material, str) or not re.fullmatch(r"[0-9a-f]{64}", material)):
            raise PlanError("artifact_sha256 must be lowercase hex or null")
        self.plan = plan
        self.entry = name(plan["entry"], "entry")
        record(plan["budget"], {"stack_bytes", "arena_bytes"}, "budget")
        self.stack_budget = uint(plan["budget"]["stack_bytes"], "stack budget")
        self.arena_budget = uint(plan["budget"]["arena_bytes"], "arena budget")
        if not isinstance(plan["functions"], dict) or not 1 <= len(plan["functions"]) <= MAX_FUNCTIONS:
            raise PlanError("invalid function count")
        self.functions = plan["functions"]
        self.rows = {}
        self.result = {}
        self.active = set()
        self.nodes = 0
        for func, definition in self.functions.items():
            name(func, "function")
            record(definition, {"arity", "row", "frame_bytes", "body"}, f"function {func}")
            uint(definition["frame_bytes"], f"{func} frame")
            self.rows[func] = Row.parse(definition["row"])
            self.rows[func].render(definition["arity"])  # validate representability
        if self.entry not in self.functions:
            raise PlanError("entry not defined")

    def node(self, node, depth):
        self.nodes += 1
        if self.nodes > MAX_NODES or depth > MAX_DEPTH:
            raise PlanError("plan complexity limit exceeded")
        if not isinstance(node, dict) or not isinstance(node.get("op"), str):
            raise PlanError("body node must have an op")
        op = node["op"]
        if op == "pure":
            record(node, {"op"}, op)
            return ZERO
        if op == "forever":
            record(node, {"op"}, op)
            # Resource bound represents only this explicit, allocation-free loop.
            return Summary(Row(frozenset(), True), 0, 0)
        if op == "effect":
            record(node, {"op", "name"}, op)
            token = operation(node["name"])
            # An opaque external effect may block, create threads, allocate memory,
            # call additional code, etc. Never infer byte bounds from its name.
            partial = token != "panic" and token != "heap_abort"
            return Summary(Row(normalize([token]), partial), None, None)
        if op == "foreign":
            record(node, {"op"}, op)
            return Summary(Row(frozenset({"*"}), True), None, None)
        if op == "call":
            record(node, {"op", "function"}, op)
            callee = name(node["function"], "callee")
            nested = self.function(callee, depth + 1)
            # Compose the declared interface, not the callee\x27s presently stricter body.
            return Summary(self.rows[callee], nested.stack, nested.arena)
        if op in ("seq", "choice"):
            record(node, {"op", "items"}, op)
            items = node["items"]
            if not isinstance(items, list) or (op == "choice" and not items):
                raise PlanError("invalid item list")
            result = ZERO
            for item in items:
                result = result.join(self.node(item, depth + 1))
            return result
        if op == "repeat":
            record(node, {"op", "count", "body"}, op)
            count = uint(node["count"], "iteration count")
            once = self.node(node["body"], depth + 1)  # also validate dead body
            # Each iteration releases all modeled scratch storage before the next.
            return ZERO if count == 0 else once
        if op == "arena":
            record(node, {"op", "bytes", "body"}, op)
            size = uint(node["bytes"], "arena reservation")
            nested = self.node(node["body"], depth + 1)
            return Summary(nested.row, nested.stack,
                           None if nested.arena is None else checked_add(size, nested.arena))
        raise PlanError(f"unsupported body operation: {op}")

    def function(self, func, depth=0):
        if depth > MAX_DEPTH:
            raise PlanError("call depth limit exceeded")
        if func in self.active:
            raise PlanError(f"recursive call graph requires a separate resource measure: {func}")
        if func in self.result:
            return self.result[func]
        if func not in self.functions:
            raise PlanError(f"unknown callee: {func}")
        self.active.add(func)
        try:
            f = self.functions[func]
            body = self.node(f["body"], depth + 1)
            if not self.rows[func].admits(body.row):
                raise PlanError(f"{func}: declared row does not admit modeled effects")
            # Body stack excludes this function's fixed frame; add it exactly once.
            result = Summary(body.row,
                             None if body.stack is None else checked_add(f["frame_bytes"], body.stack),
                             body.arena)
            self.result[func] = result
            return result
        finally:
            self.active.remove(func)

    def check(self, artifact=None):
        for func in sorted(self.functions):
            self.function(func)
        entry = self.result[self.entry]
        # Byte identity is not semantic correspondence to the plan.
        matched = False
        if artifact is not None:
            expected = self.plan["artifact_sha256"]
            if expected is None:
                raise PlanError("an artifact was supplied but the plan has no artifact hash")
            h = hashlib.sha256()
            with Path(artifact).open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != expected:
                raise PlanError("artifact SHA-256 mismatch")
            matched = True
        fits = (entry.stack is not None and entry.arena is not None and
                entry.stack <= self.stack_budget and entry.arena <= self.arena_budget)
        # Entry needs a total/pure declared row; model effects can be stricter than declarations.
        row = self.rows[self.entry]
        pure_total = not row.may_diverge and not row.allows
        return {
            "claim": "checked-model-only-not-executable-proof",
            "artifact_hash_matched": matched,
            "entry": self.entry,
            "arena_budget_bytes": self.arena_budget,
            "stack_budget_bytes": self.stack_budget,
            "model_peak_stack_bytes": entry.stack,
            "model_peak_arena_bytes": entry.arena,
            "model_resource_budgets_fit": fits,
            "candidate_for_backend_obligation": fits and pure_total,
            "functions": {
                f: {
                    "inferred": self.result[f].json(),
                    "declared": self.rows[f].json(),
                    "plain_language": self.rows[f].explain(),
                    "rattle_clause": self.rows[f].render(self.functions[f]["arity"]),
                } for f in sorted(self.functions)
            },
            "unproved": [
                "closure/completeness of the input plan relative to actual MIR and machine code",
                "final frame bounds and ABI/runtime costs",
                "availability and reservation of stack and caller-owned arena",
                "allocator, generic tables, signals, scheduling and other environment assumptions",
                "Rattle proof of the generated contract and backend resource refinement",
            ],
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--artifact", type=Path, help="optionally check matching bytes at this path")
    args = parser.parse_args(argv)
    try:
        if args.plan.stat().st_size > 4 * 1024 * 1024:
            raise PlanError("plan file exceeds 4 MiB")
        result = Checker(parse_json(args.plan.read_text(encoding="utf-8"))).check(args.artifact)
    except (PlanError, OSError, RecursionError) as e:
        print(f"rejected: {e}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    # A successful parse is not sufficient for budget admission.
    return 0 if result["candidate_for_backend_obligation"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
