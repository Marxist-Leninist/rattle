"""Run from this directory: python3 -B -m unittest -v test_contract_plan."""
import copy
import hashlib
from itertools import combinations
import json
import random
import unittest

from contract_plan import Checker, EMPTY, PlanError, Row, MAX_U64, parse_json

def pure():
    return {"op": "pure"}

def row(*effects, partial=False):
    return {"termination": "partial" if partial else "total", "allows": list(effects)}

def function(body=None, frame=0, effects=(), partial=False, arity=0):
    return {"arity": arity, "row": row(*effects, partial=partial),
            "frame_bytes": frame, "body": pure() if body is None else body}

def plan(body=None, frame=0, stack=1000, arena=1000, **kwargs):
    f = function(body=body, frame=frame, **kwargs)
    return {"schema": 1, "target": "x86_64-linux", "artifact_sha256": None,
            "entry": "main", "budget": {"stack_bytes": stack, "arena_bytes": arena},
            "functions": {"main": f}}

def call(f):
    return {"op": "call", "function": f}

def scope(size, body):
    return {"op": "arena", "bytes": size, "body": body}

def seq(*items):
    return {"op": "seq", "items": list(items)}


class EffectTests(unittest.TestCase):
    def test_pure_total_clause(self):
        r = Row.parse(row())
        self.assertEqual(r.render(3),
            "spec { λ run. total (λ _ _ _ _. no_effects) requires run ensures }")
        self.assertTrue(r.admits(EMPTY))
    def test_partial_clause_and_syscall_row(self):
        r = Row.parse(row("syscall:read", "panic", "map", partial=True))
        self.assertEqual(r.render(1),
            'spec { λ run. partial (λ _ _. (maps_pages ∪ panics ∪ call_named "read")) requires run ensures }')
        self.assertIn("May fail to terminate", r.explain())
    def test_wildcard_subsumption(self):
        r = Row.parse(row("syscall:*", "syscall:read", partial=True))
        self.assertEqual(r.json(), row("syscall:*", partial=True))
        self.assertTrue(r.admits(Row.parse(row("syscall:write", partial=True))))
        self.assertFalse(r.admits(Row.parse(row("panic", partial=True))))
        self.assertFalse(EMPTY.admits(Row.parse(row(partial=True))))
    def test_top_subsumes_all_rows(self):
        actual = Row.parse(row("syscall:*", "spawn", "panic", partial=True))
        top = Row.parse(row("*", "panic", partial=True))
        self.assertTrue(top.admits(actual))
        self.assertFalse(actual.admits(top))
        self.assertEqual(top.json(), row("*", partial=True))
    def test_join_is_lattice_upper_bound(self):
        atoms = ["panic", "map", "heap_abort", "syscall:read", "syscall:*", "*"]
        samples = [Row.parse(row(*xs, partial=p)) for n in range(3)
                   for xs in combinations(atoms, n) for p in (False, True)]
        for x in samples:
            self.assertTrue(x.admits(x))
            self.assertEqual(x.join(x), x)
            for y in samples:
                j = x.join(y)
                self.assertEqual(j, y.join(x))
                self.assertTrue(j.admits(x) and j.admits(y))
        for x in samples[:8]:
            for y in samples:
                for z in samples[:8]:
                    self.assertEqual(x.join(y).join(z), x.join(y.join(z)))
    def test_reject_invalid_effects_and_arity(self):
        for bad in ["unknown", 'syscall:read" )', "syscall:../read", 8, None]:
            with self.assertRaises(PlanError):
                Row.parse(row(bad, partial=True))
        with self.assertRaises(PlanError):
            Row.parse(row("panic", "panic", partial=True))
        with self.assertRaises(PlanError):
            Row.parse(row("panic")).render(0)
        for invalid in [33, -1, True, 1.2]:
            with self.assertRaises(PlanError):
                EMPTY.render(invalid)

class PlanTests(unittest.TestCase):
    def test_nested_scope_and_sequential_reuse(self):
        p = plan(scope(24, seq(call("inner"),
             {"op": "repeat", "count": 100, "body": call("inner")})),
             frame=48, stack=80, arena=40)
        p["functions"]["inner"] = function(scope(16, pure()), frame=32)
        r = Checker(p).check()
        self.assertEqual(r["model_peak_stack_bytes"], 80)
        self.assertEqual(r["model_peak_arena_bytes"], 40)
        self.assertTrue(r["candidate_for_backend_obligation"])
        self.assertEqual(r["claim"], "checked-model-only-not-executable-proof")
    def test_budget_minus_one_each_rejects(self):
        for s,a in [(79,40),(80,39)]:
            p = plan(scope(24, call("inner")), frame=48, stack=s, arena=a)
            p["functions"]["inner"] = function(scope(16,pure()),frame=32)
            self.assertFalse(Checker(p).check()["candidate_for_backend_obligation"])
    def test_total_caller_rejects_partial_callee_even_if_body_pure(self):
        p = plan(call("callee"))
        p["functions"]["callee"] = function(partial=True)
        with self.assertRaisesRegex(PlanError, "declared row"):
            Checker(p).check()
    def test_caller_rejects_callee_declared_broader_effects(self):
        p = plan(call("callee"), partial=True)
        p["functions"]["callee"] = function(partial=True, effects=("panic",))
        with self.assertRaisesRegex(PlanError, "declared row"):
            Checker(p).check()
    def test_panic_and_foreign_not_resource_admitted(self):
        for node, allowed in [({"op":"effect","name":"panic"}, "panic"),
                              ({"op":"foreign"},"*"),
                              ({"op":"effect","name":"syscall:read"}, "syscall:*")]:
            r = Checker(plan(node, effects=(allowed,), partial=True)).check()
            self.assertIsNone(r["model_peak_stack_bytes"])
            self.assertIsNone(r["model_peak_arena_bytes"])
            self.assertFalse(r["model_resource_budgets_fit"])
            self.assertFalse(r["candidate_for_backend_obligation"])
    def test_unlisted_syscall_rejected(self):
        with self.assertRaisesRegex(PlanError, "declared row"):
            Checker(plan({"op":"effect","name":"syscall:write"},
                         partial=True,effects=("syscall:read",))).check()
    def test_divergence_not_total(self):
        with self.assertRaisesRegex(PlanError, "declared row"):
            Checker(plan({"op":"forever"})).check()
        r=Checker(plan({"op":"forever"}, partial=True)).check()
        self.assertTrue(r["model_resource_budgets_fit"])
        self.assertFalse(r["candidate_for_backend_obligation"])
    def test_repeat_zero_validates_but_does_not_execute(self):
        r = Checker(plan({"op":"repeat","count":0,"body":{"op":"foreign"}})).check()
        self.assertTrue(r["candidate_for_backend_obligation"])
        with self.assertRaisesRegex(PlanError,"unknown callee"):
            Checker(plan({"op":"repeat","count":0,"body":call("missing")})).check()
    def test_unreachable_function_still_validated(self):
        p = plan()
        p["functions"]["bad"] = function(call("missing"))
        with self.assertRaisesRegex(PlanError, "unknown callee"):
            Checker(p).check()
    def test_recursive_and_mutual_calls_reject(self):
        p = plan(call("main"))
        with self.assertRaisesRegex(PlanError, "recursive"):
            Checker(p).check()
        p = plan(call("other"))
        p["functions"]["other"] = function(call("main"))
        with self.assertRaisesRegex(PlanError,"recursive"):
            Checker(p).check()
    def test_stack_and_arena_overflow(self):
        p = plan(call("inner"), frame=MAX_U64)
        p["functions"]["inner"] = function(frame=1)
        with self.assertRaisesRegex(PlanError, "resource sum"):
            Checker(p).check()
        with self.assertRaisesRegex(PlanError,"resource sum"):
            Checker(plan(scope(MAX_U64,scope(1,pure())))).check()
    def test_unknown_schema_and_operations(self):
        for bad in [{"op":"dyn_call"},{"op":"pure","typo":1},
                    {"op":"choice","items":[]},{"op":"arena","bytes":-1,"body":pure()},
                    {"op":"repeat","count":True,"body":pure()}]:
            with self.assertRaises(PlanError):
                Checker(plan(bad)).check()
        p=plan()
        p["target"]="aarch64-linux"
        with self.assertRaises(PlanError):
            Checker(p)
    def test_budget_and_identifier_types(self):
        for bad in [True, -1, MAX_U64+1, 1.0]:
            p=plan(stack=bad)
            with self.assertRaises(PlanError):
                Checker(p)
        p=plan()
        p["functions"]["foo/bar"]=function()
        with self.assertRaises(PlanError):
            Checker(p)
    def test_duplicate_keys_and_nan_reject(self):
        for text in ['{"schema":1,"schema":2}','{"budget":NaN}','{"budget":Infinity}']:
            with self.assertRaises(PlanError):
                parse_json(text)
    def test_artifact_identity_separate_from_model(self):
        p = plan()
        p["artifact_sha256"] = hashlib.sha256(b"").hexdigest()
        self.assertTrue(Checker(p).check("/dev/null")["artifact_hash_matched"])
        self.assertFalse(Checker(p).check()["artifact_hash_matched"])
        p["artifact_sha256"]="0"*64
        with self.assertRaisesRegex(PlanError,"artifact SHA-256 mismatch"):
            Checker(p).check("/dev/null")
    def test_complexity_limit(self):
        body=pure()
        for i in range(80):
            body=scope(1,body)
        with self.assertRaisesRegex(PlanError,"complexity"):
            Checker(plan(body)).check()
    def test_resource_bound_matches_independent_trace_enumeration(self):
        # Explicitly enumerate abstract executions with entry/exit events instead of
        # using the checker recurrence. Peak stack/arena are then measured from traces.
        rng = random.Random(20261223)
        def random_body(depth):
            if depth==0:
                return call("leaf") if rng.randrange(2) else pure()
            choice=rng.randrange(5)
            if choice==0:
                return scope(rng.randrange(8),random_body(depth-1))
            if choice==1:
                return seq(random_body(depth-1),random_body(depth-1))
            if choice==2:
                return {"op":"choice", "items":[random_body(depth-1),random_body(depth-1)]}
            if choice==3:
                return {"op":"repeat","count":rng.randrange(3),"body":random_body(depth-1)}
            return pure()
        def concat(xs,ys):
            return [x+y for x in xs for y in ys]
        def traces(n, funcs):
            op=n["op"]
            if op=="pure":
                return [()]
            if op=="arena":
                size=n["bytes"]
                return [((0,size),)+t+((0,-size),) for t in traces(n["body"],funcs)]
            if op=="call":
                f=funcs[n["function"]]
                size=f["frame_bytes"]
                return [((size,0),)+t+((-size,0),) for t in traces(f["body"],funcs)]
            if op=="choice":
                return [t for child in n["items"] for t in traces(child,funcs)]
            if op in ("seq","repeat"):
                parts=n["items"] if op=="seq" else [n["body"]]*n["count"]
                result=[()]
                for child in parts:
                    result=concat(result,traces(child,funcs))
                return result
            raise AssertionError(op)
        for i in range(300):
            p=plan(random_body(3),frame=rng.randrange(25))
            p["functions"]["leaf"]=function(scope(rng.randrange(20),pure()),
                                                    frame=rng.randrange(25))
            st=ar=0
            for t in traces(call("main"),p["functions"]):
                s=a=0
                for ds,da in t:
                    s,a=s+ds,a+da
                    self.assertGreaterEqual(min(s,a),0)
                    st,ar=max(st,s),max(ar,a)
                self.assertEqual((s,a),(0,0))
            r=Checker(p).check()
            self.assertEqual((r["model_peak_stack_bytes"],r["model_peak_arena_bytes"]),(st,ar))

if __name__ == "__main__":
    unittest.main()
