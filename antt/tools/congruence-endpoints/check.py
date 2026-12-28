#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent AnTT congruence examples; no holes, axioms, cache or remote calls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

IMPORTS = """from Prim.Native.Nat use ℕ, suc, ◌+◌
from std.Path use ap, ◌≡◌
"""
def list_case(op, expression, goal=""):
    return IMPORTS + f"from std.List use List\nfrom native.List use {op}\n" + f"""
example : (xs : List ℕ) (i j : ℕ) → j ≡ i + 1 → {op} (suc i) xs ≡ {op} {goal or 'j'} xs
example xs i j h = {expression}
"""
def typed(op, offset="suc i"):
    return f"let e : {offset} ≡ j = omega only (h) in ap (λ n. {op} n xs) e"

CASES = (
    ("drop-bare", list_case("drop", "ap (λ n. drop n xs) (omega only (h))"), 1, "goal is not yet determined"),
    ("drop-typed", list_case("drop", typed("drop")), 0, ""),
    ("take-bare", list_case("take", "ap (λ n. take n xs) (omega only (h))"), 1, "goal is not yet determined"),
    ("take-typed", list_case("take", typed("take")), 0, ""),
    ("drop-explicit", list_case("drop", "ap (λ n. drop n xs) {x = suc i} {y = j} (omega only (h))"), 0, ""),
    ("variable", IMPORTS + """
example : (f : ℕ → ℕ) (i j : ℕ) → j ≡ i + 1 → f (suc i) ≡ f j
example f i j h = ap f (omega only (h))
""", 0, ""),
    ("constructor", IMPORTS + """
example : (i j : ℕ) → j ≡ i + 1 → suc (suc i) ≡ suc j
example i j h = ap suc (omega only (h))
""", 0, ""),
    ("false-witness", list_case("drop", typed("drop", "suc (suc i)")), 1, "does not follow"),
    ("false-conclusion", list_case("drop", typed("drop"), "(suc j)"), 1, "TypeMismatch"),
    ("documented-direction", IMPORTS + """
example : (f : ℕ → ℕ) (i : ℕ) → f (i + 1) ≡ f (suc i)
example f i = let e : i + 1 ≡ suc i = omega in ap f e
""", 0, ""),
)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("antt", type=Path)
    p.add_argument("lib", type=Path)
    args = p.parse_args()
    antt, lib = args.antt.resolve(), args.lib.resolve()
    results = []
    with tempfile.TemporaryDirectory(prefix="antt-congruence-") as tmp:
        root = Path(tmp)
        for name, source, expected, diagnostic in CASES:
            project = root / name
            (project / "src").mkdir(parents=True)
            (project / "antt-project.json").write_text(json.dumps({
                "name": "congruence_demo", "mounts": {"std": str(lib), "native": str(lib / "native")},
                "native-extensions": ["nat"],
            }), encoding="utf-8")
            assert "axiom " not in source and "?goal" not in source
            (project / "src/Lib.antt").write_text(source, encoding="utf-8")
            result = subprocess.run([str(antt), "check", "--no-cache", "-j", "1", "src"],
                cwd=project, env={"PATH":"/usr/bin:/bin","HOME":str(project),"TERM":"dumb"},
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", timeout=60)
            output = result.stdout
            good = (result.returncode == expected and diagnostic in output
                    and (expected == 1 or ("0 rejected, 0 with holes" in output and "axiom" not in output.lower())))
            print(f"{'PASS' if good else 'FAIL'} {name} expected={expected} actual={result.returncode}")
            print(output, end="")
            results.append(good)
    print(f"{sum(results)}/{len(results)} expectations met")
    return 0 if all(results) else 1

if __name__ == "__main__":
    raise SystemExit(main())
