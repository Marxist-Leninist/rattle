#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent integer-oracle regression of the six native Rattle launch exports.

Only the supplied native library is executed. Arbitrary-precision Python
predicates define expected descriptor semantics; no GPU or compiler is used.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
from pathlib import Path
import random
import time

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
B_MAX = (1 << 31) - 1
E_MAX = (1 << 32) - 1
BLOCK_MAX = (B_MAX - 1) // 8


def elements_ref(rows: int, cols: int) -> int:
    domain = rows in range(B_MAX + 1) and cols in range(1, 4097)
    product = rows * cols
    return product if domain and product in range(E_MAX + 1) else -1


def grid_ref(rows: int, rpc: int) -> int:
    if rows not in range(B_MAX + 1) or rpc not in (1, 8):
        return -1
    q, rem = divmod(rows, rpc)
    return q + int(rem != 0)


def span_ref(base: int, capacity: int, required: int, alignment: int) -> int:
    valid_extent = (0 <= base <= base + capacity <= I64_MAX
                    and 0 <= required <= capacity)
    aligned = alignment in (4, 16) and divmod(base, alignment)[1] == 0
    return base + required if valid_extent and aligned else -1


def disjoint_ref(a: int, a_bytes: int, b: int, b_bytes: int) -> int:
    if not (0 <= a <= a + a_bytes <= I64_MAX
            and 0 <= b <= b + b_bytes <= I64_MAX):
        return -1
    # Empty half-open intervals never overlap. Otherwise intersection length is
    # positive exactly when max(start) < min(end).
    overlap = (a_bytes > 0 and b_bytes > 0
               and max(a, b) < min(a + a_bytes, b + b_bytes))
    return int(not overlap)


def vector_ref(cols: int, base: int) -> int:
    if cols not in range(1, 4097) or base not in range(I64_MAX + 1):
        return -1
    # Bit tests independently characterize natural alignment of these positive
    # powers of two; no floating-point address arithmetic is involved.
    return int((cols & 3) == 0 and (base & 15) == 0)


def row_ref(block: int, warp: int, rows: int) -> int:
    domain = (block in range(BLOCK_MAX + 1)
              and warp in range(8) and rows in range(B_MAX + 1))
    row = (block << 3) | warp if warp in range(8) else 0
    return row if domain and row in range(rows) else -1


FUNCTIONS = {
    "rattle_launch_elements": (2, elements_ref),
    "rattle_launch_grid": (2, grid_ref),
    "rattle_launch_span_end": (4, span_ref),
    "rattle_launch_disjoint": (4, disjoint_ref),
    "rattle_launch_vector4": (2, vector_ref),
    "rattle_launch_small_row": (3, row_ref),
}


def fixtures() -> dict[str, list[tuple[int, ...]]]:
    out = {name: [] for name in FUNCTIONS}
    rows = [I64_MIN, -1, 0, 1, 2, 7, 8, 9, 15, 16, 17,
            1048575, 1048576, 1048577, B_MAX, B_MAX + 1, I64_MAX]
    cols = [I64_MIN, -1, 0, 1, 2, 3, 4, 31, 32, 33, 63, 64,
            65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, I64_MAX]
    out["rattle_launch_elements"] += list(itertools.product(rows, cols))
    for n in [1, 2, 3, 31, 32, 33, 63, 64, 65, 255, 256, 257, 4095, 4096]:
        q = E_MAX // n
        out["rattle_launch_elements"] += [(q + delta, n) for delta in (-1, 0, 1)]
    out["rattle_launch_grid"] += list(itertools.product(rows, [I64_MIN, -1, 0, 1, 2, 7, 8, 9, I64_MAX]))

    span_seeds = [
        (0, 0, 0), (0, 4, 4), (0, 4, 5), (16, 0, 0),
        (16, 15, 15), (16, 16, 16), (16, 16, 17),
        (I64_MAX - 15, 15, 15), (I64_MAX - 15, 16, 15),
        (I64_MAX - 3, 3, 3), (I64_MAX - 3, 4, 3),
        (I64_MAX, 0, 0), (I64_MIN, 0, 0), (0, I64_MIN, 0),
        (0, 0, I64_MIN), (0, I64_MAX, I64_MAX),
        (4, I64_MAX, 0), (16, 1, -1), (-1, 0, 0),
    ]
    for base, cap, req in span_seeds:
        out["rattle_launch_span_end"] += [(base, cap, req, al) for al in [I64_MIN, -1, 0, 1, 4, 8, 12, 16, 32, I64_MAX]]
    for offset in range(32):
        out["rattle_launch_span_end"] += [(4096 + offset, 256, 128, al) for al in (4, 16)]

    overlap_seeds = [
        (0, 0, 0, 0), (0, 0, 0, 4), (0, 4, 0, 0),
        (0, 4, 0, 4), (0, 4, 3, 4), (0, 4, 4, 4),
        (0, 4, 5, 4), (16, 16, 17, 1), (16, 1, 0, 64),
        (I64_MAX, 0, I64_MAX, 0), (I64_MAX - 3, 3, 0, 4),
        (I64_MAX - 3, 4, 0, 4), (0, I64_MAX, I64_MAX, 0),
        (0, I64_MAX, I64_MAX - 1, 1), (I64_MIN, 0, 0, 0),
        (0, I64_MIN, 0, 0), (0, 0, I64_MIN, 0), (0, 0, 0, I64_MIN),
        (-1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, -1),
    ]
    for args in overlap_seeds:
        out["rattle_launch_disjoint"].append(args)
        out["rattle_launch_disjoint"].append(args[2:] + args[:2])
    for a, size, delta in itertools.product([0, 4, 16, 4096], [0, 1, 4, 16], [-1, 0, 1]):
        out["rattle_launch_disjoint"].append((a, size, a + size + delta, 4))

    bases = [I64_MIN, -1, 0, 1, 4, 8, 12, 15, 16, 17, 31, 32,
             I64_MAX - 15, I64_MAX - 3, I64_MAX]
    out["rattle_launch_vector4"] += list(itertools.product(cols, bases))

    for b, w, r in itertools.product([I64_MIN, -1, 0, 1, 2, BLOCK_MAX, BLOCK_MAX + 1, I64_MAX],
                                     [-1, 0, 1, 6, 7, 8, I64_MAX],
                                     [-1, 0, 1, 7, 8, 9, 15, 16, 17, B_MAX, B_MAX + 1]):
        out["rattle_launch_small_row"].append((b, w, r))
    return out


def randomized(rng: random.Random, count: int) -> dict[str, list[tuple[int, ...]]]:
    out = {name: [] for name in FUNCTIONS}
    edges = [I64_MIN, I64_MIN + 1, -1, 0, 1, 4, 8, 16, 4096,
             B_MAX, B_MAX + 1, E_MAX, E_MAX + 1, I64_MAX - 15, I64_MAX]
    rand64 = lambda: rng.randint(I64_MIN, I64_MAX)
    for i in range(count):
        kind = i % 4
        if kind == 0:
            n = rng.randint(1, 4096)
            r = rng.randint(0, min(B_MAX, E_MAX // n))
        elif kind == 1:
            n = rng.randint(1, 4096)
            r = min(B_MAX + 1, E_MAX // n + rng.choice([-2, -1, 0, 1, 2]))
        elif kind == 2:
            r, n = rng.choice(edges), rng.choice(edges)
        else:
            r, n = rand64(), rand64()
        out["rattle_launch_elements"].append((r, n))

        r = rng.randint(0, B_MAX) if kind < 2 else rng.choice(edges)
        rpc = rng.choice([1, 8]) if kind != 3 else rand64()
        out["rattle_launch_grid"].append((r, rpc))

        if kind == 0:
            al = rng.choice([4, 16])
            base = rng.randrange(0, 1 << 45) * al
            cap = rng.randrange(0, 1 << 28)
            req = rng.randrange(0, cap + 1)
        elif kind == 1:
            al = rng.choice([4, 16])
            base = (I64_MAX // al - rng.randrange(0, 100)) * al
            cap = I64_MAX - base + rng.choice([-1, 0, 1])
            req = max(0, cap + rng.choice([-1, 0, 1]))
        elif kind == 2:
            base, cap, req, al = (rng.choice(edges) for _ in range(4))
        else:
            base, cap, req, al = (rand64() for _ in range(4))
        out["rattle_launch_span_end"].append((base, cap, req, al))

        if kind < 2:
            a = rng.randrange(0, 1 << 44)
            sa, sb = rng.randrange(0, 1 << 20), rng.randrange(0, 1 << 20)
            b = a + sa + rng.choice([-1, 0, 1, -sa, sb])
            args = (a, sa, b, sb)
        elif kind == 2:
            args = tuple(rng.choice(edges) for _ in range(4))
        else:
            args = tuple(rand64() for _ in range(4))
        out["rattle_launch_disjoint"].append(args)

        n = rng.randint(1, 4096) if kind < 2 else rng.choice(edges)
        p = rng.randrange(0, 1 << 48) * 16 + (0 if kind == 0 else rng.randrange(16)) if kind < 2 else rand64()
        out["rattle_launch_vector4"].append((n, p))

        if kind < 2:
            r = rng.randint(1, B_MAX)
            b = rng.randrange(0, (r + 7) // 8) if kind == 0 else (r - 1) // 8
            w = rng.randrange(8)
        elif kind == 2:
            b, w, r = (rng.choice(edges) for _ in range(3))
        else:
            b, w, r = rand64(), rand64(), rand64()
        out["rattle_launch_small_row"].append((b, w, r))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--library", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--random-per-function", type=int, default=3500)
    args = ap.parse_args()
    if args.random_per_function < 1:
        ap.error("random count must be positive")
    library = args.library.resolve()
    receipt_path = args.receipt.resolve()
    if receipt_path.exists():
        ap.error("refusing to overwrite an existing receipt")
    started = time.monotonic()
    receipt = {
        "schema": "rattle.softmax.launch.native-oracle.v1",
        "status": "running", "library": str(library),
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": args.seed, "random_per_function": args.random_per_function,
        "functions": {}, "cases_executed": 0,
        "failures": [], "failure_count": 0,
        "scope": "Dynamic calls through the C ABI; not exhaustive machine-code equivalence or GPU execution.",
    }
    cases = fixtures()
    fuzz = randomized(random.Random(args.seed), args.random_per_function)
    lib = ctypes.CDLL(str(library))
    for name, (arity, oracle) in FUNCTIONS.items():
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_int64] * arity
        fn.restype = ctypes.c_int64
        counts = {"fixtures": len(cases[name]), "random": len(fuzz[name]),
                  "executed": 0, "failures": 0, "expected_rejections": 0,
                  "expected_accepted_or_classified": 0}
        for inputs in itertools.chain(cases[name], fuzz[name]):
            if any(x < I64_MIN or x > I64_MAX for x in inputs):
                raise AssertionError(f"harness generated out-of-i64 input {name}: {inputs}")
            want = oracle(*inputs)
            got = int(fn(*inputs))
            counts["executed"] += 1
            receipt["cases_executed"] += 1
            counts["expected_rejections" if want == -1 else "expected_accepted_or_classified"] += 1
            if got != want:
                counts["failures"] += 1
                receipt["failure_count"] += 1
                if len(receipt["failures"]) < 32:
                    receipt["failures"].append({"function": name, "inputs": list(inputs), "expected": want, "actual": got})
        receipt["functions"][name] = counts
    receipt["elapsed_s"] = round(time.monotonic() - started, 6)
    receipt["status"] = "passed" if receipt["failure_count"] == 0 else "failed"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.open("x") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")
    print(json.dumps({"status": receipt["status"], "cases": receipt["cases_executed"], "failures": receipt["failure_count"], "receipt": str(receipt_path)}))
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
