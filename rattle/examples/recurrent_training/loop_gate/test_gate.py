#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise exact gate math, incomplete observations and an optional local binary."""
import argparse
from fractions import Fraction
import itertools
import math
import random
import subprocess
from pathlib import Path
from audit import inspect
import gate_math as gate


def must(condition, what):
    if not condition:
        raise AssertionError(what)


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f"should reject {args}")


def parity_cases():
    for a, b in [(0, 65535), (65535, 0), (0, 1), (3, 3), (12, 73)]:
        for g in (0, 1, 60000, 499999, 500000, 999999, 1000000):
            n, q = gate.blend(a, b, g)
            yield ("blend", a, b, g), f"{n} {q}"
    for lo, hi in ((0, 1000000), (1, 1), (999999, 1000000), (733903, 733905)):
        for g in (0, 60000, 1000000):
            a, b = gate.retain(lo, hi, g)
            yield ("retain", lo, hi, g), f"{a} {b}"
    for flags in itertools.product((0, 1), repeat=5):
        yield ("release", *flags), str(all(flags)).lower()
    for s, depth, window in itertools.product(range(5), range(1, 7), (0, 1, 2, 6)):
        start = max(1, depth - window + 1) if window else 1
        yield ("trained", s, depth, window), str(s + 2 in range(start, depth + 1)).lower()
    yield ("trained", 255, 255, 1), "false"
    for v, on, hit in itertools.product((0, 1, gate.U32 - 1, gate.U32), (0, 1), (0, 1)):
        yield ("streak", v, on, hit), str(gate.streak(v, bool(on), bool(hit)))
    for x in ((6, 5, 0, 5, 550), (6, 5, 1, 1, 550), (2, 1, 0, 1, 1000),
              (1, 1, 0, 1, 1), (gate.U32, gate.U32 - 1, 0, gate.U32 - 1, 65535)):
        yield ("reverses", *x), str(gate.reverses(*x)).lower()
    for cur, ticks, up in itertools.product((60000, 60001, 649999, 650000), (0, 1, gate.U32), (0, 1)):
        expected = gate.project_gate(cur, 60000, 650000, ticks, bool(up))
        yield ("project", cur, 60000, 650000, ticks, up), str(expected)
    for bad in (("project", 1, 2, 3, 4, 1), ("project", 2, 1, 3, 1, 2), ("blend", 65536, 5, 0), ("retain", 12, 11, 3), ("streak", 3, 0, 2),
                ("trained", 1, 2, 256), ("blend", 1, 2, 1000001), ("trained", -1, 3, 0),
                ("release", 1, 1, 1, 2, 1), ("reverses", 1, 2, 2, 1, 0),
                ("blend", 1, 1, 0, 1), ("streak", 0), ("not_a_command", 1, 2, 3)):
        yield bad, ""


def exact_tests():
    rng = random.Random(20261231)
    s = gate.SCALE
    for i in range(4096):
        a, b = rng.randrange(65536), rng.randrange(65536)
        g = rng.randint(0, s)
        n, q = gate.blend(a, b, g)
        want = a + (b - a) * Fraction(g, s)
        must(n == want * s and q == math.floor(want + Fraction(1, 2)), "wrong affine mix")
        must(min(a, b) <= q <= max(a, b), "nonconvex update")
        gates = [rng.randint(0, s) for _ in range(i % 17)]
        exact = math.prod(Fraction(s - v, s) for v in gates) * s
        left, right = gate.carry(gates)
        must(left <= exact <= right and right - left <= len(gates), "bad interval")
        low, curr, high = sorted(rng.randint(0, s) for _ in range(3))
        for delta in (0, 1, s, gate.U32):
            a1 = gate.project_gate(curr, low, high, delta, True)
            a2 = gate.project_gate(curr, low, high, delta, False)
            must(a2 == max(low, curr - delta) and a1 == min(high, curr + delta), "projection")
            if delta:
                must((a1 > curr or curr == high) and (a2 < curr or curr == low), "no recovery")
        up, down = rng.randrange(10000), rng.randrange(10000)
        e = rng.randrange(65536)
        must(not gate.reverses(up, down, up, down, e), "uniform scaling changed sign")
    must(gate.blend(0, 1, s // 2) == (500000, 1), "tie")
    must(gate.carry([60000] * 5) == (733903, 733905), "carry at K6")
    must(gate.carry([]) == (s, s), "no recurrence")
    p = gate.selected_pressure([-6, 5], [False, True], 550)
    must((p["base"], p["weighted"], p["reversed"]) == (1000, -1750, True), "selection bias")
    for g in (True, -1, float("nan"), float("inf"), 1.1, None):
        reject(gate.ppm, g)
    reject(gate.selected_pressure, [-6, 2], [True], 1)
    reject(gate.reverses, 2, 1, 3, 0, 500)
    reject(gate.blend, 0, 65536, 300)
    reject(gate.retain, 3, 2, 0)
    reject(gate.trained, -1, 4, 2)
    reject(gate.streak, gate.U32 + 1, False, True)
    reject(gate.release, True, True, True, False, 1)
    row = dict(step=1, gates=[.06], depths=[2], gates_before_clamp=[.0598],
               gate_gradient=[-.01], first_moment=[.02])
    rows = [row, dict(row, step=2, depths=[1]), dict(row, step=3), dict(row, step=5)]
    slot = inspect(rows)["slots"][0]
    must(slot["at_floor"] == 4 and slot["exposures"] == 3, "counted untrained slot")
    must(slot["longest"] == 2 and slot["streak"] == 1, "gap handling")
    must(slot["release_candidates"] == 3, "opposing gradients")
    rounded = inspect([dict(step=1, gammas=[.06])])["slots"][0]
    must(rounded["at_floor"] == 1 and rounded["measured"] == 0, "rounded data")
    reject(inspect, [row, row])
    reject(inspect, [dict(row, gates_before_clamp=[])])
    reject(inspect, [dict(row, gates=[float("nan")])])
    reject(inspect, [dict(row, depths=[3])])
    reject(inspect, [dict(row, gates=[.02])])
    print("Passed 4096 exact arithmetic trials and trace validation.")


def run_driver(exe):
    count = 0
    for args, expected in parity_cases():
        actual = subprocess.check_output([str(exe.resolve()), *map(str, args)],
                                         text=True, timeout=5).strip()
        must(actual == expected, (args, expected, actual))
        count += 1
    print(f"Passed {count} driver comparisons, including malformed inputs.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=Path, help="trusted gate_check built from this checkout")
    options = ap.parse_args()
    exact_tests()
    if options.binary:
        run_driver(options.binary)
