#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Read a training trace. Report what is known about exposure, projection and carry."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from gate_math import Counter, U8, carry, natural, ppm, trained


def values(row, name, n):
    items = row.get(name)
    if items is None:
        return [None] * n
    if not isinstance(items, list) or len(items) != n or any(x is None for x in items):
        raise ValueError(f"unaligned {name} values")
    return items


def inspect(rows, floor=0.06, window=2, tolerance=1e-7):
    natural(window, U8)
    counters = []
    last_step = None
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each record must be an object")
        if not any(k in row for k in ("gates", "gammas")):
            continue
        step = natural(row["step"], 2**64 - 1)
        if last_step is not None and step <= last_step:
            raise ValueError("expected increasing step numbers")
        gates = row.get("gates", row.get("gammas"))
        if not isinstance(gates, list) or not 1 <= len(gates) <= 254:
            raise ValueError("expected one post-projection scalar for each recurrent slot")
        if not counters:
            counters = [Counter() for _ in gates]
        n = len(counters)
        if len(gates) != n:
            raise ValueError("gate count changed")
        depths = row.get("depths")
        if depths is not None:
            if not isinstance(depths, list) or not depths or any(natural(d, n + 1) == 0 for d in depths):
                raise ValueError("invalid depths")
        pre = values(row, "gates_before_clamp", n)
        grad = values(row, "gate_gradient", n)
        m = values(row, "first_moment", n)
        for i, counter in enumerate(counters):
            if last_step is not None and step != last_step + 1:
                counter.streak = 0
            active = None if depths is None else any(trained(i, d, window) for d in depths)
            counter.update(value=gates[i], floor=floor, exposed=active, pre=pre[i],
                           grad=grad[i], first_moment=m[i], tolerance=tolerance)
        last_step = step
    if not counters:
        raise ValueError("no gate observations")
    return dict(step=last_step, window=window, floor=floor, tolerance=tolerance,
                slots=[asdict(c) for c in counters], carry_ppm=carry(map(ppm, gates)))


def records(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    else:
        data = json.loads(path.read_text(encoding="utf8"))
        yield from data["rows"] if isinstance(data, dict) else data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--floor", type=float, default=0.06)
    parser.add_argument("--window", type=int, default=2, help="last N visits, zero for full backpropagation")
    parser.add_argument("--tolerance", type=float, default=1e-7)
    args = parser.parse_args()
    result = inspect(records(args.path), args.floor, args.window, args.tolerance)
    print(json.dumps(result, indent=2, allow_nan=False))
