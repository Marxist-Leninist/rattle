# SPDX-License-Identifier: Apache-2.0
"""Enumerate all strict ranks and barrier settings, then emit closed Rattle checks."""
from itertools import permutations, product


def generate():
    names = ("issue_state", "visible_state", "read_pending",
             "issue_pending", "visible_pending", "read_state")
    rows, stats = [], {}
    for fs, fw in product((False, True), repeat=2):
        mode = str(int(fs)) + str(int(fw))
        counts = [0, 0, 0, 0]
        for order in permutations(names):
            positions = [order.index(name) for name in names]
            i, a, d, j, b, c = positions
            if not (i < a and i < d and j < b and j < c):
                continue
            if (fs and not a < d) or (fw and not b < c):
                continue
            # Independent replay. A load sees a store only after global visibility.
            state = pending = False
            seen = 0
            for event in order:
                if event == "visible_state":
                    state = True
                if event == "visible_pending":
                    pending = True
                if event == "read_pending" and pending:
                    seen |= 1
                if event == "read_state" and state:
                    seen |= 2
            counts[seen] += 1
            rows.append(dict(ranks=positions, ordered=[fs, fw], outcome=seen))
        stats[mode] = counts
    if stats != {"00": [18,22,22,18], "01": [3,11,11,15], "10": [3,11,11,15], "11": [0,4,4,12]}:
        raise ValueError("unexpected coverage")
    lines = []
    for n in range(0, len(rows), 10):
        lines.extend(["#[total]", f"fn group_{n//10}() -> u8", "    ensures { result ≡ 0 }", "{"])
        for k, row in enumerate(rows[n:n+10]):
            args = ", ".join(str(arg).lower() for arg in row["ranks"]+row["ordered"])
            lines.append(f'    if classify({args}) != {row["outcome"]} {{ return {n+k+1}; }}')
        lines.extend(["    0", "}", ""])
    lines.extend(["#[total]", "fn main() -> u8", "    ensures { result ≡ 0 }", "{"])
    for i in range(len(rows)//10):
        lines.append(f"    if group_{i}() != 0 {{ return {i+1}; }}")
    lines.extend(["    0", "}", ""])
    return "\n".join(lines), dict(fields=names, settings=["sleeper", "waker"],
                                     outcomes=["neither","sleeper","waker","both"],
                                     domain_size=4*720, admissible=len(rows), counts=stats, checks=rows)
