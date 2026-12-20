# SPDX-License-Identifier: Apache-2.0
"""Independent reference table and replayable, closed executable probes."""
from itertools import product
from pathlib import Path
from policy import decide, MAX, REJECT

D = "0000000000000001000000000000000200000000000000030000000000000004"
BASE = dict(target=17, requested_target=17, owner=8, actor=8, generation=5, expected_generation=5,
            phase=4, expected_phase=4, action=5, now=30, expires=31, new_expires=32,
            digest=D, restored_digest=D, size=901, restored_size=901)


def reference(row):
    """A transition table, with explicit conditions for every permissible edge."""
    t, key, owner, who, g, expected, p, pre, op, now, end, lease, d, r, n, m = row
    if not (t == key != 0 and who != 0 and p == pre and g == expected != MAX):
        return REJECT
    live = who == owner and now < end
    early = p in {1, 2, 3, 4}
    saved = len(d) == 64 and n > 0
    checked = saved and d == r and n == m
    table = {
        1: (((p == 0 and owner == 0) or (early and now >= end and owner > 0)) and lease > now, 1),
        2: (live and p == 1 and saved, 2),
        3: (live and p == 2 and checked, 3),
        4: (live and p == 3 and checked, 4),
        5: (live and p == 4 and checked, 5),
        6: (p == 5 and who == owner, 0),
        7: (p == 5 and who == owner, 6),
        8: (p == 6 and who == owner and lease > now, 1),
        9: (early and live, 0),
        10: (early and live and lease > end, p),
    }
    accept, after = table.get(op, (False, REJECT))
    return after if accept else REJECT


def vectors():
    for p, op in product(range(7), range(1, 11)):
        yield f"phase-{p}-action-{op}", dict(BASE, phase=p, expected_phase=p, action=op, owner=8 if p else 0)
    for p in (1, 2, 3, 4, 5, 6):
        for now in (30, 31):
            yield f"competing-{p}-{now}", dict(BASE, actor=12, phase=p, expected_phase=p, action=1, now=now)
    for label, changes in {
        "unknown-action": dict(action=255), "action-zero": dict(action=0),
        "unknown-phase": dict(phase=255, expected_phase=255), "stale-phase": dict(expected_phase=2),
        "empty-owner": dict(owner=0), "empty-actor": dict(actor=0), "foreign": dict(actor=9),
        "bad-target": dict(requested_target=19), "empty-target": dict(target=0, requested_target=0),
        "stale-plan": dict(expected_generation=4), "future-plan": dict(expected_generation=6),
        "bad-restore-size": dict(restored_size=900), "empty-backup": dict(digest=""),
        "empty-restore": dict(restored_digest=""), "both-absent": dict(digest="", restored_digest=""),
        "zero-count": dict(size=0, restored_size=0), "expired": dict(now=31),
        "exhausted": dict(generation=MAX, expected_generation=MAX),
        "highest-id": dict(owner=MAX, actor=MAX, target=MAX, requested_target=MAX, size=MAX, restored_size=MAX),
        "last-tick": dict(now=MAX-1, expires=MAX), "no-future": dict(now=MAX, expires=MAX),
        "stale-complete": dict(phase=5, expected_phase=5, action=6, expected_generation=4),
        "late-complete": dict(phase=5, expected_phase=5, action=6, now=MAX),
        "foreign-complete": dict(phase=5, expected_phase=5, action=6, actor=9),
        "early-renew": dict(action=10, new_expires=31),
        "late-renew": dict(action=10, now=31),
        "bad-repair-lease": dict(phase=6, expected_phase=6, action=8, new_expires=30),
        "reuse": dict(phase=0, expected_phase=0, action=1, owner=0, generation=9, expected_generation=9),
    }.items():
        yield label, dict(BASE, **changes)
    for offset in range(4):
        changed = D[:offset*16] + "ffffffffffffffff" + D[offset*16+16:]
        yield f"bad-word-{offset}", dict(BASE, restored_digest=changed)


def limbs(digest):
    return tuple(int(digest[i:i+16], 16) for i in (0,16,32,48)) if digest else (0,)*4


def generate():
    checks, tests, groups = [], [], []
    for label, row in vectors():
        values = tuple(row.values())
        answer = reference(values)
        if decide(*values) != answer:
            raise AssertionError(label)
        d, r = values[12:14]
        args = values[:12] + (bool(d), bool(r)) + limbs(d) + limbs(r) + values[14:]
        call = ', '.join(str(v).lower() for v in args)
        checks.append(dict(label=label, args=list(values), result=answer))
        tests.append(f"    if decide({call}) != {answer} {{ return {len(checks)}; }}")
    for i in range(0, len(tests), 5):
        groups.append(f"#[total]\nfn group_{i}() -> u8\n    ensures {{ result ≡ 0 }}\n{{\n"
                      + "\n".join(tests[i:i+5]) + "\n    0\n}\n")
    main = ["#[total]", "fn main() -> u8", "    ensures { result ≡ 0 }", "{"]
    main.extend(f"    if group_{i}() != 0 {{ return {i+1}; }}" for i in range(0,len(tests),5))
    main.extend(["    if stale_after_commit(17, 8, 5, 1) { return 247; }",
                 f"    if stale_after_commit({MAX}, {MAX}, {MAX}, 5) {{ return 248; }}",
                 "    if advance(4, 3) != 4 { return 249; }",
                 "    if advance(4, 4) != 5 { return 250; }",
                 f"    if advance({MAX}, {MAX}) != {MAX} {{ return 251; }}", "    0", "}"])
    return "\n".join(groups)+"\n"+"\n".join(main)+"\n", dict(checks=checks)


if __name__ == "__main__":
    path = Path(__file__).with_name("main.rt")
    text = path.read_text()
    start = text.index("#[total]", text.index("pub fn stale_after_commit"))
    path.write_text(text[:start] + generate()[0])
