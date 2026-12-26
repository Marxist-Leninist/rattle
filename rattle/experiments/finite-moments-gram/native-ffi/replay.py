# SPDX-License-Identifier: Apache-2.0
"""Capture the pinned Python oracle's exact inputs and replay them through the checked image."""
from collections import Counter
from contextlib import redirect_stdout
from fractions import Fraction
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
from types import ModuleType

from binding import ARITY, MAX_U64, Moments

ROOT = Path(__file__).resolve().parent.parent
SOURCE = "0d3f9b9e78a269751d4b9fa9c1f3743464ea10b3e200eba7cebf8b46028a6f46"
EXPECTED = "ea9007a41135fb7aedb176893726a3d5780ab30b7d8e717c0c23e9b5fdca2cbe"


def pinned(name, digest):
    data = (ROOT / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f"Changed oracle input {name}")
    return data


def corpus():
    if not __debug__:
        raise RuntimeError("Python assertions are required")
    oracle = ModuleType("original_oracle")
    exec(compile(pinned("oracle.py", SOURCE), "oracle.py", "exec"), vars(oracle))
    cases = []
    cross = oracle.cross

    def observe(a, b):
        cases.append((a, b))
        return cross(a, b)

    # run() calls cross once per pair. No independent RNG or duplicate case generator.
    oracle.cross = observe
    buf = StringIO()
    with redirect_stdout(buf):
        oracle.run()
    oracle.cross = cross
    expected = json.loads(pinned("oracle.json", EXPECTED))
    assert json.loads(buf.getvalue()) == expected
    assert expected.pop("native_rattle_executed") is False
    assert len(cases) == expected["vector_pairs"] == 17828
    return oracle, cases, expected


def check_pair(m, oracle, a, b, counts):
    n = len(a)
    mx, my = m.fold(a), m.fold(b)
    assert (mx, my) == (oracle.moments(a), oracle.moments(b))
    assert m.scatter_nonnegative(*mx) == m.scatter_nonnegative(*my) == 1
    dx, dy = m.scatter_numerator(*mx), m.scatter_numerator(*my)
    prod = m.product(a, b)
    assert prod == sum((x + 256) * (y + 256) for x, y in zip(a, b))
    args = (n, mx[1], my[1], prod)
    sign, size = m.covariance_sign(*args), m.covariance_magnitude(*args)
    direct = oracle.pairwise(a, b)
    assert sign == (1 if direct > 0 else 2 if direct < 0 else 0)
    assert size == abs(direct)
    c = (0, 1, -1)[sign] * size
    assert dx == oracle.pairwise(a, a) and dy == oracle.pairwise(b, b) and c == direct
    counts["pairwise_scatter_covariance"] += 3
    assert m.gram_psd_gate(dx, dy, size) == 1
    counts["gram_psd"] += 1
    if n:
        denom = m.population_denominator(n)
        assert denom == n * n
        assert Fraction(dx, denom) == oracle.variance(a)
        assert Fraction(c, denom) == oracle.covariance(a, b)
        counts["rational_population"] += 2
    if n >= 2:
        denom = m.sample_denominator(n)
        assert denom == n * (n - 1)
        assert Fraction(dx, denom) == oracle.variance(a, True)
        counts["rational_sample"] += 1
    for i in sorted({0, n, n // 2}):
        left, right = m.fold(a[:i]), m.fold(a[i:])
        assert left == oracle.moments(a[:i]) and right == oracle.moments(a[i:])
        assert m.merge(left, right) == mx
        counts["merge_moments"] += 1
        na, sa, _ = left
        nb, sb, _ = right
        if na and nb:
            da, db = m.scatter_numerator(*left), m.scatter_numerator(*right)
            assert na * nb * dx == n * (nb * da + na * db) + (nb * sa - na * sb) ** 2
            counts["merge_scatter_identity"] += 1
    assert m.gram_psd_gate(dx, dy, dx + dy + 1) == 0
    counts["impossible_gram_control"] += 1
    assert dx + 1 != oracle.pairwise(a, a)
    counts["scatter_off_by_one_control"] += 1
    counts["vector_pairs"] += 1


def rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError((fn, args))


def controls(m):
    assert m.covariance_numerator([1, 2, 3], [5, 3, 1]) == -12
    assert m.covariance_numerator([1, 2, 3], [1, 2, 3]) == 6
    assert m.covariance_numerator([], []) == 0
    assert m.fold([256] * 64) == (64, 32768, 16777216)
    assert m.product([256] * 64, [256] * 64) == 16777216
    assert m.gram_psd_gate(*(3 * [1 << 30])) == 1
    before = m.calls.copy()
    for bad in [True, -1, 1.5, 1 << 64]:
        rejects(m.append_count, bad)
    rejects(m.append_count)
    rejects(m.append_count, 1, 2)
    for v in [[True], [0.5], [-257], [257], [0] * 65]:
        rejects(m.fold, v)
    rejects(m.product, [0], [])
    assert m.calls == before
    for name, arity in ARITY.items():
        for j in range(arity):
            args = [2] * arity
            args[j] = MAX_U64
            rejects(getattr(m, name), *args)
    for fn, args in [
        (m.append_count, [64]), (m.append_sum, [32257, 0]), (m.append_sum, [0, 513]),
        (m.append_square_sum, [16515073, 0]), (m.append_product_sum, [0, 0, 513]),
        (m.merge_count, [62, 3]), (m.merge_sum, [32768, 1]),
        (m.merge_square_sum, [16777216, 1]), (m.scatter_numerator, [2, 3, 4]),
        (m.population_denominator, [0]), (m.sample_denominator, [0]), (m.sample_denominator, [1]),
        (m.gram_psd_gate, [1, 1, (1 << 30) + 1]),
    ]:
        rejects(fn, *args)
    return sum(m.calls.values()) - sum(before.values())


def main(library):
    oracle, cases, expected = corpus()
    m = Moments(library)
    counts = Counter()
    digest = hashlib.sha256()
    for i, (a, b) in enumerate(cases):
        digest.update((json.dumps([a, b], separators=(",", ":")) + "\n").encode())
        try:
            check_pair(m, oracle, a, b, counts)
        except Exception as err:
            raise RuntimeError(f"Failed at case {i}: {a}, {b}") from err
    assert digest.hexdigest() == "7dd9bd6ede328a2a554b3a439ea3791185bd30f9e4e0e8336f35c7b0bcf6400e"
    assert m.scatter_nonnegative(2, 3, 4) == 0 and m.gram_psd_gate(1, 1, 2) == 0
    # The original run enumerates the candidates. This necessary check still accepts.
    assert m.scatter_nonnegative(2, 1, 2) == 1 and m.scatter_numerator(2, 1, 2) == 3
    counts["nonrealizability_control"] += 1
    assert dict(counts) == expected and set(m.calls) == set(ARITY)
    calls = m.calls.copy()
    invalid = controls(m)
    print(json.dumps({"oracle_py_sha256": SOURCE, "oracle_json_sha256": EXPECTED,
                      "ordered_pairs_jsonl_sha256": digest.hexdigest(), "counts": counts,
                      "native_calls_by_symbol": calls, "native_calls": sum(calls.values()),
                      "extra_calls": sum(m.calls.values()) - sum(calls.values()),
                      "extra_native_rejections": invalid, "pair_mismatches": 0}, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
