"""Compare ordered scatter against NumPy and reject malformed inputs and records."""
from pathlib import Path
from copy import deepcopy
import argparse
import json
import numpy as np

from check_results import check, HERE
from ordered_scatter import load


def require(value):
    if not value:
        raise AssertionError("verification failed")


def rejects(exc, action, *args):
    try:
        action(*args)
    except exc:
        return
    raise AssertionError("bad input accepted")


def verify(kernels):
    rng = np.random.default_rng(20261226)
    cases = words = rejected = 0
    for rows in (1, 3, 64, 256, 1000):
        for cols in (1, 7, 64, 256):
            for n in (1, 5, 512, 4096):
                for zero in (True, False):
                    ids = rng.integers(0, rows, size=n).astype(np.uint32)
                    if n > 4:
                        ids[:n // 2] = ids[0]
                    data = rng.normal(size=(n, cols)) * rng.choice([1e-6, 1., 1e6], size=(n, 1))
                    src = data.astype(np.float32)
                    init = np.zeros((rows, cols), np.float32)
                    if not zero:
                        init[:] = rng.normal(0, 3, init.shape)
                    expected = init.copy()
                    np.add.at(expected, ids.astype(np.int64), src)
                    for add in kernels:
                        actual = init.copy()
                        require(add(actual, ids, src) is actual)
                        require(actual.tobytes() == expected.tobytes())
                        words += actual.size
                    cases += 1
    for add in kernels:
        dst = np.ones((8, 4), np.float32)
        src = np.ones((5, 4), np.float32)
        ids = np.arange(5, dtype=np.uint32)
        readonly = dst.copy()
        readonly.flags.writeable = False
        misaligned = np.ndarray(src.shape, np.float32, buffer=bytearray(src.nbytes + 1), offset=1)
        for args in [
            (dst, np.array([0, 1, 2, 3, 8], np.uint32), src),
            (dst, np.array([0, 1, 9, 2, 3], np.uint32), src),
            (dst, np.array([0, 1, 2**32 - 1, 2, 3], np.uint32), src),
            (dst, np.array([0, 1, 2**32 + 1, 2, 3], np.uint64), src),
            (dst, np.array([0, 1, -1, 2, 3]), src),
            (dst, ids[:0], src[:0]), (dst, ids, src[:3]),
            (dst, ids, src[:, ::-1]), (dst, ids, src.astype(float)),
            (dst, ids.astype(float), src), (readonly, ids, src),
            (dst, ids, dst[:5]), (dst, dst.view(np.uint32).ravel()[:5], src),
            (dst, src.view(np.uint32).ravel()[:5], src), (dst, ids, misaligned),
        ]:
            rejects((TypeError, ValueError, IndexError), add, *args)
            require(np.all(dst == 1) and np.all(readonly == 1))
            rejected += 1
        # Non-associative cancellation and signed, non-contiguous indices.
        d = np.zeros((2, 1), np.float32)
        add(d, np.ones(6, np.int64)[::2], np.array([[2**26], [-2**26], [1]], np.float32))
        require(d[1, 0] == 1 and d[0, 0] == 0)
    return dict(cases=cases, compared_words=words, malformed_rejected=rejected)


def check_receipts():
    rows = [json.loads(s) for s in (HERE / "training.ndjson").read_text().splitlines()]
    expected = json.loads((HERE / "expected.json").read_text())
    check(rows, expected)
    rejects(ValueError, check, rows[:-1], expected)
    rejects(ValueError, check, rows + rows[:1], expected)
    for field, change in [("steps", 767), ("loss", {}), ("state_sha", "wrong"),
                          ("seconds", float("nan")), ("scatter_seconds", -1)]:
        altered = deepcopy(rows)
        altered[-1][field] = change
        rejects(ValueError, check, altered, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "build")
    parser.add_argument("--c-only", action="store_true")
    args = parser.parse_args()
    arms = ["c"] if args.c_only else ["c", "rattle"]
    check_receipts()
    print(json.dumps(dict(arms=arms, receipt_mutations_rejected=7,
                          **verify([load(args.directory, arm) for arm in arms]))))
