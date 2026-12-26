# SPDX-License-Identifier: Apache-2.0
"""Cross-check scalar Rattle exports against signed reference formulas."""
import ctypes as C
import itertools
import json
from pathlib import Path
import random
import sys

if not __debug__:
    raise RuntimeError("assertions required")
lib = C.CDLL(str(Path(sys.argv[1]).resolve()))
key, beta, pos, neg = lib.first_key, lib.beta25_num, lib.route_pos, lib.route_neg
key.argtypes = [C.c_uint32] * 2
beta.argtypes = [C.c_uint8] * 2
pos.argtypes = neg.argtypes = [C.c_uint8] * 4
for fn in (key, beta, pos, neg):
    fn.restype = C.c_uint32

windows = mixes = components = logits = ranks = 0
for layer in [*range(32), 2**32-1]:
    for token in [*range(4096), 2**32-1]:
        first = key(layer, token)
        size = token + 1 if (layer + 1) % 4 == 0 else min(1024, token + 1)
        assert 0 <= first <= token and token - first + 1 == size
        windows += 1
for a, b in itertools.product(range(256), repeat=2):
    value = beta(a, b) - 512
    assert value == 3 * (a - 128) + (b - 128)
    mixes += 1


def term(x, p, w, d):
    global components
    v = pos(x, p, w, d) - neg(x, p, w, d)
    assert v == (w - 128) * (x - 128) + (d - 128) * (x - p)
    components += 1
    return v


for args in itertools.product([0, 1, 127, 128, 129, 254, 255], repeat=4):
    term(*args)

rng = random.Random(20261226)


def vector():
    return [rng.randrange(256) for _ in range(768)]


# Identical parameters for each pass. Zero delta at the first pass.
experts = [(vector(), vector()) for _ in range(16)]
for depth in (1, 2, 4, 6):
    prev = None
    for _ in range(depth):
        x = vector()
        if prev is None:
            prev = x
        for use_delta in (False, True):
            actual, expected = [], []
            for w, dw in experts:
                d = dw if use_delta else [128] * len(x)
                actual.append(sum(term(*args) for args in zip(x, prev, w, d)))
                direct = sum((a-128)*(b-128) for a, b in zip(x, w))
                if use_delta:
                    direct += sum((a-b)*(c-128) for a, b, c in zip(x, prev, dw))
                expected.append(direct)
                logits += 1
            assert actual == expected
            for k in (1, 2, 4):
                assert sorted(range(16), key=lambda i: (-actual[i], i))[:k] == sorted(
                    range(16), key=lambda i: (-expected[i], i))[:k]
                ranks += 1
        prev = x
print(json.dumps(dict(window_checks=windows, all_byte_mixes=mixes, signed_components=components,
                      logits=logits, top_k_comparisons=ranks, errors=0), sort_keys=True))
