# SPDX-License-Identifier: Apache-2.0
"""Replay the original signed corpus, comparing scalar FFI, Gram and real witnesses."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from exact import Samples, check_samples, samples

if not __debug__:
    raise RuntimeError("assertions required")
ffi, image = [Path(v).resolve() for v in sys.argv[1:]]
pinned = { "binding.py": "239ecb35f67e83af5d0d98576af4e84afdc331fdaceaf9acff3c737765b9cbc0", "replay.py": "1742aa014e98c48f6b7039c98b1655d69aacafcf633eb1c78b055af120d7c11c" }
for name, digest in pinned.items():
    if sha256((ffi / name).read_bytes()).hexdigest() != digest:
        raise RuntimeError("unrecognised FFI source")
if sha256(image.read_bytes()).hexdigest() != "7d2a053781579d80979f07c676af298f187bb1a28e1444b1db4187dfcaf9ff76":
    raise RuntimeError("unrecognised image")
sys.path.insert(0, str(ffi))
from binding import Moments
from replay import corpus

native = Moments(str(image))
_, cases, _ = corpus()
counts = Counter()
for x, y in cases:
    n, sx, xx = native.fold(x)
    m, sy, yy = native.fold(y)
    xy = native.product(x, y)
    assert n == m == len(x) == len(y)
    a, b = sx - 256*n, sy - 256*n
    # Convert the six shifted totals back to the original signed coordinates.
    xx -= 512*a + n*65536
    yy -= 512*b + n*65536
    xy -= 256*(a+b) + n*65536
    assert (a, b, xx, xy, yy) == (sum(x), sum(y), sum(t*t for t in x),
                                 sum(t*u for t, u in zip(x, y)), sum(u*u for u in y))
    cert = samples(n, (a,b), ((xx,xy),(xy,yy)))
    assert isinstance(cert, Samples)
    assert check_samples(n, (a,b), ((xx,xy),(xy,yy)), cert)
    counts["rank_" + str(len(cert.scales))] += 1
    assert not check_samples(n, (a,b), ((xx,xy+1),(xy+1,yy)), cert)
    counts["changed_cross_terms_rejected"] += 1
print(json.dumps({"counts": dict(counts), "pairs": len(cases),
                  "script": sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2))
