# SPDX-License-Identifier: Apache-2.0
"""Version-independent bit-pattern oracle for a native compiled Rattle probe."""
import json
import random
import struct
import subprocess
import sys
from pathlib import Path


def oracle_encode(bits):
    sign, magnitude = divmod(bits, 1 << 31)
    if magnitude > 0x7f800000:
        payload = magnitude // 65536 % 128
        return 0x7f80 | 0x40 | payload | (sign << 15)
    lower = magnitude // 65536
    upper = lower + 1
    # Independent distance formulation; upper adjacent code represents infinity
    # at the finite range's overflow threshold. Never used for exact infinity.
    chosen = min((lower, upper), key=lambda v: (abs(v * 65536 - magnitude), v % 2))
    return (sign << 15) | chosen


def main():
    probe = str(Path(sys.argv[1]).resolve())
    seed = 20261222
    rng = random.Random(seed)
    samples = 200000
    raw = bytearray()
    counts = [0] * 4
    expected = bytearray()
    for high in range(65536):
        for action in (1, 3):
            raw.extend(struct.pack("<BI", action, high))
            expected.extend(struct.pack("<I", high * 65536))
            counts[action] += 1
        for low in (0, 1, 32767, 32768, 32769, 65535):
            bits = (high << 16) + low
            ans = oracle_encode(bits)
            for action in (0, 2):
                raw.extend(struct.pack("<BI", action, bits))
                expected.extend(struct.pack("<I", ans))
                counts[action] += 1
    for _ in range(samples):
        bits = rng.getrandbits(32)
        ans = oracle_encode(bits)
        for action in (0, 2):
            raw.extend(struct.pack("<BI", action, bits))
            expected.extend(struct.pack("<I", ans))
            counts[action] += 1
    actual = subprocess.run([probe], input=raw, capture_output=True, check=True, timeout=90).stdout
    if len(actual) != len(expected):
        raise AssertionError(f"wrong bytes: {len(actual)} != {len(expected)}")
    if actual != expected:
        i = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b) // 4
        op, arg = struct.unpack_from("<BI", raw, i*5)
        a, b = (struct.unpack_from("<I", p, i*4)[0] for p in (actual, expected))
        raise AssertionError(f"operation {op}, input {arg:#010x}: native {a:#010x} != oracle {b:#010x}")
    # Record integrity: refuse a short record and unknown opcode.
    for bad in (b"\0\1", bytes([0xff, 0, 0, 0, 0])):
        r = subprocess.run([probe], input=bad, capture_output=True, timeout=10)
        assert r.returncode != 0 and not r.stdout
    print(json.dumps({"seed": seed, "random_patterns": samples,
                      "bit_encode": counts[0], "bit_decode": counts[1],
                      "typed_encode": counts[2], "typed_decode": counts[3],
                      "checked": sum(counts), "negative_wire_checks": 2}))


if __name__ == "__main__":
    main()
