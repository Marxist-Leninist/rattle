"""Functional Python/C ABI tests of the unproved shared object."""
from ctypes import CDLL, c_uint32, c_uint64
from itertools import product
from pathlib import Path
import random
import sys

max_u32 = (1 << 32) - 1


class ScalarFFI:
    def __init__(self, library_path):
        self._lib = CDLL(str(Path(library_path).resolve(strict=True)))
        self._sum = self._lib.rattle_ffi_v1_sum4
        self._sum.argtypes = [c_uint32] * 4
        self._sum.restype = c_uint64

    def sum4(self, a, b, c, d):
        values = (a, b, c, d)
        if any(type(x) is not int for x in values):
            raise TypeError("sum4 requires four built-in integers")
        if any(not 0 <= x <= max_u32 for x in values):
            raise ValueError("sum4 arguments must fit uint32")
        return self._sum(*values)


def main():
    scalar = ScalarFFI(sys.argv[1])
    edge = (0, 1, (1 << 31) - 1, 1 << 31, max_u32 - 1, max_u32)
    rnd = random.Random(1639)
    cases = [*product(edge, repeat=4)]
    cases.extend(tuple(rnd.getrandbits(32) for _ in range(4)) for _ in range(4096))
    for values in cases:
        if scalar.sum4(*values) != sum(values):
            raise AssertionError("wrong foreign-call result for %r" % (values,))
    negative = 0
    for slot in range(4):
        for bad, expected in ((-1, ValueError), (max_u32 + 1, ValueError),
                              (True, TypeError), (1.0, TypeError), ("1", TypeError)):
            values = [0] * 4
            values[slot] = bad
            try:
                scalar.sum4(*values)
            except expected:
                negative += 1
            else:
                raise AssertionError("accepted out-of-contract input: %r" % (values,))
    print(f"PASS python C-ABI calls={len(cases)} wrapper_rejections={negative}")


if __name__ == "__main__":
    main()
