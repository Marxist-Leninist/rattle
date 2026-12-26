# SPDX-License-Identifier: Apache-2.0
"""Checked C ABI for finite signed integer moments, on Linux x86-64."""
from collections import Counter
from ctypes import CDLL, c_uint64
from pathlib import Path

MAX_U64 = (1 << 64) - 1
ARITY = {
    "append_count": 1, "append_sum": 2, "append_square_sum": 2, "append_product_sum": 3,
    "merge_count": 2, "merge_sum": 2, "merge_square_sum": 2,
    "scatter_nonnegative": 3, "scatter_numerator": 3,
    "population_denominator": 1, "sample_denominator": 1,
    "covariance_magnitude": 4, "covariance_sign": 4, "gram_psd_gate": 3,
}


def shifted(vector):
    xs = tuple(vector)
    if len(xs) > 64 or any(type(x) is not int or not -256 <= x <= 256 for x in xs):
        raise ValueError("expected up to 64 integers in [-256, 256]")
    return tuple(x + 256 for x in xs)


class Moments:
    """Load a trusted moments.so produced by build.py. All scalar results are integers."""

    def __init__(self, library):
        self._lib = CDLL(str(Path(library).resolve(strict=True)))
        self.calls = Counter()
        for name, count in ARITY.items():
            setattr(self, name, self._bind(name, count))

    def _bind(self, name, count):
        function = getattr(self._lib, "ffi_" + name)
        function.argtypes = [c_uint64] * count
        function.restype = c_uint64

        def checked(*args):
            # ctypes silently truncates large Python integers. Validate before conversion.
            if len(args) != count or any(type(x) is not int or not 0 <= x <= MAX_U64 for x in args):
                raise ValueError(f"{name} takes {count} unsigned 64-bit integers")
            result = function(*args)
            self.calls[name] += 1
            if result == MAX_U64:
                raise ValueError(f"{name} outside its arithmetic domain")
            return result
        return checked

    def fold(self, vector):
        """Return count, sum and sum of squares of the shifted observations."""
        n = s = q = 0
        for x in shifted(vector):
            n = self.append_count(n)
            s = self.append_sum(s, x)
            q = self.append_square_sum(q, x)
        return n, s, q

    def merge(self, left, right):
        n, s, q = left
        m, t, r = right
        return self.merge_count(n, m), self.merge_sum(s, t), self.merge_square_sum(q, r)

    def product(self, a, b):
        """Sum shifted cross-products. Empty inputs are permitted."""
        xs, ys = shifted(a), shifted(b)
        if len(xs) != len(ys):
            raise ValueError("paired vectors must have equal length")
        total = 0
        for x, y in zip(xs, ys):
            total = self.append_product_sum(total, x, y)
        return total

    def covariance_numerator(self, a, b):
        """Return n times the centred cross-product sum, with its sign."""
        n, s, _ = self.fold(a)
        _, t, _ = self.fold(b)
        args = n, s, t, self.product(a, b)
        sign = self.covariance_sign(*args)
        return (0, 1, -1)[sign] * self.covariance_magnitude(*args)
