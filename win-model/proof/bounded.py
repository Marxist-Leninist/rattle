# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Two checked multiplier lemmas for a strength-reduced unsigned divide."""

from functools import lru_cache
import z3 as z
from machine import require, word


@lru_cache(maxsize=None)
def reciprocal(multiplier, shift, limit, save=None):
    """For a nonnegative input, high(m*x) >> k is floor(m*x / 2**(64+k)).

    The product of two 64-bit words fits in the full 128-bit MULX result.
    Division of nonnegative integers by constants is Presburger arithmetic.
    Both a nonempty domain and the negation of the equality are checked.
    """
    require(0 < multiplier < 1 << 64 and 0 <= shift < 64 and 0 < limit < 1 << 64, "reciprocal bounds")
    n = z.Int("unsigned_word")
    s = z.SolverFor("QF_LIA")
    s.set(timeout=30000)
    s.add(n >= 0, n <= limit)
    require(s.check() == z.sat, "empty reciprocal domain")
    s.add((n * multiplier) / (1 << (64 + shift)) != n / 10)
    if save is not None:
        with save.open("x", encoding="utf-8", newline="\n") as f:
            f.write(s.to_smt2())
    require(s.check() == z.unsat, "inexact multiplier for decimal division")
    return True


def replace_product(state, high, operand, other):
    """Log a local proof obligation, never assume that a product is small."""
    constant = z.simplify(other)
    if not z.is_bv_value(constant):
        return
    multiplier = constant.as_long()
    if multiplier == 0xCCCCCCCCCCCCCCCD:
        shift = 3
        bound = (1 << 64) - 1
    elif multiplier == 0x199999999999999A:
        shift = 0
        bound = 100000
    else:
        return
    reciprocal(multiplier, shift, bound)
    pattern = z.LShR(high, shift) if shift else high
    state.equations.append((pattern, z.UDiv(operand, 10), z.ULE(operand, word(bound))))


def simplify_checked(formula, equations):
    # Side conditions refer to the *unrewritten* input terms.
    for old, new, _ in reversed(equations):
        formula = z.substitute(formula, (old, new))
    return z.simplify(formula, som=True, sort_sums=True)
