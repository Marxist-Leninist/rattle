# SPDX-License-Identifier: Apache-2.0
"""Independent bit-vector specification of total arithmetic with the u64 sentinel."""
from model import word, select


def spec(limits, value, extra="true"):
    bounds = " ".join(f"(bvule {x} {word(k)})" for x, k in zip("abcd", limits))
    return len(limits), select(f"(and {bounds} {extra})", value, word(-1))


def merge(limit):
    # Natural addition, including the carry bit.
    test = f"(bvule (bvadd ((_ zero_extend 1) a) ((_ zero_extend 1) b)) (_ bv{limit} 65))"
    return 2, select(test, "(bvadd a b)", word(-1))


def bit(test):
    return select(test, word(1), word(0))


scatter = (64, 32768, 16777216)
cov = (64, 32768, 32768, 16777216)
nonnegative = "(bvule (bvmul b b) (bvmul a c))"
x, y = "(bvmul a d)", "(bvmul b c)"
sign = select(f"(= {x} {y})", word(0), select(f"(bvult {y} {x})", word(1), word(2)))
magnitude = select(f"(bvule {y} {x})", f"(bvsub {x} {y})", f"(bvsub {y} {x})")
specs = {
    "append_count": spec((63,), f"(bvadd a {word(1)})"),
    "append_sum": spec((32256, 512), "(bvadd a b)"),
    "append_square_sum": spec((16515072, 512), "(bvadd a (bvmul b b))"),
    "append_product_sum": spec((16515072, 512, 512), "(bvadd a (bvmul b c))"),
    "merge_count": merge(64),
    "merge_sum": merge(32768),
    "merge_square_sum": merge(16777216),
    "scatter_nonnegative": spec(scatter, bit(nonnegative)),
    "scatter_numerator": spec(scatter, "(bvsub (bvmul a c) (bvmul b b))", nonnegative),
    "population_denominator": spec((64,), "(bvmul a a)", f"(bvuge a {word(1)})"),
    "sample_denominator": spec((64,), f"(bvmul a (bvsub a {word(1)}))", f"(bvuge a {word(2)})"),
    "covariance_magnitude": spec(cov, magnitude),
    "covariance_sign": spec(cov, sign),
    "gram_psd_gate": spec((1073741824,) * 3, bit("(bvule (bvmul c c) (bvmul a b))")),
}


def query(name, result):
    arity, expected = specs[name]
    decls = "".join(f"(declare-const {r} (_ BitVec 64))\n" for r in "abcd"[:arity])
    return ("(set-logic QF_BV)\n(set-option :timeout 12000)\n" + decls +
            f"(assert (distinct {result} {expected}))\n(check-sat)\n")
