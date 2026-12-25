# Constructive arbitrary finite positive-support probability foundations

The checked AnTT source is not an empirical convergence guarantee. Existing constructive real log/exp and field lemmas, no new axioms. List induction gives:

- sum q log(p/q) <= 0 for finite positive-support q with sum q=1 and subnormalized p, with explicit positive ratios and q*r=p. Zero-q terms are omitted; positive-q zero-p is not a finite KL case.
- finite NELBO = negative log observable likelihood + finite KL, using positive px and posterior component r with joint px*r and normalized q. A complementary normalized posterior assumption is needed to identify this as nonnegative KL.
- positive weighted draw expected log <= log m if q weights sum1 and weighted ratios sum <=1. Equality of that last sum to1 makes m the mean. Not an assertion of exact neural likelihood.

Actual theorem and MIR typing returned 0 using pinned compiler SHA f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0 and existing checked logic. Three deliberately false theorem mutations returned 1: strict KL, wrong NELBO sign, reversed Jensen. Manifest records binary proof hashes, not included generated objects. Reproduce with same checked real/core closure and theorem/typing command as the existing probability-foundations experiment, use LibRealFiniteV6.antt and real_probe.rt.

The separate executable Python toy exact byte comparator sums all normalized EOS token histories, not canonical tokenization alone. It compares finite common observable/denominator bounds with a rational CTMC oracle. Run python3 test_common_bytes.py. No arbitrary neural exact likelihood, no real-world ranking from toy certificates, and hash metadata alone does not validate external certificates.
