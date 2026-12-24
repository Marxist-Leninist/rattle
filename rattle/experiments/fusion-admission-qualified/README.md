# Restricted optimizer fusion admission: native qualification

Same annotated Rattle source now passes theorem, MIR typing and native verdict, with a deliberately incorrect fusion-admission variant rejected. Logical traffic is bounded element count times words times four bytes. Fusion admission is exactly the conjunction of independently supplied pointwise, operation-order, shape, hidden-intermediate and reference-parity flags plus nonincreasing bounded word counts. The theorem does not derive those flags from arbitrary code or prove compiler/FP/foreign-memory correctness.

The parent experimental branch already contains the strict C parser and NumPy ordered-tree comparison with 14 negative source controls, actual 11,844 bit-exact scalar reference words over 48 cases and 13 malformed runtime refusals; those empirical checks are distinct from this bounded theorem. No physical memory, arbitrary-language equivalence, or live trainer improvement claimed.

Reproduce using main.rt and Lib.antt through theorem, typing, verdict; mutant.rt must fail. All synthetic source only, no credentials or machine-specific data.
