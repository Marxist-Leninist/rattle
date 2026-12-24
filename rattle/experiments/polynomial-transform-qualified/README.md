# Bounded polynomial transforms and rational domain admission

Rattle same-source contracts cover nonnegative bounded monomial differentiation (c*k), integration of a linear polynomial evaluated with denominator 12, middle coefficient of a product of linear polynomials, and rational equality by cross-products with an explicit zero-denominator refusal. The theorem, MIR typing and native verdict exit 42 passed; three independent deliberately altered native implementations were rejected. See progress.json for checked output hashes and time.

The separate exact Fraction oracle covers signed rational degree-one polynomial products: 250,563 exact independent evaluations, all 250,563 altered-middle-coefficient evaluations rejected; 13,416 integral monomial coefficient/inverse-derivative identities and all 13,416 altered cases rejected. Run python3 oracle.py, using only the standard library.

The signed rational oracle is separate from the bounded unsigned native theorem: this is not a proof of arbitrary polynomial ASTs, arbitrary precision, all integral classes, or the entire interpreter. Native workflow is Rattle theorem -> typing -> verdict with pinned RattleLinuxHost and Lib.antt, and each mutant must be checked by theorem and rejected. No compiled artifacts included.
