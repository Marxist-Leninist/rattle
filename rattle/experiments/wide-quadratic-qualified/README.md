# Bounded wide non-monic quadratic common-root classifier

Rattle executable code and mathematical contracts share the same source. This extends positive leading coefficients from 1..4 to 1..32 and signed middle/constant coefficients from -8..8 to -64..64. Cross-scale each pair to equal positive leading coefficient and encode signed scaled coefficients using offset 2048. All represented operations are within u64. The classifier handles the identical proportional case, unequal constants with matching linear terms, and the cross-multiplied common-root witness when linear terms differ. It does not establish a general arbitrary-degree/arbitrary-precision polynomial GCD theorem.

Native theorem, MIR typing and native verdict exit 42 passed. Three intentionally bad contracts/implementations (offset, leading factor and identical-degree classification) were rejected by the theorem checker. The independent exact Fraction Euclidean oracle compared the same 25,194 pairs against both signed and encoded rules, including extremal coefficients and deliberately constructed common roots/proportional cases. There were 21,125 degree-zero, 3,445 degree-one, and 624 degree-two cases, with 3,445 exact root witnesses and 3,445 altered witnesses rejected. Finite tests are additional evidence, not universal proof of the oracle.

No trainer, serving, or production deployment changes.
