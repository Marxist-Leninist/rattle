# Signed linear and quadratic algebra qualification

Both annotated native Rattle sources passed theorem, MIR typing, and native verdict (42). Six deliberately incorrect variants failed named obligations.

Linear: bounded signed offset encoding, determinant zero and sign and rank-sensitive classification. Independent exact Fraction Gaussian elimination/Cramer/parametric nullspace oracle covers 19,721 cases, including 16,389 unique, 2753 inconsistent, 578 rank-one free and one rank-zero free. The theorem checks the bounded classification, not the entire Python general solver.

Quadratic: bounded degree and discriminant classification. Independent exact algebraic-pair oracle covers 4,913 signed coefficient triples, including 4,624 quadratic cases and rational, irrational, repeated and nonreal roots. Both roots substituted and Vieta checked, deliberately shifted pairs refused. The theorem is bounded and not proof of arbitrary precision or of every closed form.

Reproduce native theorem, MIR typing and verdict using main.rt and Lib.antt in each subdirectory; mutants must fail. Independent Python standard-library oracle.py reproduces finite checks. Qualification JSON records actual artifact hashes, resource readings and named negative obligations. Source only, no model weights or machine details.
