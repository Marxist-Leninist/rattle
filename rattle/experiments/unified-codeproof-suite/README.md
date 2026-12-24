# Rattle codeproof research suite
One-source implementation + theorem contracts. Proof receipt links mathematically
annotated source to actual theorem, MIR typing and native verdict. Scope and
external assumptions remain explicit; no separate implementation substituted.
Use `prove-one.py module` with compatible pinned Rattle compiler and checked
logic; run in an isolated resource-capped process. The listed staged modules
have not yet been natively qualified. The verified directory contains discovery, stability, hardware boundary, shared/local hybrid and production transfer modules with actual prior theorem/MIR/native verdict and named rejected mutants (progress receipts included). The production checkpoint mutant is separately reconciled against its exact rejected obligation and an explicit independent counterexample; the original runner rejected a diagnostic wording mismatch. Sampling tests and
closed-form finite rational oracles are prefilters, not proofs.
No claim of mathematical novelty, general AdamW convergence, whole compiler or
OS correctness, independent sampling having occurred, or actual hardware
effects inferred from model flags. The remaining staged modules are proposals
that require actual theorem checking and named negative controls.

The production rate gate is not a deployed optimiser: measured curvature, warm
moments, matched replay, saved checkpoint and held-out quality remain host
obligations. The public source contains no live training data.
