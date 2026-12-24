# Restricted optimiser IR admission
Source-only research artifact, not production deployment. The strict C model
checks input types, exact preprocessing envelope, pointer restrictions, scalar
types, exact index loop shape, and records an ordered expression tree matching
the restricted NumPy model. Its independent controls reject 14 altered source
forms, 10 admitted by the earlier weaker parser. This does not verify arbitrary
C, compiler lowering, floating-point libraries, or foreign memory semantics.

The runtime graph evaluator matches 11,844 independent scalar FP32 reference
words across 48 seeded cases; all 13 malformed-buffer/domain/overflow controls
were refused without input mutation. NumPy 2.2.6 was used. These are actual
in-memory reference checks, not a native Rattle or C execution result.

The factored-state model counts logical optimizer state for 2D weights; 34,848
exact count checks and independent rank-one reconstruction examples distinguish
exactness from approximate second-moment reconstruction. The included annotated
Rattle source and false control are **staged, not theorem/MIR/native qualified**.
No claim of memory traffic, convergence, model quality, or production improvement.

Reproduce in each directory: test.py (pycparser 3.00); verify.py (NumPy 2.2.6);
oracle.py (Python standard library). All inputs are synthetic and contained in
this artifact. No private model weights, data, credentials, or machine details.
