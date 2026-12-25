# Primitive polynomial pseudo-remainder and content certificate
The annotated Rattle source establishes the bounded integer coefficient relation
for a signed coefficient pair represented with offset 64 and positive leading
coefficients in 1..32. The result uses offset 4096. The leading term cancels
exactly; a separate predicate checks positive-divisor content-division
certificates by exact multiplication. The same source produced an accepted
theorem, MIR typing and native verdict exit 42; three deliberately false source
variants were rejected.

The independent Python arbitrary-precision driver computes primitive
pseudo-remainders and compares their monic GCD with extended rational Euclidean
division. It checks strict degree descent, exact evaluated identities, primitive
content division, exact divisibility and Bézout certificates. The 1,800 seeded
examples reach degree 11; 15,710 pseudo-remainder steps, 109,970 evaluation
identities and 1,800 Bézout certificates passed, with altered-step and Bézout
controls rejected. This is finite differential evidence, not a formal proof
of the Python driver or the whole arbitrary-degree GCD algorithm. The native
theorem is for represented bounded arithmetic only, not unbounded integer
allocation or all of mathematics. Reproduce the oracle with python3 oracle.py.
See progress.json for the exact theorem, typing, verdict and rejection receipt.
