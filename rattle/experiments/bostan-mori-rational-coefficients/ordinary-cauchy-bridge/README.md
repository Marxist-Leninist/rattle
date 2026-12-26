# Bostan–Mori: exact conventional odd Cauchy coefficient theorem

This is an additive proof extending the earlier endpoint recurrence, not replacing it. Let A and B be arbitrary finite lists of exact rational polynomial coefficients (zero extended), with k=2n+1 for any natural n. The conventional odd coefficient is

    [x^k] A(x) B(-x) = sum_{j=0}^k (-1)^j A[k-j] B[j].

The actual AnTT checker accepted `alternating_sum`: start j=0, descend the A index from k to 0, increase j by 1, and alternate sign. Every term appears once. The proof `alternating_to_pairs` groups adjacent consecutive terms by induction, `paired_to_buckets` regroups the two signed parities using a checked rational negation-of-sum law and associativity/commutativity, and `direct_bridge` formally identifies both conventional parity enumerations with the previously checked endpoint-recursive bucket. The index theorem `idx_closed` proves exactly a+2n; `indexed_snoc` isolates the last term (the odd-j endpoint), and `indexed_shift` proves simultaneous head-removal/index-shift, including zero extension and arbitrary offsets. This removes the previous specific gap between the ordinary finite sum and the endpoint definition.

The final checked theorem `ordinary_odd_cancellation q n` states that for every finite rational list Q and every natural n the conventional fully signed sum at k=2n+1 equals zero. Thus Q(x)Q(-x) has zero odd coefficients, not just a recursively defined certificate having zero. The rational field law `neg_sum` is actually proved using the existing rational quotient induction and algebra, rather than asserted as an axiom. Negative/nonintegral and empty coefficient lists are covered. This does not yet prove the full formal-series denominator-unit/inversion/numerator extraction steps of Bostan–Mori.

## Evidence and reproduction

The existing checked one-core 4GiB VAS closure accepted theorem and typing and produced a scoped no-foreign-axiom native verdict. The native main only returns constant 42; disassembly shows mov eax,42;ret. No actual native rational arithmetic or speed is claimed. Source theorem scope is distinct from compiler, backend and OS correctness.

Four concrete wrong recurrences trigger actual proof type mismatches: stride1, wrong parity, failure to alternate sign, and omitted negation. Separate direct Fraction counterexamples show expected10→8 for wrong stride, expected4→6 for wrong odd parity of distinct A,B, and expected0→4 for both sign errors. Exact prior source and intermediate qualified direct-parity stage retained. Two initial parser-only failures (import placement, tactic syntax) are documented, not counted as mathematical controls.

Independent exact direct double-loop oracle checked 1,306 list pairs, 19,216 odd degrees, 38,432 parity-index bucket values, 38,432 recursive bucket values, 19,216 alternating/19,216 paired sums, 9,683 Q=Q cancellations, and 5,224 arbitrary offset cases each for enumeration, snoc, simultaneous shift; including 4096-bit magnitudes. All outputs match; wrong-stride 16,420, wrong-parity 6,956, wrong-sign 13,796, missing-negation 7,294 differing cases confirm discriminatory controls. This is an independent finite reference check; the machine theorem's quantifiers are arbitrary finite lists and natural indices.

Set RATTLE_CLOSURE_DIR to the pinned checked closure and run bash verify.sh, then python3 oracle.py. Portable script only parametrizes closure and repeats the exact negative checks. No binaries distributed. The original prior declaration bodies are unchanged, with additional imports above them. See receipt for exact hashes. No performance claim.
