# Bostan–Mori: complete one-step finite-prefix rational coefficient extraction

Let P,Q be arbitrary finite lists of exact rational polynomial coefficients, zero extended, with Q(0)≠0. Set

    N(x) = P(x)Q(-x), D(x) = Q(x)Q(-x),
    D_even(t) = Σ D[2i] t^i, N_p(t) = Σ N[2i+p] t^i,
    [x^(2n+p)] P(x)/Q(x) = [t^n] N_p(t)/D_even(t),  p=0 or 1.

This is now a machine-checked one-step coefficient identity at every natural n, not merely a reference test or a scalar bound. The previous checked odd Cauchy cancellation is reused: D has zero odd coefficients, and the exact reduced constant is Q(0)^2, so it is nonzero. The proof treats series as functions ℕ→ℚ and each coefficient product as the finite ordinary Cauchy sum; no convergence or infinite summation interchange is required.

## Three independently accepted stages

1. General even-support convolution decimation (decimate_even, decimate_odd), actual denominator even support and unit property (denominator_even, denominator_unit), and exact finite-prefix uniqueness (unique_prefix). Conditional extraction given the multiplied product equation was initially established.
2. Genuine coefficientwise associative convolution (prod_assoc) by induction and checked addition/scale laws, exact sign-flipped polynomial coefficient-function connection to the earlier conventional alternating enumeration (product_signed_list), and multiplied_identity deriving F·D=N through the needed index from original prefix F·Q=P. The two parity prefix equations and bostan_even_coefficient/bostan_odd_coefficient then formally establish equality with any reduced solution satisfying its finite prefix.
3. Constructive finite-prefix existence (solution_exists): recursively choose each rational coefficient as (target−previous contribution)/constant and prove the update preserves older coefficients. At Q0≠0 the original and reduced quotient prefixes exist and are unique. Final existent_even_step and existent_odd_step explicitly construct both witnesses and prove equality of selected coefficients. Exact earlier checked stages remain available.

Consequently the mathematical algebraic halving step is closed, including well-defined finite coefficients. This is not yet a complete verified repeatedly-halving driver, a proof of fast arithmetic or hardware runtime, a native arbitrary-precision rational implementation, or an analytic convergence guarantee.

## Exact qualification and limits

The pinned Rattle/AnTT checked one-CPU 4GiB VAS closure accepted theorem and MIR typing in all stages, and emitted a no-foreign-axioms scoped native verdict. The native main is just a constant mov eax,42;ret (actual disassembly); no rational arithmetic executed natively and no speed claim is made. Source theorem is distinct from any proof of compiler, backend, ABI or OS correctness.

Four incorrect variants fail actual expected/found proof diagnostics, with exact independently evaluated nontrivial counterexamples: wrong association replaces H with G (6→4), odd projection uses even (2→1), sign never flips (0→2), quotient residual added instead of subtracted (expected coefficient −1 turns +1 and product residual 2 instead of0). No syntax-only rejection claimed as mathematical proof failure.

Independent Python Fraction direct polynomial convolution and ordinary recurrence validated 324 cases including 4096-bit magnitudes, 8,616 original-prefix equations, 8,616 reduced-prefix equations (4,308 even and 4,308 odd coefficient comparisons), 8,616 multiplied identities, 1,487 odd-denominator zero checks, 324 nonzero reduced constants, 648 corrupted coefficient controls, 5,760 arbitrary even-support convolution decimations, 4,800 unrelated associativity cases, and 96 multi-step reference-only Bostan runs. Three zero-constant denominators correctly refused. All required exact comparisons match; no false theorem was accepted.

Run python3 oracle.py for reference tests. With pinned checked closure set RATTLE_CLOSURE_DIR, run bash verify.sh to reproduce the final source theorem, typing, verdict and four deliberate controls. See exact prior and intermediate source, manifest and receipt; no binaries distributed. Existing declarations from prior ordinary Cauchy proof are unchanged, additions in the import header and later declarations only.
