# Why a tiny trial cannot by itself establish the later ranking

## Checked constructive theorem

Let A and B be nonempty finite histories of the same comparable loss metric (smaller is better), each monotonically nonincreasing and bounded below by a common rational floor f. Their most recently observed losses are a and b with f < a < b. For **any positive finite future horizon h**, both of the following worlds satisfy exactly those same observed histories and monotonic/floor assumptions:

| World | A at future horizon | B at future horizon | Strict order |
| --- | ---: | ---: | --- |
| 1 (hold both) | a | b | A better |
| 2 (hold A, improve B to floor) | a | f | B better |

These worlds are explicit rational-valued continuations: take the new loss at the first future observation, hold it for the remaining h−1 steps. The checker proves the original entire prefix is exactly recovered by removing h future observations, and that the length grows by h. Neither smoothness nor maximum improvement rate is assumed. Every rational endpoint in [f,a] is reachable by the same construction, and the converse structurally proves that any admitted full extension ending at x with the original prefix preserved must have f ≤ x ≤ a. The same is true for b. Thus the ambiguity is a property of the admitted continuation class, not an artifact of the two examples.

The special case f=0 covers nonnegative losses. If A's latest loss actually equals the floor, the checked converse and antisymmetry imply that A remains there; no floor-bounded B can be strictly better, although B may tie. A zero-length future horizon is simply the already observed order. Equal latest losses or an unbounded downward floor require separate assumptions; neither is the strict hypothesis here.

## What extra information can justify a ranking?

For final loss uncertainty intervals [L_A,U_A] and [L_B,U_B] with valid endpoints, the checker proves the exact iff: every independently admitted pair has A<B iff U_A<L_B. Touching intervals do not guarantee strict order; overlapping intervals cannot certify it using only rectangular independent interval information. Correlated constraints may be stronger. Validated rate/curvature/optimization-law constraints can shrink future intervals, but must be separately established. For estimates with certified error bounds, form final-horizon intervals including those errors, not just measured training-only uncertainties. Using a point estimate or early loss as a guaranteed final bound without justification is invalid.

This says even error-free tiny trials do not identify the future ranking under monotonicity alone. It does **not** claim tiny trials are worthless, that neural training follows monotonic loss curves, that every real architecture can enact these worlds under its optimizer, that a particular long-horizon reversal will occur, or that full-budget experiments always agree. Meaningful empirical trials use matched metric definitions, data, resource/time/compute and evaluation protocols, predeclared budgets and multiple seeds, and report both absolute differences and uncertainty. Direct empirical ranking at a fixed target is useful; extrapolation requires additional evidence.

## Exact evidence

Actual AnTT/Rattle theorem and MIR typing passed for arbitrary finite rational histories and unbounded positive Nat horizons, including the arbitrary-extension converse and the independent interval-ranking iff. Four deliberately false theorem statements fail actual checker type diagnostics and have concrete Fraction counterexamples. Independent Python exact Fractions validated 1,001 pairs of worlds, 4,004 individual continuations / prefix reconstructions / horizon lengths, 1,000 random nonconstant future chains, 4,000 reachable interval endpoints, 1,000 floor exceptions, 1,000 zero-horizon controls, and all 4,356 pairs of intervals on the stated 11-point rational grid (81,796 pair comparisons). Includes 4096-bit values and horizon 1024. Four nonmonotone/below-floor/empty invalid histories rejected. These are independent reference observations, not all mathematical cases (the theorem handles arbitrary finite lengths).

Scoped native verdict exits 42 and disassembly is exactly constant return; it does not run rational arithmetic or train any model. No fake runtime or speed claim. Checked source proof is distinct from external ABI/backend/OS correctness. See receipt and exact negative logs. Reproduce with pinned checked closure: set RATTLE_CLOSURE_DIR, run bash verify.sh, then python3 oracle.py. Original syntax-only failures and initial qualified spec retained; no binaries included. Earlier training-evidence checks remain unchanged and are a different question: evidence consistency versus mathematical identifiability.
