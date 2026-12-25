# Larger generalized rational simplex and MILP certificates

Actual exact sparse two-phase simplex (not vertex enumeration) with primal/dual
or Farkas rational witnesses and branch-and-bound integer partition certificates.
No proprietary code. General finite LP/MILP objectives, signed sparse rows,
continuous/rational and integer variables, LP/free-form MPS reader (standard
decimals plus explicit p/q extension). 96 exact parser roundtrips of all 48 larger
models, decimal/equality check,4 malformed rejects.

## Dynamic resource bounds and producer distinctions

Python sparse dictionary tableau uses arbitrary-precision Fraction under explicit
pivot, arithmetic, fill and bit budgets. Dynamic input geometry (n+rows<=4096,
<=100,000 input nonzeros) replaces the former fixed n<=5 limit; finite variable
bounds required. Native Rattle sparse input is expanded to a dynamic **dense**
tableau under cell/byte caps. Two separate native engines:
- Fixed normalized magnitude <=2^60−1, exact reduced rationals and two-phase
  Bland simplex. Overflow is explicit abstention, not floating approximation.
- Actual separate version-2 dynamic limb rationals (inline u64 or vector of
  little-endian u32 limbs; checked carry, subtraction, schoolbook multiply,
  exact division/GCD; configurable 64–4096 normalized bit cap, 512 in pilot),
  dynamic tableau, exact Dantzig with Bland on repeated basis. Limb-step/cell/
  byte/pivot caps are finite resource limits, not an unbounded claim.

Composite producer is explicitly native fixed-range first with at most one third
of remaining operation budget (600k max) per LP, then arbitrary-rational sparse
Python Dantzig/Bland on resource abstention, charging failed native work.
No silent approximate fallback. Unexpected arithmetic error fails closed.
Python orchestration B&B; independent Fraction checker verifies every native
LP witness and complete/partial tree, no re-solving. Cutoff lower/upper/gap and
optimal/infeasible/feasible-unproven/unknown status are recomputed independently.

## Actual larger frozen models

48 10–50-variable synthetic families, no tuning to heldout: 24 known exact primal/
dual KKT LPs,8 known Farkas contradictions,16 mixed fixed-charge, assignment,
set-cover, signed sparse. Pilot16, heldout32. Initial fixed native-only pilot
13/16 certified,3 explicit 60-bit overflow unknown; independent sparse Python
Bland pilot14/16 certified,2 resource-cap incomplete. Distinct composite pilot
all16 certified, then heldout30/32 certified. Combined 38 optimal-certified,
8 infeasible-certified,2 feasible-unproven, known exact31/32. Nine of ten
50-variable cases certified, including fixed-charge50/set-cover50. The two
unfinished models (50-var KKT and48-var signed mixed) retain valid signed
frontier bounds and gaps; not certified optimum. 192 deliberate forged
status/count/bounds/frontier controls rejected. 128 native fixed LP calls and
16 explicit arbitrary-rational fallbacks. Max normalized bit estimate80.
15 exact heldout receipts preserved; the initial run stopped at resource-limit
exception class mismatch, a setup-only catch correction resumed remaining17
without altering optimization or resource caps. Original failed log and resumed
results remain distinct. No prior baseline changed.

One-off per-case inclusive stopwatch (native/fallback/proof verification)
aggregate132.53s vs HiGHS solve-only1.02s; median32.18ms vs19.10ms. This larger
exact proof route is not a speed win. These are not matched repeat performance
claims or unknown Orion hardware estimates. Exact proofs, not float tolerances,
govern status. Earlier 60-case baseline retained on parent branch.

## Actual arbitrary-width native proof and pilot

Standalone original native multi-limb arithmetic build SHA256
418fdcd2f50e825ac394a28ced6b30f368c81774a40b7b6f64766de7c0b5e525:
972 exact random rational operations against Python Fraction (16–512-bit),
worst carry/long quotient/zero and2 cap/domain controls passed. The five
original build source files are reconstructed exactly from original hashes in
arithmetic_test_v1; later scalar-wrapper refactor separately checked.

Actual scoped scalar Rattle theorem/MIR: add/multiply-accumulate/subtract
word, low/high decomposition, borrow bit, all6 functions passed; three
deliberately false mutants rejected. Initial tuple-return proof failed because
minimal core lacked tuple contract support; scalar refactor and whitespace-only
syntax correction preserved. Actual integrated version-2 native solver consumes
the checked scalar functions via tuple assembly wrappers. Source SHA
293c173ceb050ce9ed49570b38bc4a6e1193313c898d8c82881112aec8b118f3;
theorem cafc9dde73d0d2e05f914a13ac99db08e9ca74985f6a13c9cff024b1c1b299b6;
typing e1af592f27469568f68f43b91488454935a2ce0b95a5d376d7da303b796be214.
The source helpers, independent exact tests and native executable evidence are
distinct. Whole rational normalization, tableau, B&B, verifier, runtime/compiler
and executable are not formally proved. Native dev build --unproved.

Integrated dynamic-limb native executable SHA
3f87e23b876bdf9d2c0e0addecae2caa179179b3c4b501bf3b5fe4714b615faa.
8-case no-fallback pilot6 certified (five optimal/one infeasible),2 unknown at
explicit 100M limb-step budget. Previously 60-bit overflowing 30-variable KKT
now solely native exact -13/2 (42 pivots, normalized peak79 bits), passed actual
independent proof. The 50-variable feasible cases progressed to85 and87 bits,
then charged limb-step cap, correctly abstained. 50-variable infeasible Farkas,
assignment16 and fixed-charge10 certified. 32 tampered proof fields rejected.
No claim all large feasible LPs native-certified yet, and no finite resource
bound labeled arbitrary unbounded. Next optimization (canonical rational
normalization reduction/binary GCD) staged separately, not qualified or published
as this release.

## Reproduce
Pinned Rattle compiler and library paths as parent branch README (same compiler
SHA f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0).
Use RATTLE, RATTLE_LIBRARY environment: bash native/build.sh;
bash native_big/build.sh. Frozen fixtures python freeze.py; python smoke.py;
python parser_large_test.py. python run.py pilot native / pilot python;
python run_hybrid.py pilot hybrid and heldout hybrid; the original heldout
reproduces cutoff exception, fixed runner run_hybrid_resume.py heldout hybrid
uses preserved first15. We include these exact receipt files; remove only your
own generated output copies or run in separate working directory before
rerun (scripts use exclusive creation). python run_big_pilot.py. Original
arithmetic oracle under native_big/arithmetic_test_v1 with its exact source;
scoped proof requires previously checked core/logic matching pinned receipts.
No private corpus, proprietary code, machine identity, credentials or executable
binaries distributed.
