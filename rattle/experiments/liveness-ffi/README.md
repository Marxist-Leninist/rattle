# Finite progress, trace noninterference and foreign-call composition

Independent experimental work for this fork, not an upstream feature or
security certification. Base: cdd74814189c2b24d1c4ccb28800c5e6cca530b6.
Existing child-process [composition ledger](../../library/child_process/verification/COMPOSITION.md)
and [FFI guide](../../compiler/backend/abi/ffi/README.md) describe the gap:
foreign contracts are MIR hypotheses/axioms; no final linked executable
theorem, no liveness or timing guarantee. The existing restricted foreign
script interface (IsTame, HoldsForeign) is a more promising eventual theorem
boundary than simply declaring native C verified.

## Run

```sh
node model.mjs
cc -std=c11 -Wall -Wextra -Wconversion -Werror -fsyntax-only provider.c
```

Node 24.24.0: the exact model source ran via stdin (read-only computer,
provider.c supplied separately as exact base64 bytes). C syntax check passed
with GCC 14.2.0 using the same source bytes. No native binary compiled or
executed. Expected JSON output records counts and negative controls.

### 1. Bounded progress

A finite transition system tracks n pending requests (0..32), b remaining
stutter opportunities and a public bound B (0..8), b<=B. At each abstract tick
the worker either completes one request (reset b=B) or stutters (decrement
b if positive); terminal states have no successors. There are no arrivals,
crashes, aborts, blocking I/O or thread starvation in this model. In
particular, the environment must honour the stutter restriction. Every
nonterminal transition strictly decreases
`R(n,b,B) = (n-1)(B+1)+b+1`, with R(0,b,B)=0. Therefore all paths reach a
terminal state within R ticks. The checker enumerates every state (1,485)
and edge (2,592) in these bounds, verifies strict decrease, and independently
computes longest paths by memoized recurrence; all equal R. Worst case 288
logical ticks. The negative control admits an unfair self-loop, demonstrating
why a termination argument about a single poll does not imply eventual
progress. A tick is not a clock cycle, scheduling guarantee or duration.

Next theorem: extend MIR interaction semantics with observable progress
events and environment fairness assumptions; preservation must be
divergence-sensitive (stuttering cannot silently change liveness). Compose
per-component ranking/obligation invariants under environment commitments.
Abort-freedom and OS progress still need separate evidence.

### 2. Abstract trace noninterference

A 16-entry public table, secret index 0..15 and a fixed-length table scan.
Instrumented observations are loop branch outcomes, table-load addresses and
primitive-operation labels; result explicitly declassified. For three public
test tables compare every pair of 16 secret inputs (768 paired traces)
and all 48 lookup values. Direct indexing fails the observation-equivalence
check. Branchless primitive labels are model assumptions; JavaScript is not
constant-time, and no real cache, memory alignment, speculation, branch
prediction, scheduler, compiler optimisation or microarchitectural latency
is included. No cryptographic or native side-channel claim is made.

Next theorem: formalize trace projection on MIR, relate two executions with
same public input, then prove compiler preservation of observations (or
check generated code against the trace semantics). Specify declassification
and public schedule, handle fault and abort observations; separately justify
a bounded hardware leakage model. Functional semantic preservation alone
does not preserve constant-time.

### 3. Restricted foreign-provider composition

A deliberately tiny finite u8 provider IR (one add operation) has a
reviewed interface `u8(u8,u8)`, inputs <=127, return a+b. The tool independently
evaluates every one of 16,384 input pairs; the consumer's result a+b+1 fits
u8, with assumption provider pure. It checks that the actual C source matches
exact output of a narrow source emitter and the contract/source digests;
changes to the source, ABI, abstract target, or consumer result are negative
controls. These digests establish identity inside this demonstration, **not**
authenticity of an external proof receipt. The finite IR evaluator, emitter,
test runtime, model schema and contract are trusted by the checker. A
matching source file is not a proof of its compiled bytes, and a finite
exhaustive check of a provider IR is not a general C verifier.

`ffi_consumer.rt` is the prospective foreign-call implementation whose
declared contract is an axiom in today's Rattle. `bounds.rt` isolates
pure arithmetic for a later Rattle theorem. `bounds.antt` supplies candidate
proof terms, adapted from the fork's checked arithmetic fixtures.
No Rattle compiler was available on the read-only test environment: none of
these three files or the proof-wrapper command has yet been typechecked.
To attempt the pure proof after provisioning compatible checked core:
```sh
RATTLE_BIN=/absolute/path/rattle \
RATTLE_PROOF_SOURCE=/absolute/path/rattle/repo \
RATTLE_CORE_CACHE=/absolute/path/checked/core/cache \
python3 prove.py
```
The script is based on the existing lifecycle helper and kernel-spline
experiment. Inspect actual generated obligations and fix proof field names
if necessary. A successful receipt is only for the two pure arithmetic
functions, not the consumer, the trace model or C.

A practical composition target is a linker-level witness for the exact
foreign machine bytes, calling convention, stack/ownership, symbol
resolution, effects and progress obligations, consuming the provider
theorem under explicit environment assumptions. The currently unproved
hosted linker, C/libc, adapters and compiler are not discharged by this
pilot. See the existing ledger before expanding beyond pure scalar calls.
