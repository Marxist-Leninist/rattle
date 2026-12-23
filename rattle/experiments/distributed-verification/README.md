# Distributed verification: compositional durable stop-and-wait
Independent research experiment; no compiler/default-build changes. Based on fork
main cdd74814189c2b24d1c4ccb28800c5e6cca530b6, whose README lists "Scaling verification"
and whose `rattle/library/child_process/verification/COMPOSITION.md` distinguishes
component tests from a whole-native theorem. This experiment supplies a narrow,
executable assume/guarantee scaffold. It is not a verified networking stack or
a consensus algorithm, and it does not remove the upstream research-preview warning.

## State and fault model

One client sends a fixed sequence of N commands (IDs 1..N, no wraparound); a single
server commits effects in order, each exactly once. The client's durable acknowledged
prefix c and server's durable applied prefix s are monotone. The server compares
the next sequence against s+1 and atomically records the application effect and new
counter, then ACKs; duplicate/stale DATA is ACKed without replaying the effect.
The client accepts only the next authenticated ACK. Retransmit while waiting.

The model represents the network by independent DATA and ACK sets, not a FIFO
queue. Sending adds one presence bit. Delivery can consume or retain the bit,
therefore abstractly allowing duplicate packets and arbitrary reorder; drop removes
a bit and may be followed by retransmission. Presence overapproximates multiset
multiplicity: dropping all copies or allowing another copy to survive captures the
observable delivery choices, while extra copies are irrelevant to the invariant.
Restart is a self-loop under durability. No Byzantine endpoint, sequence reset,
message corruption or unauthenticated ID/payload substitution is allowed in the
correct model. The payload of each (session, ID) is immutable and the transport
must identify the peer and originating session correctly; real cryptography,
bytes, replay across session epochs and disk I/O are outside this model.

## Local contracts and composition

The invariant I(c,s,D,A,W) is:

- 0 <= c <= s <= c+1 and s <= N.
- W[i] = 1 iff i <= s, otherwise W[i] = 0 (durable exactly-once effect count).
- DATA IDs in D are <= c+1; ACK IDs in A are <= s; all IDs are in 1..N.

These local assume/guarantee obligations compose without inspecting the rest
of the process or network implementation:

| Component | Assumes | Guarantees |
|---|---|---|
| Client sender | c < N, immutable command c+1 | DATA c+1 only; c and W unchanged |
| Server receive | authentic DATA k <= c+1, durable atomic apply | if k=s+1, increment s and W[k] exactly once; if k<=s, leave W,s unchanged; ACK only committed k |
| Client receive | authentic ACK k <= s | accept only k=c+1; increment c by one; leave s,W unchanged |
| Network | packet provenance | send/deliver/drop/retain only existing authentic IDs, never fabricate data |
| Restart | persistent counters and durable application effects | reestablish I; no new visible effects |
| Independent session router | session+epoch identity and disjoint effect ownership | update only the named session, leave others unchanged |

For the inductive step: DATA send respects its bound. Server receive advances
only if k=s+1, and since k<=c+1 follows that new s<=c+1. Exactly one new
effect exists in the prefix and ACK k is now committed. Client receive of k=c+1
implies c+1<=s; before that s<=c+1, so after advancing c equals s, and the
remaining DATA bound only weakens. Drop/replay/no-op/restart preserve I.
Initial state establishes I. Thus by mathematical induction these rules imply that
any acknowledged command is committed exactly once and no future unacknowledged
command is committed beyond the one in flight. This is a human-readable
induction argument, not an AnTT theorem over a formal network machine.

For independent sessions, global I is the separating conjunction/product of
local invariants: a step changes exactly one factor, provided routing and
effect ownership really are disjoint. The product experiment tests two
sessions. This is a modular scaling technique; it cannot be applied unchanged
to shared transactions, quorum protocols or distributed linearizability.

## Progress vs. safety

The nonnegative variant R=2N-c-s decreases on each new commit/ACK, and stutters
on loss, reorder, duplicate, sends and valid restart. While c<N there is a path of
at most 3 protocol transitions to a decrease (send next DATA, receive DATA, receive
ACK when needed). This is reachability, NOT liveness. An infinite send/drop loop
is a valid nonterminating run despite safety and nonincreasing R. Eventual
completion additionally needs fair scheduling of active endpoints, persistent
retransmission, fair-loss delivery of infinitely retried authentic packets in
both directions, and durable commit eventually returning (e.g. crashes cease).
Under these assumptions each unfinished predecessor either advances s or
advances c eventually, hence finite N completes. No time bound or asynchronous
consensus guarantee is implied.

## Reproduce the exact model test

From this folder: `node model.js > actual.json && diff -u result.json actual.json`.
The complete source (including the self-test entry point) ran as JavaScript in
a V8 isolate; no Node-specific API is used. Node CLI itself was not independently
executed. No packages, credentials, server interaction or external data required.

The test executes both BFS from initial state and a separate inductive-step check
over EVERY state satisfying I for bounds N=1..5. It rejects any successor violating
I or incorrect rank change. It also checks a constructive progress witness from
each nonterminal invariant state, a 2-session product, a specific reordered
duplicate-delivery trace, and the infinite-loss cycle.

| N | Reachable states | Reachable transitions | Inductive states | Inductive transitions |
|---:|---:|---:|---:|---:|
| 1 | 10 | 53 | 10 | 53 |
| 2 | 46 | 365 | 46 | 365 |
| 3 | 190 | 2045 | 190 | 2045 |
| 4 | 766 | 10493 | 766 | 10493 |
| 5 | 3070 | 51197 | 3070 | 51197 |
| total | 4082 | 64153 | 4082 | 64153 |

Two independent N=2 sessions: 2116 product states, 33580 transitions, 256 terminal
states. Constructive progress witnesses never exceed 3 transitions. Mutants expose
short counterexamples: duplicate write, forged ACK (delivery falsely reports
success before commit), and nondurable restart after committing an effect.
These are finite model checks; they are neither an unbounded machine proof nor
evidence about a real network. `result.json` contains the exact paths and states.

## Rattle local arithmetic candidate

`ffi_core.rt` has two bounded `#[total]` contract functions, guarded sequence
advance and nonnegative pending rank. The model's arithmetic uses the same
mathematical formulas. The AnTT proof source uses the same generated-needs pattern
as this fork's checked kernel-spline experiment. To test against the compatible
existing Rattle compiler/cache, from this directory run:

```sh
RATTLE_BIN=/path/to/rattle RATTLE_PROOF_SOURCE=/path/to/rattle/source \
 RATTLE_CORE_CACHE=/path/to/checked/cache python3 prove.py
```

If the library helper isn't at the default location, additionally set
RATTLE_PROOF_HELPER to the existing verification/rattle_lifecycle/verify.py.
The runner performs theorem and typing stages and emits SHA256 fingerprints, not
a linked executable. **Rattle theorem/typing was not executed here.** The local
arithmetic proof source is a candidate, so generated proof field names may need
adjustment against the chosen compiler. No theorem covers the JavaScript checker,
network, durable store, or linking. Stack/heap overflow remains under upstream
assumptions. This is why the finite-exhaustive result is reported separately.

## Next composition gate

1. Define a trace/refinement relation in AnTT: emitted packets and observed
   durable commit actions of each executable must refine the local transition.
2. Prove each endpoint MIR step's guard, effect ownership, and persistence
   transaction. Expose an authenticated session-tagged message contract.
3. Prove the network adapter's trace/refinement under its declared failure model
   and the disk adapter's crash-recovery atomicity, or list them as assumptions.
4. Compose by the local invariant and noninterference theorem, then consume
   endpoint compiler-refinement witnesses for exact artifacts. Require a proof
   ledger with artifact identities, specification hashes, trust assumptions and
   closed/open dependency edges; do not sum proof counts as coverage percentages.
5. Introduce fairness in a separate trace theorem. Shared state requires a more
   expressive invariant (e.g. quorum intersection + durable voting for consensus).
