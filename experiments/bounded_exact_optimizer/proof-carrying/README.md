# Proof-carrying bounded optimizer: exact status and compact cut certificates

This extension adds proof-carrying weighted balanced max-cut and explicit
cut-off search status to the independent bounded LP/MILP/QUBO optimizer.
It does not use any proprietary optimizer implementation.

## Status is not optimism
For bounded signed-integer and binary QUBO maximization, the budgeted search
emits a complete partition proof including an explicitly unresolved frontier.
Every explored or pruned box is independently verified. The checker recomputes:
- incumbent feasibility and objective, disjoint exhaustive binary split coverage;
- valid lower bound (incumbent, if there is one), exact global upper bound over
  unresolved frontier and incumbent; independently verified expanded-node count;
- one of optimal_certified, infeasible_certified, feasible_unproven, unknown;
- absolute gap upper−lower; exact relative gap normalized by max(1,|lower|).
  Undefined lower/relative gap if no incumbent, never divide by a negative/zero
  lower bound. No partial search is called optimal unless valid coverage
  proves every remaining box dominated or infeasible.

86 deterministic cases ×5 node budgets =430 independent checks, including
142 optimal-certified,126 infeasible-certified,106 feasible-unproven,56 unknown.
2,150 deliberately forged status/bound/gap/count/expanded fields rejected.
The earlier version lacked explicit expanded-count recomputation; its 1,720
negative-control receipt is preserved. This is a complete verifier for the
admitted integer boxes, not a general-purpose solver. LP and mixed-integer exact
dual/Farkas/partition support remain in the base branch. If a computation exceeds
its configured cap and has no validated partial certificate, abstain.

## Compact optimality proof for weighted balanced cut
Given fixed vertices, known crossing value C; each free vertex i has weights
a_i to fixed-zero and b_i to fixed-one, pending incident degree d_i. Let k free
ones remain, B=sum b_i, Δ_i=a_i−b_i, P total weight of pending edges, and T_k
sum of k largest values. Every feasible descendant satisfies each:
  U1 = C+B+T_k(Δ)+P;
  U2 = C+B+T_k(Δ+d);
  U3 = C+B+sum(d)+T_k(Δ−d).
The latter two bound every pending crossed edge from its selected-one or selected-
zero endpoint, respectively. Min of these exact integer bounds is conservative.
The deterministic split order is weighted degree descending then vertex index.
Native Rattle solver finds its own incumbent and records complete coverage,
2 bits per tree node (infeasible cardinality, upper-bound prune, full leaf,
split). Independent C++ verifier recomputes graph, incumbent, all partitions,
all prunes and exact objective. It does not re-solve or enumerate all balanced
assignments. This format admits nonnegative integer weights, n≤22, fixed-cardinality
and optional zero fixed first vertex, a bounded proof. A cap failure returns an
abstention, not an optimum.

### Actual public deterministic 20-vertex/81-edge instance, cardinality10
Native exact objective627, same ten selected vertices4,5,6,9,11,13,14,16,17,19.
**667 nodes and 192 bytes total certificate** (25-byte header, 167-byte
bit-packed tree; cardinality prune70, bound prune242, leaves22, splits333).
Original exhaustive solver examined92,378 balanced assignments.
Nine matched alternating same-core warm trials with preconstructed HiGHS input:
- actual Rattle solve **plus certificate generation** median1.808ms;
- independently checked proof median1.007ms;
- directly timed native solve+proof+verify median3.401ms;
- HiGHS solve-only median453.813ms.
That is a ~133.4× end-to-end ratio on this *one synthetic bounded problem and
machine*, not an industrial ORION speed claim. The Rattle executable uses
--unproved. 128 independent random cuts all exact, 390 deliberately corrupted
proofs rejected, 578 exhaustive random partial boxes validate each upper bound,
351 tighter than the simple pending-edge bound. No capped random cases.
Fixture proof SHA256 3beef5b1daa041d33c2a92c79ee480f4d83f8a2ff6501db20346b5d6b06d927d.
Native executable a8661044c5bf7cfd7ba1d6fa40cf713946a28af99fc391020836e8361c7f853a;
independent verifier 4fc9c6f693ba4db5ba00b10ce1755edaf03da456cf30b8537cb3a43d8a6df589.
Exact proof stored as hex, decode with bytes.fromhex; no executable binaries
or proprietary source are distributed here.

## Actual scoped Rattle theorem
Pinned compiler f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0
and independently checked shared core/logic. All 12 combined arithmetic
functions in checked-arithmetic-v2/proof.rt passed Rattle theorem and MIR
typing; five deliberately false mutants rejected by their named proof goals:
index, transition, edge term, hardware memory budget, certified status.
The theorem source uses negated path equality instead of the initial unsupported
≠ syntax; original failure retained in the diagnostic. Bodies are unchanged.
Source SHA bbc7379d11d62f5b86c5ce4257cee5309a0a9d2a512d2369b2f15a0e4348dfba,
theorem cf3becc4342849c390ba27e6d3ed1fbac96956fb71608a00bd87927f8150c232,
MIR typing 47830bab566a17579a0294005115414cf2cc6de617eaa1db72b08f0f854f9076.
These scoped contracts cover the exact stated arithmetic and status properties,
not the whole Rattle recursive graph solver, dynamic allocation, parser,
independent C++ checker, compiler/linker, host or empirical performance fit.
We do not claim a proved native executable. Full upper-bound mathematical
derivation above and actual independent exhaustive controls are separate evidence.

## Reproduction
Use base optimizer and hardware branch source inside experiments/bounded_exact_optimizer.
`cd status-proof-v1; python test_status.py`. Build native proof producer from
repository root `bash cut-proof-v1/build.sh` with RATTLE and RATTLE_LIBRARY
pinned as base branch README; `cd cut-proof-v1; g++ -std=c++17 -O3 verifier.cpp
-o verifier; python proof_oracle.py`. Scoped proof check script requires
independently built checked core/logic matching pinned hashes, supplied PROOF_BASE.
No new dependency, external upload or sensitive data. Compiler output may vary
across host builds; numerical and certificate invariants must match.
