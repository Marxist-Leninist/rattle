# Proof preparation memory experiment

The candidate releases preparation objects whose final borrows have ended. It
changes only `rattle/compiler/proving/prover/src/theorem.rt`. It does not change
AnTT, the proof logic, contracts, proof selection, or acceptance conditions.
The candidate has been source-audited, but has not yet been rebuilt or measured.
The CI workflow is prepared for an explicit dispatch by the parent agent.

## Exact inputs

| Input | Identity |
| --- | --- |
| Common source parent | `4dc633f9d4988f1ef8232f0f9603259134395325` |
| Original theorem source SHA-256 | `e3bf1ec5c94e96b9e1fad17749e76ed6e115864783b16829c6b254dad132ca2a` |
| Candidate theorem source SHA-256 | `ddd42eb4568e32f0f8cb478331738cfaa6773ef2bbb0cdb82bfc2620a0564489` |
| Patch SHA-256 | `5a6bedbb6b15ac83b59113bc4c7cd11899cb63ef32561537ee24411e3f68dcf4` |
| Seed compiler SHA-256 | `31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a` |
| Seed artifact ID | `17334781149` |
| Seed ZIP SHA-256 | `23d89132ef4601cbfe31db0086d51b6b64612c69ed01323c9bb4fdc14481ade6` |

The seed came from the successful run `50544426339`, source revision
`8d8f60e36bb5cb3aaa3c847e4aa054e92ffe1003`. Its compiler differs from the common
parent in five files for the experimental legacy-memory backend and flags.
Consequently the seed itself is not the A/B baseline. Both measured compilers
are rebuilt by that same seed, with the same O3 options and checked-in profile.

The retained artifact was independently read and its ZIP digest checked during
this investigation. It contains the compiler and receipts, without reusable
crate interfaces or objects. Its advertised expiry is 20 December 2026 at
22:46:46 UTC. Reproduction after expiry needs an independently retained copy
with the same digest; changing the compiler seed is a different experiment.

## Ownership audit

These references are to the original theorem source, which is identical at
the common parent and `b4d6298002fa98be3ab9c9964f5569001f6ddb46`.

| Released value | Last necessary use | Candidate release |
| --- | --- | --- |
| `wanted` | Borrowed by `generate`, lines 345-371 | Immediately after `generate` returns |
| `trimmed` | Supplies `attempted` for `not_by_hand` and `read_all`; resulting early attempts are consumed by `generate` | After `generate`, before `in_scope` |
| `in_scope` | Supplies goals and selected proof generation | After `generate` |
| `of_closures` | Borrowed by `generate` | After `generate` |
| `words` | Passed to generation only for selected proof-skipping trials | After `generate` |
| `inferred` | Read by planning, selection and generation; output types do not borrow it | After `generate` |
| `opaque` | Used by `cite_proofs` and `Gathering.add`, through line 440 | After gathering and before checking |

`Generated` has no lifetime parameter and owns its output modules, terms and
debts. `plan_crate` ties `Plan` to headers and source items, not to the level
solutions in `inferred`. `Selected` owns its selection collections and borrows
the retained plan/source, not those solutions. These ownership declarations
support the proposed release points. A real compiler build must still accept
the changed source.

The candidate retains `plan`, `selected`, `headers`, `hiding`, `laws`, `debts`,
`owed`, `claims`, `assembly`, and `answers`: `check_and_assemble` needs them for
checking, assembly and failure diagnostics. It also retains `solved` through
`Claims::new`.

For the unselected whole-core workload, `words` is empty and `trimmed` is
`None`. Their release should not be presented as a material saving. The other
containers can own copies or share reference-counted terms with retained
objects. Dropping them does not imply that every associated allocation is
returned to the OS. Actual `Drop` work can cost time, encounter deep recursive
destruction or expose destructor failures. No resource improvement or semantic
equivalence has been measured yet. A peak occurring inside `generate`, before
these release points, need not improve at all.

## CI layout and reproduction

Place `native-i5.yml` at the already registered path
`.github/workflows/native-i5.yml` on an isolated experiment branch. Place
`early-release.patch`, `paired-build.sh`, `build-image.sh`, `measure.py`, and
`measure_workloads.py` under `rattle/experiments/proof-preparation-memory/`.
The workflow has only read permissions and no push/deploy step. No workflow
has been dispatched by this subagent.

The workflow checks out the common parent in a fresh worktree, verifies both
seed archive and compiler bytes, and calls:

```sh
bash paired-build.sh SOURCE_ROOT PINNED_SEED NEW_ARTIFACT_DIRECTORY
python3 -B measure_workloads.py --source SOURCE_ROOT \
  --artifacts NEW_ARTIFACT_DIRECTORY --work NEW_WORK_DIRECTORY \
  --full-core-seconds 600
```

The build calls the existing bootstrap step functions, while serializing the
crate jobs and fixing their thread count. Both Rattle compiler arms are
compiled directly by the same seed at O3. `build-image.sh` reproduces the pinned
native-image recipe with `CARGO_BUILD_JOBS=2` inside its clean environment;
the upstream recipe's `env -i` would discard an external job setting. The first arm generates the native
image from the unchanged AnTT/Rust source. The second arm independently
regenerates its shims and import table. Both must match byte for byte before
the second arm can reuse that image. Generated ABI listings and logic hashes
must also agree; the compiler-source hash changes with the patch.

This is a matched engineering build, not the upstream multi-stage fixed-point
bootstrap. Both resulting compilers remain native programs without a complete
compiler theorem. The old finished compiler cannot simply be reused as
`--image`: the hosted loader rejects an import table that already holds a
joined Rattle program (`hosted/src/image.rt`, lines 47-53).

## Proof workloads and interpretation

Each arm builds a fresh checked-logic cache and fresh core interfaces and
contracts. Contracts and theorem steps use maximum type depth 2 and search
depth 128, while interfaces and typing use depth 128. This follows the
compiler's existing theorem monotonicity rule and the core build's minimum
depth. It does not exclude any module or introduce any axiom.

The required control workload checks the actual six lifecycle helper
theorems and their typing, given the fresh core contracts. Seven individual
body mutations must fail with return code 1 and the intended proof-goal
diagnostic. A signal, timeout, memory stop, unrelated diagnostic, or leftover
theorem output does not count as successful rejection.

The full-core attempt supplies all 641 proof files, without `--only`,
`--sliced`, `--trial`, `--unproved-module`, or added axioms. It receives the
same timeout and memory policy in both arms. Typing is attempted only after
the complete theorem succeeds. The receipt's `full_core_proved` is true only
when both succeed for that arm. A green CI experiment can still report
`controls_passed_full_core_incomplete`; this means the controls ran correctly,
not that whole core was proved.

Comparisons should use outcomes before performance: an incomplete or rejected
proof cannot be reported as a faster successful proof. For comparable accepted
steps, retain both wall time and RSS, together with their compiler/source
hashes. The run order is fixed baseline then candidate, so a single pair is
not a noise-controlled performance study. There are no internal stage markers
that establish whether a failed attempt reached the new release boundary.

## Resource evidence

The supervisor samples the complete child process group every 50 ms. It
records group RSS and virtual size, sampled process high-water marks, and
wait-accounted peak child RSS. Group RSS can count shared pages more than once;
short-lived virtual-size peaks can be missed by sampling. Builds have a
per-process 32 GiB address-space limit. Every proof/checker command instead
uses a separate policy capped at 8 GiB address space and 4 GiB sampled group
RSS. Both policies retain 1 GiB available-memory and free-disk floors. Matching
arms use the same fixed policy. Stops are recorded separately from genuine
proof rejection. The supervisor retains its owned group leader unreaped through
final group cleanup using `waitid` with `WNOWAIT`. Checked parent-death SIGKILL
covers its direct child only; orderly cleanup covers the owned process group.
Processes that leave that group are outside the sampled group RSS and signals.

Accepted helper theorem and typing files, and any accepted complete-core
theorem/typing files, are copied into the artifact bundle with verified hashes.
Proof caches and preparatory core contract files remain outside that bundle.
Generated probe roots and mutations are bound to their exact intended bytes
before and after each command, and copied into the artifact bundle as source.

The old successful full bootstrap took 52:45.71. Its recorded maximum child
RSS was 6,302,404 KiB, with no swaps; that is not an aggregate simultaneous
process-group measurement. The resulting build tree occupied 3,067,604,801
bytes. The current CI avoids rebuilding two full bootstrap chains, but its
duration and memory use have not been measured yet.

Local validation so far: Python and YAML syntax parsing, `bash -n`, and five
bounded supervisor controls (successful exit, genuine nonzero exit, timeout,
forked-child aggregate RSS stop, and cleanup after the group leader exits).
These do not establish that the compiler
candidate builds or that the proof workloads pass. No local heavy proof or
compiler build was launched.
