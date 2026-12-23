# First-order contract rows and resource plans

**Experimental, opt-in.** This is a working contract-planning tool and a bounded Rattle arithmetic fixture, not a new compiler verifier. The default language and build are unchanged. Python tests exercise the model; the Rattle fixture still needs a fresh native theorem check. Upstream's research-preview warning, trust assumptions and resource-overflow exception remain.

## 1. One row to read and review

The effect row combines two independent propositions:

- `termination: "total" | "partial"` expresses the termination contract (under Rattle's existing assumptions, not a latency bound).
- `allows: []` lists allowed built-in operations. It is a **may** set, not a claim that operations occurred or a system-call trace. It accepts `panic`, `syscall:<name>`, `syscall:*`, `spawn`, `futex`, `map`, `unmap`, `heap_abort`, or `*` (all modeled effects).

Use `[]` and `total` as the initial opt-in for a deterministic, first-order, allocation-free helper. Widen only the effects a caller actually needs. The checker normalizes wildcard subsumption, computes joins and compares declared caller/callee interfaces independently of body implementation. It rejects unknown operations and unsupported syntax rather than inferring permissions from an absent annotation: effects are mandatory in every model function.

For example, `{"termination":"total","allows":[]}` on an ordinary three-parameter function yields existing Rattle syntax:

```rattle
spec { λ run. total (λ _ _ _ _. no_effects) requires run ensures }
```

A partial row allowing mapping, user panic and the named read operation also has a concrete lowering:

```rattle
spec { λ run. partial (λ _ _. (maps_pages ∪ panics ∪ call_named "read")) requires run ensures }
```

These spellings are from upstream's existing named-clause triple form, not hypothetical new compiler keywords. The user retains the actual `requires` / `ensures` proposition; the renderer does not rewrite the AnTT or its evidence. It generates only a clause for ordinary first-order plain functions, not a parser for arbitrary Rattle source. In this narrow slice `total` must allow no modeled effects. Other total/effect combinations, conditional effects, generic bounds, closures, trait methods, ghost arguments, async and foreign interfaces require more work. The Rattle checker still must accept the actual named syscall row in its target table; the tool checks spelling, not target syscall validity. To perform system calls in actual Rattle code, the existing I/O capabilities/ownership and any required `always io` clauses still apply. An allowed effect does not confer ownership or permission.

Rattle distinguishes user panic from heap overflow; process exit is a system call, panic reports count as panics, maps/waits are not system calls in this interface. These declarations do not ban arbitrary memory writes or atomics. Existing `#[total]`, `#[never_panics]`, I/O log contracts and module-level limits retain their original meaning. A future optional surface `effects { ... }` can only be accepted after its elaboration to these exact predicates is checked; maintain equivalence tests for prelude binding and operation sets, require explicit opt-in and report the expanded contract and all axioms. Do not silently widen an existing annotation.

**Pit of success:** a tool can show a reviewer the row, expanded Rattle clause, required precondition, return guarantee and numeric budget together. An explicit partial/unknown row must prevent a caller from silently obtaining a total guarantee. This makes common effect declarations legible without inventing a second theorem language, while keeping complex AnTT contracts visible and reviewable.

## 2. Resource plans and why they are conditional

Run the dependency-free prototype from this directory:

```sh
python3 -B -m unittest -v test_contract_plan
python3 -B contract_plan.py demo.json
```

The demo's modeled 48-byte caller retains a 24-byte arena reservation across calls to an inner function with a 32-byte frame and 16-byte reservation. One hundred serial iterations release their temporary scratch between iterations. The peak is therefore 80 stack bytes and 40 arena bytes, not 100 times either size, within the example budgets 128 and 64. These are deliberately illustrative **not measured machine-frame sizes**.

The strict schema is:

```
schema = 1
target = "x86_64-linux"
artifact_sha256 = lowercase 64-digit SHA-256 | null
entry = function identifier
budget = {stack_bytes: u64, arena_bytes: u64}
functions = mapping name → {arity: u64≤32, row: effect row, frame_bytes: u64, body: node}
node =
  {"op":"pure"}                          no modeled effect or reservation
  {"op":"forever"}                       explicitly allocation-free divergence
  {"op":"effect","name":effect token}    event; byte bound unknown
  {"op":"foreign"}                       top effects and unknown resources
  {"op":"call","function":identifier}   declared callee row + checked body resource bound
  {"op":"seq","items":[node,...]}        serial with no escaping arena reservations
  {"op":"choice","items":[node,...]}     nondeterministic nonempty alternatives
  {"op":"repeat","count":u64,"body":node} bounded serial iteration, no escaping reservation
  {"op":"arena","bytes":u64,"body":node} reserve caller-owned scratch during body
```

Assume each entered function costs its fixed declared frame for the whole call, including its own state, and each arena reservation lives for exactly its lexical scope. The checker uses the recurrence:

- `peak_stack(fn)=frame(fn)+peak_stack(body)`; a call uses its callee's whole peak.
- `peak_arena(scope)=reserved+peak_arena(body)`.
- Sequential and alternative operations use the maximum of their subpeaks, since their reservations do not escape.
- A zero-count repeat has zero runtime effects/resources, but its syntax and callees are still validated; a positive bounded repeat uses one iteration's peak.
- Opaque effects and foreign code make resource bounds unknown; partial/opaque callees cannot be promoted to total. Unknown values propagate and do not count as zero.

Arithmetic uses checked unsigned-64 bounds; Python integers do not silently wrap. Recursive call graphs, indirect calls, unsupported operations, malformed/duplicate JSON, complexity overflow and unknown callees fail closed. A separate recursion measure and a proof that scope resources are released on all exits are prerequisites for extending this model. Real abort paths, aliasing, destructors, asynchronous callbacks and additional threads have not been modeled.

The CLI exit codes are **0** for a pure-total entry whose *model* resource budgets fit (candidate for backend obligation only); **1** for malformed/inconsistent input, underspecified call graphs or identity mismatch; **2** for a valid plan that cannot be admitted for a bounded pure-total candidate. JSON output carries `claim: checked-model-only-not-executable-proof`, separate resource results and a list of unmet proof obligations. `--artifact PATH` optionally checks a matching artifact SHA-256. Identity matching is not correspondence of the declared frames/graph to the executable.

## 3. Rattle fixture and validation

The subdirectory `fixture/` exercises bounded addition and maximum, the two arithmetic rules used by the plan recurrence, using the lowered row and ordinary Rattle contracts. It also includes a simple pure body with a broader partial allowed-effects row. Its `proofs/Lib.antt` requests the ordinary default tactic. From the repository's Rattle Bazel workspace:

```sh
cd rattle
bazel build //experiments/contracts-effects-resources-20261223/fixture:contract_plan_fixture
```

This is the real proof-enabled build entry point (no `--unproved`). Until a fresh run reports success, the fixture is **unverified source**; a successful isolated check would establish only those named arithmetic/effect contracts under their assumptions, not whole-program abort freedom.

The Python test suite independently enumerates concrete abstract execution traces for 300 deterministic random resource trees, measures the actual peaks on those traces, and compares them to computed peaks. It tests lattice laws, malformed input, unknown resources, budget boundaries, effect/liveness mismatches, recursive graphs, checked overflow and artifact identity. These are executable regressions, not AnTT theorems.

## 4. Integration gates before a compiler-level abort-freedom claim

1. **Frontend/MIR:** define an opt-in row grammar and canonical elaboration into existing `Effects` and triples. For all reachable MIR operations, callee contracts and implicit drops, prove containment. Resolve call target, callback and destructor behavior; give effects a top for unknown or external bodies. Never infer a verified total claim from syntax alone.
2. **Resource contract:** introduce a semantic judgment, e.g. `resource_bound(entry, stack_available, arena_available, environment)`, with a checked measure for recursive/looping calls, live bytes and ownership. Keep abort-freedom conditional on available resources. Start with a caller-reserved, nonescaping arena and a no-allocation leaf; only later extend to fallible general allocation or a certified allocator. A successful preflight allocation is not a promise about all future operating-system allocations.
3. **Final target witness:** the optimizing backend must produce/check frame sizes and transient stack offsets **after** register allocation, spill insertion, stack alignment, prologue/epilogue, inlining, tailcalls, frame omission and ABI lowering. Account for saved registers, call/return addresses, runtime and startup frames, dynamic stack allocations, unwind/interrupt/signal assumptions, TLS and per-thread quotas. A bounds analysis on pre-optimization MIR alone is insufficient. Bind the witness to exact emitted bytes, target options and final call graph. Reject an unreachable or unknown edge unless proved unreachable or bounded; do not omit it based on a source heuristic.
4. **Composition:** add transition-level invariants to the backend refinement proof. Show every machine-state step (and wrapper/ABI transition) remains within actual committed/reserved resource bounds assuming the validated witness and initial stack/arena ownership. The present theorem expressly permits overflow at any call; a resource proof must discharge that branch, not remove it by flag or alter an error message. Address generic type-table exhaustion and runtime allocation failure separately. Whole-process, multithreaded and hosted claims require their own environment/refinement evidence.
5. **Receipt:** emit a distinct proof result only when the current compiler, contracts, proof inputs, final artifact and resource witness are tied together. An estimates-only plan, hash match, successful native run or even bounded arithmetic theorem must not badge the executable as abort-free. Preserve vanilla Rattle's trusted-base warnings.

### Primary source anchors

The branch is based on fork commit `cdd74814189c2b24d1c4ccb28800c5e6cca530b6`. Relevant upstream code/docs in that checkout:

- [Contract specification and existing named-clause lowering](../../compiler/proving/statements/README.md#naming-the-other-clauses)
- [Effects predicates, including named syscalls and heap overflow](../../logic/generated/src/Prelude/Allowed.antt)
- [Effect semantics and DoesNoMore](../../logic/descriptions/src/Mode.antt)
- [Existing heap-abort restriction example](../../tests/programs/allowing/frugal/src/main.rt)
- [Executable refinement theorem's overflow limits](../../compiler/backend/refinement/README.md#limits)
- [Threat model](../../docs/THREAT_MODEL.md)

The tool does not change these sources. It provides a narrow executable stepping stone for the three questions rather than claiming to resolve general effect inference, human contract comprehension or architecture-wide stack/heap guarantees.
