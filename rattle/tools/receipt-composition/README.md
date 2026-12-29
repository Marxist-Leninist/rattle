# Composing receipt-indexed classification contracts

A self-contained teaching example inspired by [upstream issue #356](https://github.com/anthropics/rattle/issues/356) and its discussion of composing local decisions. The implementation, tests and proof harness here are independent. It models two **synthetic** research-record labels, not a real authorization policy, receipt validator or persistent store.

For a record with a value and a bound, `mark` gives 1 when the value is below the bound **or** the supplied label matches the supplied receipt label. Otherwise it gives 0. At equality with the bound, a matching label matters. All four inputs are arbitrary u64; there is no assumption about uniqueness, freshness or existence of a real receipt. Its separate result-range, below-bound, match and mismatch contracts specify every case.

`ordered` takes two binary marks and guarantees both their sum and their original positions. `classify_pair` composes two calls to `mark` and one to `ordered`. Its six labeled postconditions describe the two records separately. Local correctness and aggregate conservation do not imply that a caller attaches each result to the right record.

Consider value==bound for two different record labels, receipt label matching only the first: the result must be (1, 0). A pair with positions exchanged still has sum 1. This shows why a count-only contract cannot establish order.

## Reproduce

The source is Rattle, not a Rust translation. Use Linux x86-64 with AVX2, Python 3.11+, and a reviewed copy of the pinned community [v0.1.0-preview.2](https://github.com/rattle-foundation/rattle/releases/tag/v0.1.0-preview.2), commit af85f4ed9041bf7df397a6970f3e016a6bbbc3bd. Download its archive separately, verify this SHA256 **before** safe extraction, and keep the bundled proof kit unmodified:

```
rattle-x86_64-linux.tar.xz
66f6d9ab1eab50afab4fb327db193996cc01487e0e582042742ddf9201189d79
```

This is a community preview, not an audited or signed Anthropic compiler. The replay checks the compiler executable and KIT.json identities too. It uses the pinned kit, not an arbitrary current standard library. With a fresh scratch output path:

```sh
ulimit -c 0
python3 rattle/tools/receipt-composition/qualify.py /path/to/rattle-x86_64-linux /tmp/receipt-composition-replay
```

The runner calls the compiler directly and uses no package downloads, additional scripts, credentials, network calls or prod services. It creates isolated source variants and records step status and log hashes. It has per-step timeouts. Allow roughly 4 GB for the release and sufficient RAM.

## Expected qualification

| Candidate | Contract/theorem/typing | Native demonstration |
|---|---|---|
| Ordered composition | All pass | 736 case groups pass (four pairs, 729 small-domain combinations, three u64 boundary cases) |
| Threshold mutant (`<` changed to `<=`) | Contracts generate, theorem rejects unmatched clause | Native assertion traps |
| Callee result swap (`ordered`) | Contracts generate, theorem rejects left and right clauses | Native assertion traps |
| Caller argument swap (`classify_pair`) | Contracts generate, theorem rejects per-record clauses | Native assertion traps |
| Aggregate-only swapped return | The smaller weakened library passes all three stages | Explicit counterexample: sum preserved, slots swapped |

The additional small executable uses exactly the candidate functions, with an unconfined main that prints one example. Its interface, bodies, theorem and Linux verdict pass; the resulting verdict executable prints `first=1 second=0`. The richer exhaustive runtime harness is explicitly an **unproved** native build, not the verdict executable. Neither proof establishes real receipt authenticity, a security boundary, storage, I/O, or downstream side effects. The compiler's checker, pinned prechecked logic/library and platform are trusted; the verdict does not independently verify them. The weak proof is a correct proof of an insufficient specification, not a checker bug.

Both mutation sources and outputs are reproducibly generated, not checked into a production implementation. No claim of new compiler performance or other platform proofs.
