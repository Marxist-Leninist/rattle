# Checked bounded retry policy

This isolated Rattle module proves that an interrupted operation can consume a
finite retry budget without an unbounded retry loop. It contains no foreign
declarations, no added axioms, and no excluded proof modules. The [opt-in build](../bounded/README.md) invokes this same policy.

## Exact result

`retry(remaining: &mut u32, interrupted: bool) -> bool` is `#[total]`. Its checked
contract says that it returns true exactly when `interrupted` is true and the
old budget is positive. A true result consumes exactly one unit. A false result
preserves the budget exactly. No precondition narrows the `u32` input range.

The zero-budget case therefore returns false unchanged for either Boolean
input. A non-interrupted outcome returns false unchanged for every budget.
An interrupted outcome at `u32::MAX` returns true and leaves `u32::MAX - 1`.
These are consequences of the universally checked contract, not sampled tests.

`exhaust(remaining: u32) -> u32` is also `#[total]`. Its actual loop repeatedly
calls `retry(..., true)`, modeling the worst-case retry policy where every
attempt reports interruption. The invariant is `used + remaining = initial`,
the termination measure is `remaining`, and the postcondition says the returned
number of successful retry decisions equals the initial budget. The last
decision returns false. With the usual first attempt before consulting this
policy, the attempt count is at most `initial budget + 1` as a mathematical
integer. That count is not represented in a `u32` counter in this module.

The proof covers the pure policy and its worst-case driver under core's checked
contracts. It does not prove that a foreign attempt returns, that the scheduler
makes progress, or that a blocked kernel call terminates. Rattle's `#[total]`
guarantee is conditional on its execution assumptions, including no thread
starvation and sufficient resources. The whole core theorem and the native
compiler/FFI/Linux composition remain outside this result. Integrating the
policy must remove retries inside each foreign attempt; otherwise the budget
does not bound that hidden loop.

## Actual check

The frozen run is identified in [summary.json](summary.json):

| Check | Observed result | Elapsed seconds |
| --- | --- | ---: |
| Rattle/AnTT theorem for both functions | Exit 0 | 2.554 |
| Typing proof | Exit 0 | 1.920 |
| Semantic mutant: decrement by zero | Exit 1, expected refusal | 2.785 |

The mutant keeps the original contract and changes only `*remaining -= 1` to
`*remaining -= 0`. The checker identifies the false `consumed` postcondition
with `old = 1`, `new = 1`, and `interrupted = true`. It is a genuine semantic
proof failure, not a parser error, timeout, or resource-limit refusal.

All recorded source, compiler, logic, core artifact, and dependency receipt
hashes matched before and after the run. The compiler ran serially with a
3 GiB virtual-address-space limit and a 180-second step timeout. The measured
cumulative child peak resident set was 452,020 KiB. Input hashes identify the
observed bytes; they are not mathematical soundness claims or immutable file
locks.

Compiler SHA-256:
`31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`.
The reused dependency preparation receipt is
`852ba13cf0a8d52764e03b00c65ae0dd691d22558094e2ac50541da4d13ae1a5`;
it records successful core interface and contract generation, not a full core
theorem. Core interface/typing depth is 128 and contract depth is 2, with the
existing checked logic and exact matching source/cache/artifact bindings.

## Reproduction

Use the same options as [accounting](../accounting/README.md) with
`retry/verify.py` and a new work directory. This proof covers the pure
policy and driver. The hosted adaptation is checked separately.
