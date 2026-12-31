# Inspect a stale handwritten proof without altering the source tree

This isolated reproduction and diagnostic helper is inspired by
[anthropics/rattle#1801](https://github.com/anthropics/rattle/issues/1801).
It is an original arithmetic example, not a compiler fix. The upstream
report says a stale handwritten AnTT answer can obscure whether the
contract still holds. The original prover source inspected was
`3237c1496bb7566637d2bacf51c67d8c984d4e56` (Apache-2.0).

## What is different

`example.rt` requires `x < 100` and says the result is `x + 1`.
`proofs/Lib.antt` explicitly cites the named arithmetic fact
`known.old.is`. Renaming the local to `revised` preserves computation
but breaks that reference. Changing the computation to `x + 2` breaks
the contract as well. Both edits produce the same missing-field error
with the old hand answer. Verify each unchanged edited input with the
explicitly supplied alternate `proofs/Default.antt` (the normal default
tactic only). The first alternate proves and type-checks; the second
exposes the selected unproved goal and a counterexample for x=0.
`proofs/Revised.antt` is a separate repaired hand answer for the
rename-only case.

The helper is deliberately conservative: it takes one trusted
standalone Rattle-dialect source and two explicit single-file AnTT
proof bundles, copies identical source bytes into two fresh trees,
and retains both compiler logs and SHA-256 receipts. Only if the
primary theorem exits 1 with an error anchored to the selected
answer's source line does it run the alternate. A selected goal is
recognized only within the named function's actual diagnostic block.
An unrelated error, no match, timeout or missing result is not a
proof. The primary failure remains process exit 1 even if the alternate
passes. A passing alternate is the result of *that alternative proof*,
not proof that the original handwritten proof was valid. It requires
theorem and typing success with fresh artifacts; no typing/verification
step is skipped. It never removes an answer, modifies user sources,
rewrites a result, or claims that inability to prove a goal alone means
the goal is false. The human must supply the intended alternate proof
and interpret the evidence. This does not integrate into Bazel or
modify the compiler.

## Replay on Linux

The tested toolchain is the independent community preview kit
`rattle-foundation/rattle v0.1.0-preview.2`, declared commit
`af85f4ed9041bf7df397a6970f3e016a6bbbc3bd`; not an official Anthropic
release nor an audited compiler. Get the exact public archive from
https://github.com/rattle-foundation/rattle/releases/download/v0.1.0-preview.2/rattle-x86_64-linux.tar.xz .
Verify SHA-256
`66f6d9ab1eab50afab4fb327db193996cc01487e0e582042742ddf9201189d79`
before extracting into a fresh directory; Python 3.12's tarfile
`filter="data"` disallows unsafe extraction paths. The helper checks
the pinned compiler and KIT.json hashes before executing the compiler;
the archive hash is the integrity check of all contents. This is not
an authenticity guarantee. Use only trusted local source/proof inputs
and the pinned kit in your own isolated environment. Python 3.12+,
x86-64 Linux, no network needed during replay.

```sh
python3 qualify.py /path/to/rattle-x86_64-linux /new/private/work
```

The qualification checks 7 actual CLI cases, 11 conservative classifier
controls, 300 finite arithmetic comparisons (the full x=0..99 domain on
each of 3 separately built, **explicitly unproved** native executables),
input hashes and fresh theorem/typing artifacts. The wrong source is
intentionally false and yields 100 mismatches, including x=0 → 2
instead of 1. This runtime check is not a whole-program verdict.
No change to the trusted proof kernel, no axioms, no live service or
deployment; no claim that the compiler's diagnostic behavior is fixed.

Example of one failing primary/alternate replay (exit 1 is expected):

```sh
python3 diagnose.py /path/to/rattle-x86_64-linux /new/private/diag \
  renamed.rt proofs/Lib.antt proofs/Default.antt \
  --crate stale --function next_small \
  --answer next_small-returns-clause-advance --goal returns-clause-advance
```

Read both `primary/theorem.log` and (if created)
`alternate/theorem.log`, and `diagnosis.json`. The tool recognizes a
limited single-line ANSI-free diagnostic rendering; multi-line or
whole-function answers and arbitrary multi-file projects are out of
scope, as are compiler crashes and dynamic goal-name changes.
It does not infer the mapping of arbitrary proof files or decide
which source revision is correct.
