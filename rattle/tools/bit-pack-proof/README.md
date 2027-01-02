# Opt-in bit-packing bound proofs (upstream issue #1828)

[Original report by kei013144](https://github.com/anthropics/rattle/issues/1828), on Anthropic upstream commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`. This is an additive example for this fork, not an upstream patch or a change to the compiler, kernel or global default tactic. It builds on the report's observation that the modulo introduced by a machine shift prevents the ordinary bit-or bound rule from discharging the goal.

## What is proved

`bitpack.rt` implements byte-pair packing as bitwise OR and a shift, returning `usize`, `u32` or `u64`, and word-pair (two u16 values) packing to u64. All four have strict range postconditions, not just a type-width guarantee. The arithmetic alternative is included as a control.

`proofs/Lib.antt` first proves a compositional lemma: if both natural inputs are smaller than 2^k, reducing one operand modulo n cannot increase it, and the bitwise OR also stays below 2^k. It uses the existing `mod-le` and `bit_or-lt-two-pow` lemmas. Two fixed shapes instantiate it at 8+8 and 16+16; add those *local* rules to `with_elements`. The generic rule alone did not automatically discharge the reported goal in an initial trial. This avoids imposing expensive or broad matching rules on unrelated crates.

The bounds are proved by the compiler's theorem and typing pipeline. They do **not** state the full mathematical equality of OR packing with arithmetic addition, nor prove the correctness of a quantizer or binary parser. Runtime comparisons below are finite tests, separate from the range theorems.

## Replay

Use an isolated Linux x86-64 workspace and the community Rattle Foundation release v0.1.0-preview.2 with its proof kit (not an official Anthropic binary). Release: https://github.com/rattle-foundation/rattle/releases/download/v0.1.0-preview.2/rattle-x86_64-linux.tar.xz

- Archive SHA256: `66f6d9ab1eab50afab4fb327db193996cc01487e0e582042742ddf9201189d79`
- Kit reports source commit `af85f4ed9041bf7df397a6970f3e016a6bbbc3bd`.
- Compiler SHA256: `49a6dd26898f02f8bb9246bb3ecb547da404076d3b396b8555c92532fe9a9c2f`
- KIT.json SHA256: `90ee3b04ff4e632c81a15c1fe3c36537e562878bd1b66599a6dc03125b15a773`

Verify archive digest and inspect before extracting. No third-party setup scripts are required. The direct isolated replay uses a fresh output directory; it checks the pinned compiler and KIT.json and passes the kit's checked logic, standard library contracts, matched interfaces and codegen interfaces. It uses `--untracked` in applicable stages, not a claim of fixing the tracked Bazel proof system.

```sh
python3 qualify.py /path/to/rattle-x86_64-linux /path/to/new-output-dir
```

Observed on 2 January 2027:

| Control | Outcome |
| --- | --- |
| Original `with_elements` | four open bounds (`join`, `join_u32`, `join_u64`, `join_words`) |
| Local fixed-width rules | theorem, typing and bodies pass |
| Arithmetic alternative alone, original tactic | passes |
| Incorrect shift by 9, byte bound one too small, word bound 2^31 | all three theorem invocations rejected at named returns clause |
| Full Linux verdict assembled from proofs and compiled bodies, then executed | 65,536 byte pairs x four checks + 144 selected word pairs = 262,288 equality assertions |

21/21 expected command outcomes, including intentional failures. The word test covers 12 boundary/pattern values crossed with themselves, not all 2^32 pairs. No external axioms are added. The complete verdict is linked against prebuilt checked library artifacts; the compiler's exact build origin/reproducibility and a second independent proof kernel are not established by this test. No performance claim or changes to Windows, GPU, training or production. The original official upstream commit is distinct from the tested community kit. The example is opt-in until broader proof saturation/compatibility is independently qualified.
