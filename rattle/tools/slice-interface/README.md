# Replaying slice-reference interfaces (#1816)

This is a standalone diagnosis and tested invocation recipe, not a change to the compiler. It retains borrowed slice signatures.

Upstream report: https://github.com/anthropics/rattle/issues/1816. The original upstream main was checked at `3237c1496bb7566637d2bacf51c67d8c984d4e56`; the lang item is declared in [core/src/slice.rt](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/library/core/src/slice.rt#L56-L62). The report uses a different compiler hash and larger crate. Neither its supplied proof nor that compiler binary was acquired; the exact failure with complete dependencies in the reporter's environment remains unverified.

On the pinned community Preview 2 Linux kit below:
- Running `interface` without library interfaces succeeds for a scalar declaration but rejects the Rust and Rattle read-only slice signatures with the missing `ref_slice` lang item.
- Supplying only the matching `std.rti/.rtc` pair fails because its core dependency is missing. Supplying only codegen interfaces also fails.
- A matched `core.rti` and `core.rtc` from the same kit is sufficient for both minimal slice signatures. Adding the matched std pair also works. Full logic flags alone do not replace dependency interfaces.
- The larger case uses length and first element operations across a crate boundary. The compiler checks the explicit slice-length postcondition in the Rattle dialect with the default tactic; a Rust-dialect caller is then compiled through the full Linux verification path. A count-always-zero mutant is checked separately without weakening the contract.

## Invocation (interface step)

Use the matching standard-library artefacts from the compiler's own build; do not mix kits or pass the current crate's interface as its dependency. For this minimal crate, in the directory with these example files:

```sh
R=/absolute/path/to/rattle-x86_64-linux
P="$R/prove/prebuilt/library"
"$R/rattle" interface --crate-name sliceref --edition sliceref/2021 \
  --output sliceref.rti \
  --interface "$P/core/core.rti" \
  --codegen-interface "$P/core/core.rtc" \
  --codegen-output sliceref.rtc sliceref.rs
```

For `sliceref.rt`, omit the Rust edition option. For a crate using std, add its matching interface/codegen-interface pair, and for proof/typing use the actual contracts for all dependencies. These are not interchangeable with the codegen interface.

Run the complete replay:
```sh
python3 qualify.py "$R" /absolute/path/to/new-scratch-directory
```
The replay verifies the pinned compiler and KIT manifest identity, constructs matching logic args from the pinned recipe, uses isolated output and no credential-bearing environment, runs 15 interface cases plus theorem/typing/bodies steps, one deliberately false postcondition implementation, one linked Linux verdict, and its finite native regression. It uses `--untracked` as a deliberate direct-replay build mode; it does not claim to repair the separate tracked build-graph issue #1817 or prove arbitrary external crate graphs. It does not introduce any proof axioms, compiler changes, unsafe source, external dependencies or live deployment. The explicit functional contract establishes the length relation; first-or-zero is finite-run tested, not claimed fully specified by a postcondition.

### Toolchain pin

Community build: https://github.com/rattle-foundation/rattle/releases/tag/v0.1.0-preview.2 .
Archive `rattle-x86_64-linux.tar.xz` SHA-256 `66f6d9ab1eab50afab4fb327db193996cc01487e0e582042742ddf9201189d79`.
Kit declares commit `af85f4ed9041bf7df397a6970f3e016a6bbbc3bd`. The compiled binary's own version response gives unknown version/commit and x86_64-linux target. Binary SHA-256 `49a6dd26898f02f8bb9246bb3ecb547da404076d3b396b8555c92532fe9a9c2f`; KIT.json SHA-256 `90ee3b04ff4e632c81a15c1fe3c36537e562878bd1b66599a6dc03125b15a773`. Obtain and verify the full archive independently before using the kit. It is a community research preview, not an official security audit.

### Qualified outcome (1 January 2027)

29/29 expected command outcomes met: all 15 interface matrix cases, both crates' five build/proof/type steps, the deliberately false count implementation rejected at its named returns goal, and a linked Linux verdict whose executable completed 38 slices / 76 equality assertions (36 nonempty ranges and two empty slices). This is specific to the pinned community binary, not a validation of the reporter's full application or original upstream build.
