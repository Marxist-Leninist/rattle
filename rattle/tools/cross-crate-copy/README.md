# Cross-crate associated-field Copy: reproduction and qualified workarounds

This is an original, small two-crate example for [anthropics/rattle#1795](https://github.com/anthropics/rattle/issues/1795). The original issue is about the Rust surface dialect of the Rattle compiler, not rustc. This experiment uses a pinned community preview, not a rebuild of Anthropic's initial commit or the current fork. It does not patch the proof generator.

## Result and recommendation

The baseline stores an associated type `F::Field` in a private generic field and implements `Copy` conditionally. The defining crate's interface, contracts, theorem and typing all pass; the consumer's interface and contracts pass but its by-value `transfer` theorem is refused with the compiler's generated-proof bug and the `.left`/`.right` mismatch reported in the issue. The native, explicitly unproved smoke test still runs, so a successful ordinary binary build is not proof of the theorem.

| Approach | Private field | Trait accepts a non-Copy field | Cross-crate by-value |
| --- | --- | --- | --- |
| Original associated field | yes | yes | proof refused |
| Make field public | no | yes | proof passes |
| Put Copy bound on associated type | yes | no | proof passes |
| Move by-value work to defining crate; consumer takes reference | yes | yes | reference proof passes; API changes |
| Direct field parameter with untagged alias | yes | yes | proof passes; merges types with same field |
| Direct field parameter with format marker | yes | yes | proof passes; format identity retained in tested case |

When the trait is intentionally Copy-only, the associated-type bound is the smallest change. If the trait must accept non-Copy fields and the public API needs value transfer, use a separate representation type with the field as a direct type parameter, retaining a format tag:

```rust
use core::marker::PhantomData;
pub struct PacketData<F, P> {
    field: P,
    format: PhantomData<F>,
}
impl<F, P: Clone> Clone for PacketData<F, P> {
    fn clone(&self) -> Self {
        Self { field: self.field.clone(), format: PhantomData }
    }
}
impl<F, P: Copy> Copy for PacketData<F, P> {}
pub type Packet<F> = PacketData<F, <F as Format>::Field>;
```

The format tag is deliberate: without it, `PacketData<Field>` means two formats with the same field type can become indistinguishable. With `PhantomData<F>`, the tested two formats with the same `Word` field are distinct, and private field access from the using crate is still refused. A non-Copy `Owned` format is constructed, transferred and consumed across crates. These are source-level design changes, not an ABI-preserving drop-in compiler repair: check existing constructors, coherence, type identity, variance, ownership/drop semantics and use of the public representation type before migrating a real API; do not assume equal machine layout for arbitrary parameters. The alias exposes a representation type name, even though its fields are private. Prefer a borrow boundary if changing public type identity is undesirable. No assertion that every associated-type projection or conditional Copy proof is fixed.

## Reproduce locally

Use Python 3.11+ and the x86-64 Linux `v0.1.0-preview.2` [release archive](https://github.com/rattle-foundation/rattle/releases/download/v0.1.0-preview.2/rattle-x86_64-linux.tar.xz) from the independent Rattle Foundation continuation (kit declares commit `af85f4ed9041bf7df397a6970f3e016a6bbbc3bd`; Apache-2.0). This is a pinned binary/kit, not an audited or signed official Anthropics release. The archive is 311381280 bytes, SHA256:

```
66f6d9ab1eab50afab4fb327db193996cc01487e0e582042742ddf9201189d79  rattle-x86_64-linux.tar.xz
```

Verify the complete archive before safely extracting into a fresh isolated directory, then run:

```sh
python3 qualify.py /path/to/rattle-x86_64-linux /path/to/new-scratch
```

The runner checks the compiler and kit metadata hashes, uses the kit's pinned logic paths and standard library dependencies, only local compiler subcommands and no external scripts, credentials or package downloads. It uses edition 2021 for all original .rs fixtures. Every expected failure must have the predicted return code and diagnostic, not just fail somewhere. Logs and results.json are retained locally. Negative controls deliberately fail; the baseline native build is only a smoke test and cannot be called verified. The six values (0, 1, 7, 1024, 2^63, u64::MAX) exercise each variant; the nominal control adds a non-Copy move. The successfully produced Linux verdict applies to that specific example and the pinned trusted base, not arbitrary user code, a totality or functional equality theorem for all values, nor a fix to the compiler. The runtime equality checks are empirical.

## Recorded qualification (30 December 2026)

All 71 expected command outcomes matched (66 successful commands, five intentionally refused checks); all five alternative consumer libraries passed their full theorem and typing steps. Six explicitly unproved native executions completed 145 equality checks in total. The nominal tagged variant additionally linked a full Linux verdict, without `--unproved` or new axioms, and that ELF executed the 25 runtime checks. These are separate empirical checks, not a universal-value functional contract. The final replay produced an executable with ELF SHA256: `6c9618de6297a3c1347ad18f31ec1d867716cc08ed6155c0ae7426d2e321fec9`.
