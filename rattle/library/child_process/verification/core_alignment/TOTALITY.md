# Clarification of the existing alignment totality guarantee

The accepted selected theorem also checks the two `align_offset` methods'
existing conditional totality. The earlier description saying that it did
not establish termination was too narrow. This is a scope correction based
on the same frozen source, theorem and typing receipt, not a new checker run.

Core's `src/lib.rt` declares `#![total]`. Neither `ptr.rt` nor
`ptr/addresses.rt` overrides that default with `#[partial]`, and the two
methods change only the permitted panic condition. Under Rattle's documented
semantics, their execution cannot diverge under fair scheduling. An allowed
panic path additionally assumes its panic-report call returns. Stack, heap
and type/layout-limit aborts remain permitted as specified by the model.
For power-of-two alignment, the new panic condition excludes a panic, with
those resource/layout qualifications retained.

The theorem does not specify the returned offset's functional correctness or
minimality. It also does not prove fairness of the actual Linux scheduler,
termination of arbitrary foreign code, compiler preservation or native
execution. A conditional source-model totality result cannot supply those
missing composition theorems.

Primary definitions, pinned to the checked core candidate's source lineage:

- [Core crate default](https://github.com/Marxist-Leninist/rattle/blob/98d5678c7102772f50455a6fce5116865a45cbd4/rattle/library/core/src/lib.rt).
- [Pointer module](https://github.com/Marxist-Leninist/rattle/blob/98d5678c7102772f50455a6fce5116865a45cbd4/rattle/library/core/src/ptr.rt).
- [Actual alignment methods](https://github.com/Marxist-Leninist/rattle/blob/98d5678c7102772f50455a6fce5116865a45cbd4/rattle/library/core/src/ptr/addresses.rt).
- [Contract inheritance and totality](https://github.com/Marxist-Leninist/rattle/blob/98d5678c7102772f50455a6fce5116865a45cbd4/rattle/docs/GUIDE.md).
- [Fairness, panic reporting and permitted limits](https://github.com/Marxist-Leninist/rattle/blob/98d5678c7102772f50455a6fce5116865a45cbd4/rattle/logic/guarantees/README.md).

The accepted execution receipt remains
`d55f0f4628b26f74b2b6f31cb63c485dba5a8d69467270ff5de94f156fdc286c`.
The theorem and typing object hashes are unchanged. Historical evidence
archives retain their original documentation; this clarification supersedes
that one sentence in those historical descriptions.
