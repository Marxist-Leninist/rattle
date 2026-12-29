# Native sign-variation accounting for Sturm certificates

Apache-2.0. Companion to the exact host oracle one directory above. The Rattle package proves five bounded scalar helpers: zero-skipping previous sign, sign-change increment, bounded counter, interval count, and additive split conservation. Signs are encoded 0, 1, 2; the count bound is 64. These helpers do not construct or verify the polynomial Sturm chain, and do not prove the mathematical root-count theorem or arbitrary-precision arithmetic. That boundary remains explicit.

## Qualified on published Rattle v0.1.0-preview.4 (Linux x86-64)
* `cargo-rattle prove --offline -j 1 --no-cache --compiler <verified-kit>`: Proved (5 steps, compiler's 51.6s reported interval; guarded wall 82.192s, peak sampled process-group RSS 871,708 KiB). The proved executable exited 42. Disassembly retained four calls to core::hint::black_box followed by comparisons; test fixtures are bounded, not arbitrary external inputs.
* `cargo-rattle test --offline -j 1 --compiler <verified-kit>`: three independent test functions passed. The tests are not themselves the proof.
* Three deliberately wrong function bodies (zero increment, missed flip, and missing split term) separately failed the direct theorem command with RC1 and named failed postconditions; no mutant verdict emitted. Mutants contain the same five helper contracts, without the fixture main.
* Separate finite Python reference covered 88,573 sequences, 841,449 incremental updates and 47,905 split triples. Not native bulk execution.

Kit's logic/stdlib proofs are assumed as supplied; no claim that the checker itself is verified. The library did not fit the compiler's O3 tables under the 4 GiB address-space cap; no optimization speed claim. Previous multiplication-based tactic attempt could not prove the same-sign clause; the unified branch-based implementation avoids that nonlinearity and is the version proved here. Proof and executable hashes are recorded; binaries and prebuilt kit are not included.

