# Core theorem composition and minimum-depth review

The [source review](REVIEW.md) identifies the checked composition machinery and the frontend work required to turn separately checked parts into a complete theorem of the same core crate. The existing CLI does not merge independent selected same-crate theorems into such a result. The existing logical partition combinators are useful targets for a new shared-context assembly path, with exact complete coverage, dependency closure and final typing.

This was a read-only source audit. It ran only compiler `--help`, with no theorem, typing, verdict or CI job. Its explanation of proof depth 2 and typing depth 128 does not supply missing body or linking checks, and it establishes no memory saving.

The [audit archive](Rattle-Core-Composition-Review-20261220.tar.gz) contains the original review plus 44 captured primary-source files and the complete readback manifest. Extract it to inspect the relative `source/` paths cited in the review. The archive is 178,225 bytes with SHA-256 `b787928688cc73a2a21f0767530442c75f97a513ff297eca0ca0bb92f43186fc`. [Source inventory](source-inventory.json) and [audit summary](audit-summary.json) are also available separately. The captured source revision is `a1fcbbde3998bcfded484ad5845cb13f01453dd1`.

Selected core successes remain separately scoped until the complete assembly and final checks actually succeed. The number of source or proof files is not a semantic correctness denominator.
