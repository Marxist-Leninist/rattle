# Phase diagnostic: full core remains unproved

The instrumented compiler completed fresh interface/contracts preparation,
accepted the helper theorem and typing, and rejected all seven deliberate
semantic errors. The full-core command included all 641 pinned proof mappings.
It then stopped at the 4 GiB sampled RSS budget; no complete theorem or typing
result was accepted.

The last of its 23 observed markers was `antt:check`. This interval includes
project transfer/conversion and native facade preparation/checking. The marker
alone does not identify the internal allocation or checker phase.

| Recorded full-core observation | Value |
| --- | ---: |
| Aggregate RSS at pre-cleanup stop | 4,302,901,248 bytes |
| Aggregate virtual address space at stop | 8,242,900,992 bytes |
| Elapsed time at stop | 126.968909315 seconds |
| Complete theorem plus typing accepted | 0 / 1 |

This is an incomplete run, not a logical counterexample or a compiler-speed
measurement. The proof policy retained one thread, theorem depth 2/search 128,
conditional required typing depth 128, an 8 GiB per-process address-space cap,
4 GiB sampled aggregate RSS cap and 1 GiB available-memory/disk floors. Polling
observations may exceed a threshold before the supervisor acts.

The exact run is [50584282704](https://github.com/Marxist-Leninist/rattle/actions/runs/50584282704),
revision `566f2f2d61a261ec0b46c577a78aea1c20115058`.
Its [recipe](https://github.com/Marxist-Leninist/rattle/tree/566f2f2d61a261ec0b46c577a78aea1c20115058)
adds 28 fixed stderr markers to three files at source parent
`4dc633f9d4988f1ef8232f0f9603259134395325`. Removing the marker lines recovers the
original source. Instrumentation can affect timing; no equivalence theorem is
claimed for the rebuilt compiler.

The [durable ZIP](https://github.com/Marxist-Leninist/rattle/releases/download/verification-tools-20261220/Rattle-Compiler-Phase-Diagnostic-50584282704.zip)
is 105,025,406 bytes, SHA-256
`b3e972b2edc67761c42503ce47a2196f8a15491657e2d3985d60812447857597`.
It preserves the exact compiler, retained generator/native image, accepted
helper objects, source records, raw commands and measurements. The `records/`
directory contains the independently read-back small text records and their
root audit; binary objects remain in the ZIP. `preservation-receipt.json`
records public release asset identities. Hashes are observations from trusted
execution, not authenticated-execution or compiler-correctness theorems.

The [matched follow-up](../compiler_release_kept/README.md) adds finer markers
and tests an earlier cache-release call. The native build retains `--unproved`.
