# Unfinished checked Linux byte-I/O library extension

This is a **source-only port in progress**, not a proved stdin/stdout implementation. The previously qualified pure cubin emitter remains unchanged; no libc stdio, new foreign axioms, unchecked linker or `--unproved` were used here.

## Actual checker result

An ordinary application declaring `#[system_call = "write"]` is rejected by Rattle: only core, alloc, os and std can declare the primitive. We respected that boundary. The isolated designated OS-library extension uses the exact upstream read/write raw ABI (pinned source 3237c1496bb7566637d2bacf51c67d8c984d4e56) and specializes the upstream owned Linux read/write clauses to one borrowed byte. It is not an application masquerading as the OS library and does not replace the rest of the upstream OS crate. The Linux and Io specification definitions are copied from pinned upstream with namespace adaptation and a minimal exact definitional extraction, not new syscall correctness axioms.

**Accepted actual compiler steps** on the existing checked 42-library host/minimal core closure:
- Source os-byte-spaced.rt SHA c04f4cd0e8442499c4eb8ca609c3ee629297492fc3881e62fe6da05fad88d8df.
- Interface SHA 8d33ecddbaead49ba4ab9628ca5346f20c6e9f5c0c34560439502d761bf3fa2a.
- Codegen interface SHA 40ad17b5149aa88777475a335bb58f74103ef52b86d5cae002b12d686f47cd2a.
- Contracts SHA b34738253b6412ba30d84952eae647b2121232b7edd96eee45f682b7b526feaa (RC0).
- Contract log SHA 375e18e49c53d1088d0759e1ebd7ae707953befab78ae5b6d9375bf8dba4a163.

**Theorem blocked**, RC1, log SHA 8883119091c4ae7937392df84074a9e06bcad6fb0e77b88b096baeea7cc43b62. Checker explicitly requires these four manually proved functions because the raw syscall has no plain contract: read_one-by_hand, read_one-io-by_hand, write_one-by_hand, write_one-io-by_hand. No MIR typing, linked executable, syscall execution or actual CLI parity claim for this source. The generated goal cache is hash-pinned in the dependency manifest. Existing pure checked emitter still qualifies independently.

## Concrete source port in progress

manual-port/UPSTREAM-READ-WRITE-REFERENCE.antt extracts the exact pinned upstream hand proofs for slice-based Linux read/write, both plain and owned-IO cases. Its comments and original namespace are retained to prevent mistaking these for the new scalar proofs. UPSTREAM-ABI-REFERENCE.txt shows exact original ABI/wrappers. The direct source dependency manifest verifies 14 local core/std proof source modules (155,983 bytes) staged verbatim under reference-dependencies, with 17 additional immediate source-module dependencies hash-mapped. There are 59 conservatively detected imported modules and 92 textual symbol matches from the source preamble/hand proofs; this is a source inventory, not a complete mechanically minimized or checked dependency closure.

To close each actual generated scalar goal, adapt the upstream proven sequence, not an assertion that the syscall is correct:
1. Connect the generated function's input borrowed byte and fd to the pinned scalar ownership/typing facts. For read, preserve the unique live mutable byte resource and its before/after value; for write, preserve the shared borrowed byte. The original upstream hand proofs use slices_used, nth_lent, measuring, slice_is and byte-list models; the single-byte specialization needs their actual scalar ownership equivalent, not a guessed pointer conversion.
2. Connect the raw address, size 1 and fd to the verified host syscall rule (makes_system_call, host_calls, passing with_u32, filling/sending). Establish the actual extent/lifetime step and exact one-byte request/response resource; do not infer pointer validity merely from numeric address and do not assume on success a read/written count of one.
3. Use the checked Linux denotation and pinned Rule/Steps, Gave/Made and owned log constructors to return the actual signed result and restore/advance the borrowed resource and ownership. Both plain and I/O proofs must be checked; failed/partial/zero transfers have separate behavior. No hidden unverified extents or invented syscall correctness axioms.
4. Build and type the isolated designated OS library using its actual resulting theorem/interface, then link ordinary CLI crate to that theorem and run exact four 2,984-byte outputs, malformed and truncated input, valid/invalid grid, closed pipe/EOF, short/failed writes, EINTR handling. A real CLI verdict must not add stdio foreign axioms or use --unproved. Linux kernel, scheduler, external descriptor identity, signal behavior and machine remain explicit model assumptions.

The referenced full core/std helper contracts are not present in the current minimal core. The next milestone is to establish/link the exact needed core slice/scalar/lending/session proof closure or a checked one-byte specialization against the existing RattleSep/host rules. Copying their source does not establish a theorem. The original upstream hand references use proof-specific crate-local generated goals; merely renaming the original proofs will not prove the new scalar source.

Reproduction: set HOST_CLOSURE and RATTLE to the exact earlier checked compatible host/compiler profile. `check-contracts.sh` reproduces only interface/contracts; its optional theorem attempt should reproduce the known blocker, never treated as a completed proof. Preserve the previous checked pure emitter and all trust boundaries.
