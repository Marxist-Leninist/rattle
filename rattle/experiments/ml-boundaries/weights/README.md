# Sealed weight bytes (experimental)

An opt-in Rattle API for read-only access to an already-sealed Linux memory file.
It doesn't make a mutable disk checkpoint safe to map. The caller prepares
or receives a complete immutable snapshot and retains ownership of its open
descriptor. Concurrent code must not close/reassign that descriptor before
the bridge duplicates it.

The C bridge duplicates the descriptor, requires permanent write, shrink,
grow and new-seal restrictions, and checks that the regular file has exactly
the expected nonzero length. It maps read-only without eagerly copying the
whole input into an application buffer. Closing the source descriptor does
not invalidate the mapping. Rattle owns the mapping, does not expose its raw
pointer, checks every range, and copies only the requested bytes into the
caller's buffer. The bridge also checks each range. Seals protect the snapshot
from normal file writes and truncation, not the process or kernel from
arbitrary corruption. Snapshot creation can require an additional full copy
and memory or swap capacity; this is not a large-model benchmark.

This is an **unproved x86-64 Linux FFI experiment**. It adds no mmap rule to the
verified runtime, no new trusted proof axiom, and no proof verdict for the
executable. Neither the Linux/glibc calls nor the Rattle/C ABI are verified.
The C bridge trusts a valid handle from its Rattle owner. Do not route
untrusted descriptors or handles to the C ABI. The fixture uses only
synthetic test bytes.

## Reproduce

Use an existing matching Rattle compiler and standard library baseline
object/interface cache produced by the fork's child-process build workflow.
The tested source checkout was the fork at
a1fcbbde3998bcfded484ad5845cb13f01453dd1.

    export RATTLE_COMPILER=/path/to/compiler
    export RATTLE_OBJECTS=/path/to/matching/standard-library-objects
    bash build.sh
    python3 test_fixture.py

The checks exercise a native Rattle cross-page read, empty end versus an
out-of-bounds range, unsealed/file-descriptor/length rejection, preservation
after caller close, and 1,000 byte-oracle reads on a fixture.
