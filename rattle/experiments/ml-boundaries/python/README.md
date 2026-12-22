# Native Rattle worker and Python/PyTorch compatibility

The whole existing byte-worker entry point uses the Rattle dialect: bounded
input, little-endian encoding, buffered output and exit status. Run the worker
directly without Python or PyTorch. The optional tensor adapter still uses
PyTorch to translate strided CPU uint8 tensors and reshape CPU int16 outputs.
This does not port PyTorch itself, CUDA tensors or autograd. No new third-party
source is vendored.

The worker reads up to 65,536 bytes until EOF. It emits two little-endian bytes
for each input byte, encoding four times that byte. It rejects oversize inputs
before emitting any output, with exit status 2. Write errors can leave partial
output; callers must check exit status and exact length. Encoding uses a
fixed 4 KiB scratch buffer instead of a second buffer sized to the entire input.

Use the compiler and standard-library artifacts compatible with fork commit
a1fcbbde3998bcfded484ad5845cb13f01453dd1. Tested compiler SHA-256:
31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a.

    RATTLE_COMPILER=/path/to/compiler RATTLE_BUILT_STD=/path/to/interfaces bash check.sh
    printf '\377' | ./worker | od -An -tx1
    # expected: fc 03

Pass `--torch` for framework compatibility tests or `--proof` to attempt the
arithmetic crate's theorem and MIR typing. Proofs need `RATTLE_CHECKED_CORE`
containing checked, logic.hashes, core/core.rti and core/core.contracts.
If the checked cache omits libraries, supply matching source-library arguments
as a file in `RATTLE_LOGIC_ARGS` (one compiler argument per line). An alternate
matching library hash file can be set with `RATTLE_LOGIC_HASHES`.

Validation: all 256 byte values in 17 fixtures (150,185 elements), including
chunk boundaries, zero input, exact-limit input and oversize rejection. The
PyTorch 2.10 CPU adapter passed noncontiguous, sliced, empty, scalar and wrong
dtype tests. Rattle verified the exact arithmetic crate’s theorem and MIR typing, including
wire length, both encoded bytes, and the two-byte scratch slot bounds. The worker
build remains `--unproved`. The next proof target is preservation of order and
bounds for the complete buffer loop, then refinement through stdin/stdout.
