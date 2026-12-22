# Native Rattle worker and Python/PyTorch compatibility

This ports the complete existing byte-worker entry point to the Rattle dialect:
bounded input, little-endian output, buffering and exit status. Run the worker
directly with no Python or PyTorch installed. The tensor adapter is retained:
it translates a strided CPU uint8 tensor to bytes and returns a CPU int16 tensor
with the original shape. PyTorch itself, CUDA tensors and autograd are not
ported. No new third-party implementation is vendored.

The worker takes up to 65,536 bytes on stdin until EOF and emits two bytes per
input byte, little-endian, encoding four times that byte. It rejects oversize
input before emitting any output (exit 2). Write errors can produce partial
output; callers must check the exit code and size. Output is encoded in a
fixed 4 KiB scratch buffer, not a second buffer sized to the whole input.
No pointers or framework state cross the subprocess boundary.

Use the compiler and standard-library artifacts matching fork commit
a1fcbbde3998bcfded484ad5845cb13f01453dd1. The compiler SHA-256 used for
validation was 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a.

    RATTLE_COMPILER=/path/to/compiler RATTLE_BUILT_STD=/path/to/interfaces bash check.sh
    printf '\377' | ./worker | od -An -tx1
    # expected: fc 03

Pass `--torch` for the compatibility tests or `--proof` to additionally
check the contracts and MIR of the pure arithmetic crate. The latter needs
`RATTLE_CHECKED_CORE` containing checked, logic.hashes, core/core.rti and
core/core.contracts. If the checked cache omits libraries, supply the matching
source-library arguments in `RATTLE_LOGIC_ARGS`, one argument per line.
No source is downloaded by these scripts.

The executable is built with `--unproved`. The arithmetic contracts cover
chunk progress, the 4096-byte scratch-span bound, and adjacency of the
global output intervals. They also prove that recombining the same low and
high byte helpers as little endian yields exactly four times the input.

The native writer now uses the checked chunk endpoint and width helpers.
The theorem does **not** cover the native loop, actual buffer writes,
compiler lowering, stdin/stdout, whole executable, or Python/PyTorch.

`python3 test_chunk_order.py` checks every supported input length and
chunk transition, all scratch lanes, all 256 encoded bytes and an off-by-two
negative control. Add `--worker ./worker --previous /path/to/prior/worker`
to compare both native programs with a Python wire oracle at all 32 chunk
seams and verify rejection of oversized inputs without partial output.
