# Isolated Rattle numerical extension example
This uses a native Rattle worker over standard input/output. Python or PyTorch
launches a separate process; no Rattle function is called through a foreign ABI
and no pointers or Python runtime state cross the boundary. For a benign fixed
quantized input example the worker returns four times every input byte in a
little-endian u16 wire format. The PyTorch adapter returns CPU int16 (the values
fit), retains shape and copies noncontiguous inputs; it is not an autograd or
GPU extension.

Input is at most 65,536 bytes until EOF. The worker rejects oversize input before
producing any output. The host adapter validates input size, process success,
and an exact output length. Use an explicitly trusted local worker executable;
this is process separation, not a sandbox for untrusted executables. Startup,
serialization, and copies are per call, so this is a compatibility example,
not a recommendation for an inner training loop or a performance claim.

Pinned compatibility: Scott's fork a1fcbbde3998bcfded484ad5845cb13f01453dd1,
compiler tested SHA-256 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a.
With matching prebuilt Rattle library interfaces:

    RATTLE_COMPILER=/path/to/compiler RATTLE_BUILT_STD=/path/to/interfaces bash build.sh
    python3 test_extension.py
    python3 test_extension.py --torch

The byte function is annotated with an exact value/range contract. Building the
worker uses --unproved. The optional prove.sh checks the pure leaf theorem and
MIR typing against already-built matching core and logic artifacts; even a
successful leaf check does not prove the worker image, byte protocol, caller,
PyTorch binding, Linux, or a foreign ABI. This does not close the in-process
proved-False limitation documented by the fork.
