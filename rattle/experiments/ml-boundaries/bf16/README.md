# Software bfloat16 storage conversions for Rattle

This opt-in module exchanges binary32 and bfloat16 bit patterns using only
integer operations. It does not change MIR types, introduce a foreign ABI,
implement a bf16 arithmetic type, or use AVX-512 BF16. Callers can keep model
weights in 16-bit words and expand on demand for binary32 computation.

- Widening is an exact 16-bit left shift, including signs, zeros, subnormals,
  infinities and NaN sign/payload bits.
- Narrowing uses round to nearest, ties to even (including at signed zero, the
  normal/subnormal transition and overflow thresholds). Narrowing NaNs preserves
  the sign and upper payload bits, sets the quiet bit and never yields infinity.
- The bits-only functions are the wire format API. The convenience f32
  wrappers use to_bits/from_bits; test the desired toolchain before assuming
  signaling NaN preservation across additional floating-point operations.

## Build and test

Use a Rattle compiler and its matching built .rti interfaces. Set
RATTLE_COMPILER, RATTLE_ROOT (the rattle/ directory) and RATTLE_STDLIB_DIR,
then run:

    bash build.sh ./probe
    python3 test_bf16.py ./probe

The test independently ranks adjacent encodings by unsigned representational
distance, resolving ties by parity. It checks all 65,536 bf16 bit patterns,
six rounding cases for each possible retained half, and 200,000 binary32
patterns from a fixed random seed, both via bits and via the typed wrappers.
The native wire probe also rejects incomplete records and unknown operations.

Validated against Scott's fork checkout a1fcbbde3998bcfded484ad5845cb13f01453dd1
with standalone compiler SHA-256
31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a. This is an
unproved native build, not a formal theorem or a test of native bf16 hardware.
