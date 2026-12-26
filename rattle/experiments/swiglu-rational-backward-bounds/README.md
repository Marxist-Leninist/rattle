# Scoped checked rational SwiGLU backward bounds

The already physically qualified sm75 SwiGLU forward is at commit a5cc919f9fba95b4235756da32a271a9150192a7. This separate experiment establishes bounded **integer/rational-surrogate arithmetic**, not a fused GPU backward kernel or actual training speedup.

For real smooth y = g*x*s, s=sigmoid(x), upstream u:
dx=u*g*(s+x*s*(1-s)), dgate=u*x*s.
Under |x|≤20, |g|,|u|≤16, 0≤s≤1 and s*(1-s)≤1/4,
the real magnitude upper bounds are |dx|≤1536 and |dgate|≤320.
The Rattle code implements arithmetic on an exact rational q16 surrogate s=q/65536. It uses the midpoint distance d=|q-32768| and complement 1073741824-d², rather than an unchecked nonlinear solver step. This is mathematically equal to q*(65536-q); the identity was independently exhaustively enumerated over **all 65,537** allowed q values by verify_finite_identity.py. The Rattle checked contracts establish each component representation and bounded arithmetic, including inputs, multiply ranges, supplied prime numerator bound, and resulting magnitude. The equality across the composed midpoint formula and q*(65536-q) is finite-oracle evidence, not a claimed general compiler-derived nonlinear identity theorem.

The exact original direct formula's theorem failed the quarter nonlinear obligation, square identity, and nested multiplication obligations; original-failed includes the diagnostic and the exact source with boundary witness. Original unredacted diagnostic SHA256 4f41887687bfe15cdd53b336913c1883705421a4334e9bb40b32e56d96409c08, original source SHA256 038fe09e5d02d8e55501c608b4ba9ea299ac7c11f04e2f95dbe1c5b8568fb32c. No cap increase or new trusted axiom.

Actual proof/bounds.rt: 11 exports, theorem→typing→verdict RC0; native ELF returned42 from seven explicit witness checks. Deliberately wrong complement (quarter+1), u*g loss, dgate loss rejected RC1 at genuine named proof obligations. Exact generated binary/theorem/typing digests retained as sidecars; no generated binaries or private machine paths distributed. Logs path-redacted. The independent NumPy/Decimal gradient oracle from the original forward-training preparation is retained separately (32,776 pairs, 264 high precision central differences, three detected formula mutants).

Pinned Rattle compiler SHA256 31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a source 8d8f60e36bb5cb3aaa3c847e4aa054e92ffe1003, checked 42-library logic manifest SHA256 7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985; minimal core.rti aa4265f6506a485fc97bf998f04206ee3e29f6804f80ca4dcfe80f069dbd455e, core.contracts 5e9ac94159a5df15ab6b6bc8b193436bfe4c806e6214f8245978fa18442dc315, core.theorem 1cd3969c88dac04a53a95936b70d7028f16cb62a4c0621f573cd9cced356941f, core.typing d6afaec8105f119929ec4d72fa8a321235dc17314cfe454a49a630788871c5a1. Actual one-CPU one-thread 4GiB virtual cap; no --unproved. Needs this exact checked closure for reproduction.

**Not covered:** no FP32/SFU error theorem, no native GPU fused backward, no actual end-to-end training measurement, no proof of machine driver, linking, storage or physical GPU behavior. Correctness of the bounded arithmetic is not a guarantee about arbitrary real, NaN/Inf, unbounded activations or full training. The separate matched actual GPU trainer remains staged, not executed.
