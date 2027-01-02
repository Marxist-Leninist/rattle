# Binary projection and output-row attribution

A Rattle C-ABI library with integer contracts and independent numerical tests. This is an optional analysis tool. It does not load checkpoints, execute CUDA, change model weights or alter the compiler.

## Binary sign projection

Let wᵢ be +1 or −1 and qᵢ be integers in [−128, 127]. Write Uᵢ = qᵢ + 128, p for the number of positive signs, S for the sum of U over those signs and T for the total of U. Then the unscaled dot product is

    Σ wᵢ qᵢ = 2S − T + 128n − 256p

The native routine returns the value shifted up by 128n. Widths through 32,768 are supported. The sentinel 2³² denotes inconsistent statistics. The Python binding removes the offset. A caller that uses a signed input sum instead of T must first convert it to this unsigned convention.

For a 560-block model, an optional extra visit j to the final 40 physical layers has physical index 520 + j. A separate logical KV row is 560 + 40k + j for zero-based extra pass k below three and j below forty. Slot 680 is the invalid sentinel. These disjoint cache addresses model full retention. A shared last-loop cache has different semantics. Reuse bytes describe the ideal repeated reads avoided if a block stays resident. They are not a measured bandwidth gain.

## Attribution at a frozen hidden state

Changing one output row gives Δlogit = Σ hᵢ (w′ᵢ − wᵢ). For a quantized head, use the **decoded** rows with their respective scales. Contributions can be ranked or set to zero to test a fixed-state ablation. A large term does not establish neuron causality or guarantee free generation.

Round each signed contribution to the nearest multiple of 2⁻²⁴. Reduce the positive and negative magnitudes separately. With 1,024 lanes the total rounding error is at most 512 integer units. Pass a conservative upper bound for the initial deficit (best competing logit minus target logit). A strict win requires a net shift beyond that bound plus 512. The wrapper allows additional uncertainty in the supplied gap. Caller-supplied hidden states and quantization are outside the proof. Analyze a future checkpoint by recomputing the states and decoded rows for that checkpoint.

## Verification

Set RATTLE_TOOLCHAIN to an x86-64 Linux verified cdylib toolchain containing rattle-cdylib, core_fma, checked_logic, host_logic, logic_profile.json and verdict.hashes. Run with assertions enabled.

~~~sh
python3 verify.py
python3 - <<'PY'
from native_tests import open_library
from analysis_core import binary, lanes, reduce
lib = open_library('build/libpolicy.so')
assert binary(lib, 4, 2, 254, 511) == -3
row = lanes([32768] * 1024)
assert reduce(lib, row, .25)['after'] == 1.75
PY
~~~

The native build checks theorem, typing and final verdict with fallback disabled. The 95 goals cover the declared arithmetic contracts, control flow, index safety and bounds. The sum routine proves a bound, with exact sums independently checked against scalar oracles. Five deliberate defects must fail verification. The compiler, linker, foreign pointer validity and ABI remain trusted. Timing in the sample receipt measures prepared buffers within one process. It excludes network, conversion and model time.
