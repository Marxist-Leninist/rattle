# Bounded native GEMM optimization

This experiment replaces the earlier per-column matrix-vector composition with one native batched GEMM launch for the forward operation and two launches for its input gradients. It makes no changes to active trainers, production selectors or the frozen earlier releases.

## Callable interface

The qualified implementation retains `View(buffer, shape)`, `GemmPlan(driver, Buffer, a, b, out)` and `GemmBackwardPlan(driver, Buffer, a, b, dc, da, db)`. The `Buffer` and CUDA-driver helpers are the unchanged earlier Rattle helpers in `native/baseline`. A forward-only caller uses:

```python
from pathlib import Path
import numpy as np
from baseline.train_direct_sass import Driver, Buffer
from rattle_native_gemm import View, GemmPlan

native = Path(__file__).resolve().parent
driver = Driver(native / "baseline/cubins")
try:
    a_host = np.ones((2, 8, 16), dtype=np.float32)
    b_host = np.ones((2, 16, 16), dtype=np.float32)
    a = View(Buffer(driver, a_host.shape, a_host), a_host.shape)
    b = View(Buffer(driver, b_host.shape, b_host), b_host.shape)
    c = View(Buffer(driver, (2, 8, 16)), (2, 8, 16))
    plan = GemmPlan(driver, Buffer, a, b, c)
    plan.validate_values()
    plan.execute()
    driver.sync()
    result = c.buffer.read()
finally:
    errors = driver.close()
    if errors:
        raise RuntimeError(errors)
```

Run with the `native` directory on Python's import path. Default construction requires the saved physical qualification report and recomputes the fixed selection decision. It refuses a missing, changed or unsuccessful admission. Explicit qualification mode is used only by the experiment's numerical/benchmark runner to test the two predeclared proposals.

The geometry domain is exact contiguous FP32 tensors with batch 1 through 8 and each logical M, K and N dimension 1 through 128, on sm75. There is no broadcasting, output aliasing, automatic conversion or numerical fallback. Input values must be finite and have absolute value at most 16. `validate_values()` checks that value precondition outside timed execution; callers that subsequently change values must preserve or recheck it. Shape, allocation identity, capacity, ownership, transpose flags and disjoint output ranges are checked at each launch.

For `C = A @ B`, the backward plan computes `dA = dC @ B.T` and `dB = A.T @ dC`. The transpose flags change the native load addresses; no physical transpose or packing kernel is used. Both plans use zero additional numerical scratch buffers. The unchanged baseline's packing and scratch allocation remain separately available for the matched comparison.

## Fixed reusable loop

`generate_proposals.py` declares exactly two proposals: block widths 128 and 256 with the same one-output-per-thread FP32 FMA reduction. Offline `ptxas` supplies the instruction templates. The strict Rattle build emits the final cubin text into zero-text ELF scaffolds and verifies complete byte identity. No `ptxas` or compiler runs in the timed GPU operation.

The coordinated strict CPU build is recorded in `coord_build_receipt.json`. It uses the pinned source, compiler, checked logic and ordered flags, without `--unproved` or fallback. Reuse that completed build and its output pins through the shared build coordinator before considering a new compilation.

Run a new experiment in a fresh directory so the frozen report and receipts remain intact. The reusable admission commands, after obtaining the separately strict-built structural checker's successful versioned receipt, are:

```bash
python3 cpu_contract_check.py
python3 qualify_prelaunch.py
# Acquire the existing GPU through SG coordination before the next command.
python3 optimize.py --output gpu_report.json
```

`optimize.py` performs the declared numerical, transpose, input-immutability, canary and same-address changed-input replay checks. PyTorch arithmetic is prohibited inside either Rattle execution arm. It times only numerically eligible proposals, retains raw trials, then writes `selection.json` with an admit/reject entry for each proposal. A complete saved report can be checked again without GPU work using `select_candidate.py`; the release verifier also recomputes the decision.

The acceptance rules are fixed in `optimization_protocol.json`: the candidate must improve the geometric mean by at least 1% over the current incumbent, and no workload cell may be more than 5% slower. The initial incumbent is the unchanged Rattle composition. The 128-thread proposal is considered first, followed by 256. Failed correctness, incomplete evidence, unsupported instructions or changed artifact identities prevent admission.

## Comparison and limits

The primary combined index contains six equally weighted cells: three original shapes, each measured as forward-only and forward plus both analytical input gradients. Each cell uses the geometric mean across three seeds of the per-seed median of seven paired trials. Every trial averages ten complete operator invocations. PyTorch is normalized to 100, and larger scores are faster. The same cell summary is used for the 5% regression guard. Raw trials, minimum, maximum and median absolute deviation remain available.

The original three-shape forward-plus-gradients family is also reported separately. Its fresh matched measurements use the current common preallocation protocol; the historical 2.5501716215073826 result is retained with its original five-trial, one-seed protocol. A new mixed-workload index must not be presented as directly comparable to that historical value.

The strict Rattle contracts cover scalar admission, exact indexing/grid calculations and bounded emission. The external PTX audit checks address identities and arithmetic bounds, and the structural cubin checker checks its declared binary-format and instruction-metadata constraints. The compiler explicitly trusts its backend, linker, libc and other code in the image; its manifest states that no theorem covers the executable. This is not a complete NVIDIA floating-point execution refinement proof. Physical numerical and performance results apply to the finite recorded cases and device/software configuration.

Forward-only timing is an FP32 operator result. Forward plus two input gradients is still an operator result. Neither measures an optimizer step, complete Transformer training, Dory Q4 inference, or whole-application response time.
