# Host launch-guard publication review

Review date: 2026-12-27. Scope: local Python composition, CUDA binding, integration
harness, artifact selection, and stated trust boundaries. No GPU execution or
remote receipt verification was performed for this review. Rattle/AnTT proof
internals and the x86 lifter are reviewed separately by the proof/machine-code
reviewer using the repository's required skills.

## Findings resolved during review

1. **Preserve a receipt when cleanup fails.** The reviewed
   `qualify_cuda_integration.py` called `kernel.close()` before writing its JSON
   receipt. A synchronization/unload error could suppress the entire receipt and
   hide the primary error. Close each tracked kernel in an independent exception
   handler, record all cleanup errors, write the receipt, then propagate failure.

2. **Include initialization in the same error/cleanup boundary.** Native-library,
   registry, Torch, and kernel initialization occurred before the main `try`.
   Construct kernels incrementally in a preinitialized dictionary inside that
   `try`, so a backward-kernel initialization failure still closes the already
   loaded forward kernel. If a constructor error exposes a partially initialized
   `error.kernel`, retain it for cleanup retry.

3. **Count submissions immediately.** Increment the submission counter after
   each successful asynchronous `launch()` return, rather than after both
   submissions and synchronization. Otherwise a later failure undercounts work
   already submitted. Completion and submission are different receipt fields.

The parent applied the replacement guidance. A second source inspection confirmed
that setup now occurs inside the receipt/cleanup boundary, partially initialized
kernels are retained, each close is independently caught, receipts are written
before errors are re-raised, and successful submissions are counted separately
from completed pairs. This review did not edit or execute the physical harness.

## Evidence interpretation

- The six native Rattle exports concern integer shape, span, alignment, overlap,
  grid, and partial-CTA row descriptors. Their scope is not CUDA execution.
- The Python planner and Driver API adapter are tested composition layers. The
  adapter's mocked tests traverse actual ctypes callback boundaries, but every
  CUDA response in those tests is fabricated test data.
- `BoundImage` binds exact known cubin, text, and scaffold bytes to a registry.
  It is not a general ELF parser, a proof of arbitrary cubin validity, or a proof
  of the NVIDIA loader or GPU instruction decoder.
- The shipped registry contains only V1, one-row-per-CTA kernels. Eight-row and
  vector4 specifications in tests are explicitly hypothetical host-plan fixtures.
  They provide no V2 GPU execution or speed result.
- The final composition, native-oracle, and mock-driver receipts should name the
  actual library and source hashes. Use the final actual-ELF machine receipt;
  development snapshots are not a substitute for auditing that library.
- Existing core/compiler trust, export adapters and stack setup, Python/ctypes,
  driver observations, stream identity/order, allocation ownership assumptions,
  GPU hardware, and SFU behavior remain outside the complete formal claim.
- Retaining `Buffer.owner` prevents ordinary Python collection of that owner. It
  does not prove that an arbitrary owner actually owns the declared allocation,
  prevent manual release/resizing, or establish safety against another thread
  mutating storage or closing a module concurrently. Callers must preserve those
  conditions.

The final native counts supplied by the parent were 22,893 oracle cases, 240/240
composition cases, and 61/61 mock-driver cases. This local review did not
independently reread those remote receipts and makes no additional execution
claim from those numbers.

## Publication selection

Publish the launch source and proof inputs, build/oracle/control scripts, planner,
CUDA adapter, both test suites, pinned registry, physical integration harness,
and final build/native/composition/mock/actual-ELF receipts. Keep the four source
mutants and manifest under a clearly named negative-controls directory, alongside
their final semantic-rejection evidence. Preserve required final SMT queries,
disassembly, and mutation witnesses where used by the machine receipt.

Exclude `__pycache__/`, `machine-dev-01/`, `machine-dev-01.json`,
`machine_leaves_snapshot.json`, `local_host_structure_receipt.json`, and
`mock_driver_local_receipt.json` from the final evidence set. These are
development or superseded records, not the final native runs.

Exclude `reference_x86_tv.py`: the current machine verifier does not import it;
it targets an older softmax library, contains hard-coded historical paths, and
states a broader set of unrelated export claims. Link to its original experiment
if historical context is useful.

The README should specify the required prepared Rattle toolchain and core paths,
which environment variables override the GETH defaults, and that the physical
harness requires an owned GPU window. A pending physical harness is not a
physical qualification result.
