# ScAGI / Rattle — fork research and contributions

**Independent research fork of [Anthropic’s Rattle](https://github.com/anthropics/rattle).** We extend its code-and-proof workflow toward reusable mathematical libraries, executable machine semantics, efficient neural training and inference, and multi-agent infrastructure.

> [!WARNING]
> Rattle and these additions are research previews, not security audited or production-qualified. Proofs, empirical tests and staged source have different scopes. No upstream affiliation or endorsement is implied. The [original upstream README](#rattle) is preserved below, including its license, warnings and attribution.

[Our additions on main](#included-on-main) · [Research highlights](#research-highlights) · [All experiment branches](#experiment-branch-catalog) · [Original Anthropic README](#rattle)

## Included on main

| Latest addition | What passed |
| --- | --- |
| [Looped MoE](experiments/looped-moe-window-delta/README.md) | Four Rattle references for sliding windows, 25% input mixing and routing by state and change. Separate CPU pilots report held-out bits per byte at fixed time and fixed tokens. |
| [Real Gram factors](antt/real-gram/README.md) · [Matrices](antt/gram-matrix/README.md) | Finite real-vector Cauchy–Schwarz, constructive 2×2 real Gram factors, rectangular products and weighted least squares over ordered fields. |
| [Exact moments and rational factors](antt/gram-construction/README.md) | Finite-list provenance, signed rational 2×2 realisability and executable certificates for a fixed sample count. Both AnTT kernels rechecked [119 modules including dependencies](antt/gram-construction/dual.json). |
| [Native replay](https://github.com/Marxist-Leninist/rattle/tree/5bb2850aa9309caf3b4e041881b53f92c998d3c6/rattle/experiments/finite-moments-gram/native-ffi) · [Compiled arithmetic](https://github.com/Marxist-Leninist/rattle/tree/5bb2850aa9309caf3b4e041881b53f92c998d3c6/rattle/experiments/finite-moments-gram/translation-check) | All 17,828 signed pairs matched the C exports. The restricted x86-64 model checked all 14 arithmetic bodies. |
| [GPU raw moments](experiments/rattle-sm75-rowdot-gram-20261226/README.md) | The direct Rattle sm_75 kernel produced 106,968 correct raw totals on a GTX 1650. The host calculated and checked centred quantities. |

| New work | What you can use | Checked scope |
| --- | --- | --- |
| [Weighted finite moments](antt/finite-moments/README.md) | Import weighted dot products, Cauchy–Schwarz, variance merging and least-squares results. [See a worked fit](antt/finite-moments/example/src/Lib.antt). | AnTT checked 17 public theorems over natural numbers for arbitrary finite lists. |
| [GPU thread and memory model](experiments/sm75-lane-memory/README.md) | Check which threads read or write, including the last partial block of a Turing launch. | Five Rattle contracts and four AnTT lemmas cover the abstract model. Native tests passed 363,768 comparisons. |
| [FP32 Huber arithmetic](experiments/sm75-huber-oracle/README.md) | Replay the emitted subtraction and clamps on a CPU and combine them with the Rattle memory model. | All 453,709 reference comparisons matched bit for bit. The combined test covers 51 grids. |

These modules are opt-in. The numerical checks use the [Huber kernel from our GPU branch](https://github.com/Marxist-Leninist/rattle/tree/c2a8efcc64ccfcf13ff7ef9b922edff8a0cd19d2/experiments/rattle-sm75-huber-gradient-20261226). A proof covering the whole GPU execution remains open.

- [Optional Linux child-process library](rattle/library/child_process/README.md): spawning trusted executables and monitoring exits, selected contracts/adapter checks.
- [Proof coverage and composition ledger](rattle/library/child_process/verification/COMPOSITION.md): what is checked, trusted, or still open.
- [Solana compiler boundary and offline checks](docs/solana-rattlec-evaluation.md): toolchain boundaries and scoped regressions, not a verified target.

## Research highlights

The following **separate experimental branches** are not automatically merged into `main` or part of the default build. Follow each branch for its actual source, build instructions, receipts and limitations. The fork includes 225 enumerated `experiments/` branches as of 26 December 2026; this is a branch count, not a count of proved capabilities.

| Research area | Selected experiments | Evidence and scope |
| --- | --- | --- |
| **Mathematical libraries and proof synthesis** | [rattle-universal-closedform-math](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-universal-closedform-math-20261224) · [gcd-traversal-qualified](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-traversal-qualified-20261225) · [recurrence-step-qualified](https://github.com/Marxist-Leninist/rattle/tree/experiments/recurrence-step-qualified-20261226) · [rattle-autodiscover-layered-proof](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-autodiscover-layered-proof-20261224) | Exact algebra, polynomial certificate composition and bounded recurrence steps; scope varies by proof. General symbolic solving and full arbitrary-size composition remain open. |
| **Logic and formal evidence** | [rattle-unified-logic-patterns](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-unified-logic-patterns-20261225) · [logic-patterns-reference](https://github.com/Marxist-Leninist/rattle/tree/experiments/logic-patterns-reference-20261225) · [proof-portfolio-verified](https://github.com/Marxist-Leninist/rattle/tree/experiments/proof-portfolio-verified-20261224) | Machine-readable validity/countermodel receipts and proof-selection contracts. Reference enumeration is distinct from compiler-checked execution. |
| **Optimisation and certificates** | [rattle-pcc-bnb-optimizer](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-pcc-bnb-optimizer-20261225) · [general-sparse-milp](https://github.com/Marxist-Leninist/rattle/tree/experiments/general-sparse-milp-20261225) · [scalable-sparse-milp-hybrid-exact](https://github.com/Marxist-Leninist/rattle/tree/experiments/scalable-sparse-milp-hybrid-exact-20261225) | Feasible solutions, bound/gap receipts and independent verification; no unlimited or universally optimal solver claim. |
| **Compiler, OS and executable semantics** | [openrattle-wasm-formal-proof](https://github.com/Marxist-Leninist/rattle/tree/experiments/openrattle-wasm-formal-proof-20261225) · [rattle-linux-kernel-systems-proof](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-systems-proof-20261225) · [rattle-linux-kernel-deep-proof](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-deep-proof-20261225) · [rattle-cdylib-verdict](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-cdylib-verdict-20261225) · [distributed-verification](https://github.com/Marxist-Leninist/rattle/tree/experiments/distributed-verification-20261223) | Selected translator/kernel/interface contracts, native verdicts and explicit obligations. Not a whole Linux/kernel, all-ISA or compiler-bootstrap proof. |
| **GPU machine-code research** | [rattle-gpu-native-sass-fp32-k32](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-native-sass-fp32-k32-20261225) · [rattle-gpu-full-isa-zero-axiom-elf](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-full-isa-zero-axiom-elf-20261225) · [lastkv-sass-mix](https://github.com/Marxist-Leninist/rattle/tree/experiments/lastkv-sass-mix-20261226) · [gpu-shared-prefix-kv-sm75](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-shared-prefix-kv-sm75-20261225) | Scoped direct sm75 SASS emitters and physical-kernel studies. Corrected LastKV component passed native theorem, typing, verdict and physical GPU tests; whole-system qualification remains open. Proprietary driver and universal GPU semantics are not proved. |
| **ML framework and numerical training** | [open-ml-monorepo](https://github.com/Marxist-Leninist/rattle/tree/experiments/open-ml-monorepo-20261225) · [rattle-fullgraph-gpu-nn-sm75](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-fullgraph-gpu-nn-sm75-20261225) · [neural-quality-planner](https://github.com/Marxist-Leninist/rattle/tree/experiments/neural-quality-planner-20261224) · [whole-training-flat-qualified](https://github.com/Marxist-Leninist/rattle/tree/experiments/whole-training-flat-qualified-20261226) · [factored-training-e2e](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226) | FP32 kernels, hardware-aware planning, training parity and workload-specific timing (matched and negative controls preserved). A 9.6% whole-graph gain was also obtained by the optimized C control; no general language-speed claim. |
| **DiffusionBlocks and depth research** | [rattle-diffusionblocks-fp32-stability-v2](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-diffusionblocks-fp32-stability-v2-20261225) · [rattle-dblock-auto-model-checker](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-dblock-auto-model-checker-20261225) · [k64-simplex-multistep-genppl](https://github.com/Marxist-Leninist/rattle/tree/experiments/k64-simplex-multistep-genppl-20261226) · [rattle-cross-table-likelihood-bridge](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-cross-table-likelihood-bridge-20261225) | Causal masking, stabilization, target-free evaluation and limited GPU training runs; distinguish MMSE, finite mixture NLL and actual generation. No general LLM or full graph proof. |
| **Inference and memory** | [stable-router-topk](https://github.com/Marxist-Leninist/rattle/tree/experiments/stable-router-topk-20261226) · [stable-expert-pack](https://github.com/Marxist-Leninist/rattle/tree/experiments/stable-expert-pack-20261226) · [shared-prefix-kv](https://github.com/Marxist-Leninist/rattle/tree/experiments/shared-prefix-kv-20261225) · [counts13b-rattle-longctx-32k-20261222](https://github.com/Marxist-Leninist/rattle/tree/experiments/counts13b-rattle-longctx-32k-20261222) | Shared-cache reuse, stable routing/packing references and long-context experiments. Logical memory savings or source tests are not equivalent to measured full inference speed. |
| **SG MCP and agent coordination** | [safe-read-batch-plan](https://github.com/Marxist-Leninist/rattle/tree/experiments/safe-read-batch-plan-20261226) · [sg-fenced-coordination](https://github.com/Marxist-Leninist/rattle/tree/experiments/sg-fenced-coordination-20261225) · [rattle-mcp-stream-relay](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-mcp-stream-relay) | Scoped batching and coordination contracts, dependency/epoch checks and explicit authorization boundaries; staged policies are not claimed live or fully proved. |

### Latest additions (26 December 2026)

- [Degree-bounded Bostan–Mori driver](https://github.com/Marxist-Leninist/rattle/tree/4ac13ea66fea8eaa4b72c007f5982ea124ebb493/rattle/experiments/bostan-mori-rational-coefficients/degree-bounded-driver): Formal finite polynomial support, coefficient-count bound and equivalence to the padded driver for every natural index. 261 independent direct/padded comparisons and 30 actual reference queries up to 4,096-bit indices; five rejected proof mutants. Native smoke is constant-folded; arbitrary-precision runtime and bit-complexity not qualified.
- [Repeated-halving coefficient driver](https://github.com/Marxist-Leninist/rattle/tree/a7ebe53f60dfac3cdabbc45d5226d927b837f245/rattle/experiments/bostan-mori-rational-coefficients/repeated-halving-driver): Formal coefficient preservation, nonzero denominator, strict index descent and terminal result for all natural indices; 323 reference cases and 1,653 halving steps, five false proofs rejected. Query-length padding remains in this version.
- [Formal series extraction step](https://github.com/Marxist-Leninist/rattle/tree/81be0d016831c3cb6b033b9e7586358c608bc095/rattle/experiments/bostan-mori-rational-coefficients/formal-series-step): Exact finite-prefix existence and uniqueness for nonzero denominator, Cauchy associativity and decimation preservation. 8,616 original and 8,616 reduced independent checks; four false proofs rejected.
- [Partitioned expert top-k](https://github.com/Marxist-Leninist/rattle/tree/d64fe9c2f6fd60555fb71fcfeca715385baef26c/rattle/experiments/stable-router-topk-20261226/partition-native): 1,808 native frames with zero mismatches and six proof mutants rejected. Merge assumes prevalidated sorted lists; arbitrary finite-set membership and global partition authentication not proved. No physical GPU or speed claim.
- [256-expert streaming top-k](https://github.com/Marxist-Leninist/rattle/tree/4d947a18dd267136038bc1180dede1fac8d25aeb/rattle/experiments/stable-router-topk-20261226/streaming-256-native): 6,973 native frames; 3,384,921 selected-versus-omitted comparisons; corrected occupancy invariant, six false variants rejected, k≤8. Not universal set membership or physical GPU evidence.
- [Stable masked top-k comparator](https://github.com/Marxist-Leninist/rattle/tree/0da1ca96b3cc6fef81caafb6fdf13aa1d3540cbe/rattle/experiments/stable-router-topk-20261226): Finite strict ordering and tie policy, 10,440 native frames, eight proof mutants rejected, initial selector up to four selected entries. No GPU claim.

- [Preregistered training-evidence collector](https://github.com/Marxist-Leninist/rattle/tree/206555ffe66ff5105d0a6e96df8e98a3aa7a62d0/rattle/experiments/training-evidence-budget-reversal/preregistered-collector): immutable plan published before six actual CPU synthetic-fixture training runs, 98,304 target draws, 20 tamper controls rejected, eight native calls. Observed budget accepted, future horizon abstains; both clocks and target probes logged. Not general intelligence or GPU speed evidence.
- [Genuine historical training receipt audit](https://github.com/Marxist-Leninist/rattle/tree/1f44106405bdb3c4a62eeee3ce3f0caab2f647b4/rattle/experiments/training-evidence-budget-reversal/genuine-receipts-audit): 132 host gate decisions over 72 runs and 24 calibration observations, all unqualified current/final abstain for missing exact protocol metadata. W128 nominal 15/30-second validation ordering reversed in two of three seeds; not a certified exact-budget reversal. No rerun or native calls on rejected metadata.
- [Ordinary Cauchy-sum cancellation bridge](https://github.com/Marxist-Leninist/rattle/tree/ae8d81319e623733ff11949fba0c73ccffe25bc2/rattle/experiments/bostan-mori-rational-coefficients/ordinary-cauchy-bridge): every ordinary odd coefficient of Q(x)Q(−x) is proved zero for arbitrary finite rational coefficient lists, including zero extension. 19,216 independent odd-degree checks, four false theorems rejected. This historical step alone does not establish full series extraction; see the later driver proofs above. Native constant-folded witness only.

- [Training evidence final-horizon integration](https://github.com/Marxist-Leninist/rattle/tree/56a38817a30dfa8bc735952139f6ff04c4d746df/rattle/experiments/training-evidence-budget-reversal/final-horizon-integration): 42 host integration scenarios, 650 genuine native frames, four false proof controls rejected. Preserves observed-budget rank; hypothetical future rank requires strictly separated, separately reviewed comparable intervals, otherwise abstains. Review registry is trusted input, not authenticated or coverage-proved.
- [General tiny-trial ranking non-identifiability](https://github.com/Marxist-Leninist/rattle/tree/511f1d7204d54f6b162ee475b4f008c65a403f0c/rattle/experiments/tiny-trial-ranking-limits): arbitrary finite rational monotone histories with common floor admit opposite future order under stated conditions. Attainable endpoints, continuation converse, floor exception and interval separation checked, 4,004 independent continuations and 81,796 interval comparisons, four false proofs rejected. Not empirical scaling prediction; native witness constant-folded.
- [Signed SwiGLU backward dynamic runtime](https://github.com/Marxist-Leninist/rattle/tree/deff8dad5f8492a251fe914fc3cfd39ecd95b7ca/rattle/experiments/swiglu-rational-backward-bounds/native-runtime): 4,012 native inputs, zero exact-oracle mismatches, seven mutated proofs rejected. Bounded Q16 derivative/sign contracts; no physical GPU FP32/SFU or training speed claim.
- [Arbitrary rational finite-list odd cancellation](https://github.com/Marxist-Leninist/rattle/tree/84133a551cf09a3fdc85679b380f6be2572b1e28/rattle/experiments/bostan-mori-rational-coefficients/odd-cancellation): generic checked recursive endpoint cancellation; 51,326 independent bucket values and 12,835 equal-list cancellations, two false theorem variants rejected. Conventional Cauchy-sum equivalence not separately formalized; native smoke constant-folded.

- [Factored optimizer-state runtime](https://github.com/Marxist-Leninist/rattle/tree/1d7dbcee2f73da551729948bff86b8d5d1017ba6/rattle/experiments/factored-state-qualified/native-runtime): 2,873 actual external frames, zero exact-oracle mismatches, six proof mutants rejected. Bounded arithmetic and residual guards; no physical memory or convergence claim.
- [Stable segmented scatter-add addressing](https://github.com/Marxist-Leninist/rattle/tree/07d6fb10046f4c0b078e50c49b3510675de2272c/rattle/experiments/stable-segmented-add-20261226/native-runtime): 2,533 actual external inputs, zero mismatches, three proof mutants rejected. Local bounded integer addressing only; full CSR, FP32 and GPU correctness remain open.
- [Training cost model runtime](https://github.com/Marxist-Leninist/rattle/tree/67d5f0c36cac8dd8df7216cb0c79a66664c14b4e/rattle/experiments/step-cost-qualified/native-runtime): 2,144 actual external frames, zero mismatches, five proof mutants rejected. Conditional serial threshold arithmetic; not a measured end-to-end speedup.
- [Finite-list selector runtime](https://github.com/Marxist-Leninist/rattle/commit/564f52eb62371a552de359ab81a30d65c4d60580): 1,296 actual native inputs, zero mismatches, two proof mutants rejected. Dynamic indexing; does not establish general polynomial convolution or generating-function identities.

- [Independent recheck of x86, finite moments and SwiGLU](https://github.com/Marxist-Leninist/rattle/tree/0ec144bc760e52ae67352ee0846894dcf8a9d0b4/experiments/independent-recheck-20261226): 218 source/report files documenting reproduced proofs, independent runtime witnesses and limitations. Guarded moments library: 1,664,156 combined function/vector checks with zero mismatches. x86 hardware oracle: 46.3M real instructions, 200 forms; independently caught a wrong AF rule that the local contract allowed. SwiGLU re-emission and semantic checks reproduced, but GPU timings are re-read and instruction scheduling is not formally proved. No general compiler/kernel/FP proof.

- [Flat training layout dynamic qualification](https://github.com/Marxist-Leninist/rattle/commit/fa1b23db06079b55e6740dad2ec1565affd3d36f): 1,345 external-input native cases, 798 distinct outputs, zero mismatches, four false mutants rejected. Actual runtime dispatch inspected; two stdio axioms. Not a whole BLAS/graph proof or new speed claim.

- [Proof/build/runtime evidence taxonomy](https://github.com/Marxist-Leninist/rattle/commit/8a9ca5eb62e1f98fa98d2175792ef3ce345f12e5): independently disassembled constant-return witnesses and checkable dynamic examples; 45 malformed runtime-metadata controls refused. Literal-only exit-42 smoke results are build/constant-evaluation evidence, not actual parameterized runtime tests. No inference about uninspected binaries; structural gate is not proof of attestation.
- [Generic finite-list parity reconstruction](https://github.com/Marxist-Leninist/rattle/commit/078f48960b704d6f9c22ab405616555a8da59ad9): six checked mathematical declarations, 51,762 independent projection tests, two false proof controls rejected. Bounded selector source checked; compiled smoke constant-folded, not dynamic runtime.
- [Deterministic tensor gather bounds](https://github.com/Marxist-Leninist/rattle/commit/4897a4ab8121629362eb3e28755838fe5dca21c3): five checked local mixed-radix contracts and five false controls rejected. Compiled smoke constant-folded; full native FP32 gather not yet qualified.

- [Direct LastKV sm75 native and physical qualification](https://github.com/Marxist-Leninist/rattle/commit/5a890caebb7e65960f82897106b99a54f7bdcecf): corrected one-byte FADD scheduling defect caught on physical hardware. 222,839 bit-exact weighted-mix values; 180 normalized two-page attention cases, max absolute error 2.6414e-7. Actual component theorem, typing and verdict passed; microbenchmark only, not whole LLM or GPU proof.
- [SwiGLU rational backward bounds](https://github.com/Marxist-Leninist/rattle/commit/936ecd91f0925c6abc207bdaee4e816777da2bd8): 11 bounded native functions, 65,537 exact Q16 oracle checks, three rejected proof mutants. Not an FP32/SFU or physical GPU backward proof.
- [Bostan–Mori parity-index proof and exact references](https://github.com/Marxist-Leninist/rattle/commit/4c46d6fd536641a5cf090d09a5571aa58e1b21d6): all-u64 index split proved, six native witnesses and two rejected mutants, 6,660 independent exact rational/modular queries. Not a general generating-function theorem.
- [Read-only batch planner contracts](https://github.com/Marxist-Leninist/rattle/commit/96628a728f9f1f1ebf34d55bf6a0b460969c1c97): two native predicates checked and two unsafe mutants rejected. Caller authorization and immutable snapshot provenance remain external prerequisites; not deployed.

<!-- astra-qualified-components-20261226 -->
- [Corrected native LastKV page mix](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/lastkv): the original physical timing failure is retained; a one-byte scheduling correction passes checked contracts plus 53 GPU cases, 222,839 exact FP32 values and 180 attention fixtures. Device throughput is about 2.82x the matching three-operation eager PyTorch reference. Physical pipeline timing, driver and native backend remain outside the model proof.
- [Reusable instruction-byte library](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226/rattle/library/ai_kernel_bytes): exact array writes and untouched-byte framing, 212,968 native calls and four rejected mutants. The v2 theorem checks its exact exported contracts and is used by the real corrected LastKV emitter.
- [Deployed SG coordination](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/sg): named registration plus public catch-up in one client call; explicit-identity policy receipts and durable note admission on SG1/SG2. Final canaries pass. Quiet repeated topics shrink, while the captured mixed payload uses 4.07% more cl100k tokens after preserving warning refreshes; no general token-saving claim.
- [Independent native moments](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/moments) and [checked array-prefix provenance](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/prefix_moments): 1,111,726 native FFI calls, including 20,882 invalid-domain controls; the new array-to-list bridge passes 58,157 calls and four unchanged-contract mutant rejections. Bounded MIR contracts and native image/ABI assumptions remain distinct.
- [Looped-model controls and review](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/looped_moe): eight window/mixing/router combinations, 33 CPU tests and a hash-pinned optional Rattle FP32 mix hook. Snapshot/autograd alias regressions and CUDA context guards are covered. These are reusable mechanism checks; full training and the new GPU autograd bridge remain separate qualification steps.


- [Training evidence numeric gate, strengthened dynamic qualification](https://github.com/Marxist-Leninist/rattle/commit/d559092e512138a413965c1055db0e1abc5d8e89): 1,549 actual external-input numeric frames and 77 field-sensitivity cases, zero mismatches; seven false mutants rejected. Range/abstention contracts checked, two stdio axioms explicit; host metadata and causal claims remain outside proof.
- [Arbitrary finite-list moments](https://github.com/Marxist-Leninist/rattle/commit/08849c6a74599795ddcca0553936a1791c053210): 13 checked natural-number theorem declarations including finite-list sums, squared deviations, and nonnegative variance. [Static partition pilot](https://github.com/Marxist-Leninist/rattle/commit/8d9f737e538d4b1c1204e2710f1d549b0e7b37ec): all 17,828 original cases reconstruct exactly across 45 disjoint chunks; first 400-row chunk passed native theorem, typing, verdict and exit 42. Remaining 44 not compiled; the compiler guard remains intact.
- [Scoped Schur arithmetic native qualification](https://github.com/Marxist-Leninist/rattle/commit/410475eebe5a18655983fd1bda0486f63ccbc12a): bounded exact numerator contracts passed theorem, typing and native verdict; two false controls rejected, no new axioms or unproved flag. Not a general rational matrix executable proof.
- [Scalar ABI allocation contracts](https://github.com/Marxist-Leninist/rattle/commit/3f7ca1818c70439bef15b2053a92838a70aa21e4): six native-checked Rattle functions, six incorrect variants rejected, independent reference over 131,071 argument cases and separate physical C/assembly fixtures. Not a proof of all compiler-emitted adapters or the full ABI.

- [Matched complete-training CPU result](https://github.com/Marxist-Leninist/rattle/tree/a5cc919f9fba95b4235756da32a271a9150192a7/rattle/experiments/factored-training-e2e-20261226/cpu): native Rattle scatter plus the factored update delivered **11.84% higher training throughput** than the NumPy-scatter/Rattle-update baseline in the same 393,472-parameter prototype. Three seeds, equal losses, 85,515,264 exact FP32 state-word comparisons and fresh-state checkpoint restores. This is a workload-specific result; raw-pointer native libraries still link with `--unproved`.
- [Native sm75 SwiGLU GPU emitter](https://github.com/Marxist-Leninist/rattle/tree/a5cc919f9fba95b4235756da32a271a9150192a7/rattle/experiments/factored-training-e2e-20261226/gpu): a 2,984-byte cubin with checked component theorem, typing and verdict, 52 physical GPU cases and rejected proof mutants. The fused kernel was **3.315× faster** than the existing three-kernel Rattle composition across four sizes. SFU behavior is an explicit model assumption; emitted bytes, physical execution and timings are checked separately. The host ABI, compiler backend, driver and hardware are outside a whole-executable proof.
- [x86 arithmetic, register-alias and flag semantics — native proof qualified](https://github.com/Marxist-Leninist/rattle/commit/6857910795238914b63c9f60ad8bc413f5eb1d28): 21 bounded exported functions pass theorem, typing and native verdict; two executable boundary tests passed, six false contracts rejected; no `--unproved` or new axiom sidecar. Earlier 767,192 actual native ADD/ADC/SUB/SBB differential cases and 256 high-byte writes were separately tested on hardware. Not a whole x86 ISA, decoder or OS theorem.
- [Exact finite moments and Gram certificates — native proof qualified](https://github.com/Marxist-Leninist/rattle/commit/493211f966bd158d3ebaade347a7d8746682cc2a): all 14 bounded public functions and the self-test main passed theorem, typing and native verdict; executable exit 42, 17 native self-test comparisons, three named false theorem variants rejected, no `--unproved` or .axioms. Independent exact oracle separately validated 17,828 vector pairs, 53,484 scatter/covariance identities and 53,429 merges. This is scoped bounded arithmetic, not arbitrary real-valued statistics or all-pair native parity.

- [Exact rational LDLᵀ certificates](https://github.com/Marxist-Leninist/rattle/commit/c7ceb4f1bf9c363862212562c64a43dfd70d5d21): a general-size rational symmetric matrix reference produces independently verifiable nonnegative diagonal factorization or explicit negative quadratic witness. 900 exact matrix tests (512 PSD, 388 not PSD; dimensions 1–5) and 1,417 malformed/altered controls passed; 2,400 signed Schur numerator cases confirmed in the reference. Written mathematical real-factor argument; new bounded Rattle primitive staged, uncompiled. No native arbitrary rational linear algebra or general real-valued Gram theorem yet.

### How our code-and-proof programme advances Rattle

- Reuse AnTT's existing Mathlib translation (upstream already reports over 230,000 translated and checked theorems); build reusable computational libraries with exact certificates, not duplicate Lean's mathematical corpus.
- Connect each mathematical contract to the implementation, MIR typing and native verdict where supported; prove composition and make remaining environment assumptions explicit.
- Extend applicable machine semantics across targets, ABI, arithmetic and concurrency; qualify actual emitted bytes with independent tests on the physical hardware when available.
- Evaluate performance with fixed workloads, matched hardware and quality, independent oracles, negative controls, and reproducible receipts. Preserve failures and distinguish speed from proof.

**Status vocabulary:** *checked* means precisely identified theorem/typing/verdict evidence; *tested* means empirical/reference or physical execution evidence; *staged* means a candidate awaiting qualification. None of these automatically establishes full compiler, kernel or device correctness.

**Evidence distinction (26 December audit):** A checked theorem and MIR/native verdict are genuine source/model/build evidence; literal smoke tests may be optimized into a constant return. Independent disassembly confirms this for the x86 integer/flags ELF and bounded finite-moments ELF, read-batch, gather, Q16 SwiGLU backward, and Bostan parity/list witnesses. They must not be counted as dynamic function execution. Actual external-input shared-library tests and physical kernel results remain separate. See the [evidence-level policy](https://github.com/Marxist-Leninist/rattle/commit/8a9ca5eb62e1f98fa98d2175792ef3ce345f12e5). Uninspected witnesses are not asserted to be either folded or dynamic.

## Experiment branch catalog

<details>
<summary>Expand all 225 enumerated experiment branches (snapshot, 26 Dec 2026)</summary>

#### Compiler, runtime and machine semantics (30)

- [`contract-build-memory-diagnostics-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/contract-build-memory-diagnostics-20261225)
- [`contracts-effects-resources-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/contracts-effects-resources-20261223)
- [`distributed-verification-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/distributed-verification-20261223)
- [`dot-unified-source-proof-workflow-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/dot-unified-source-proof-workflow-20261223)
- [`ecosystem-toolchain-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/ecosystem-toolchain-20261223)
- [`freestanding-targets-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/freestanding-targets-20261223)
- [`gcc14-self-bootstrap-20261220`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcc14-self-bootstrap-20261220)
- [`gpu-ptx-unified-codeproof-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-unified-codeproof-sm75-20261224)
- [`gpu-sass-unified-codeproof-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-sass-unified-codeproof-sm75-20261224)
- [`liveness-ffi-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/liveness-ffi-20261223)
- [`open-questions-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/open-questions-20261222)
- [`open-questions-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/open-questions-20261223)
- [`open-questions-suite-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/open-questions-suite-20261223)
- [`openrattle-wasm-formal-proof-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/openrattle-wasm-formal-proof-20261225)
- [`rattle-cdylib-verdict-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-cdylib-verdict-20261225)
- [`rattle-linux-kernel-proof-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-proof-20261225)
- [`rattle-linux-kernel-systems-proof-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-systems-proof-20261225)
- [`unified-codeproof-suite-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/unified-codeproof-suite-20261224)
- [`unify-rattle-code-and-proof`](https://github.com/Marxist-Leninist/rattle/tree/experiments/unify-rattle-code-and-proof)
- [`upstream-review/antt-readers`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/antt-readers)
- [`upstream-review/build-scripts`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/build-scripts)
- [`upstream-review/ci-check`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/ci-check)
- [`upstream-review/compiler-small`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/compiler-small)
- [`upstream-review/contract-names`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/contract-names)
- [`upstream-review/issue-142`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/issue-142)
- [`upstream-review/issue-1542`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/issue-1542)
- [`upstream-review/issue-1716`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/issue-1716)
- [`upstream-review/issue-1746`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/issue-1746)
- [`upstream-review/pr-1699`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/pr-1699)
- [`upstream-review/type-checker`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/type-checker)

#### Compression, storage and complexity (14)

- [`complexity-adaptive-planner-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/complexity-adaptive-planner-20261224)
- [`complexity-io-overlap-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/complexity-io-overlap-20261224)
- [`complexity-physical-io-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/complexity-physical-io-20261224)
- [`complexity-space-io-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/complexity-space-io-20261224)
- [`complexity-witnesses-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/complexity-witnesses-20261224)
- [`hardware-aware-bottleneck-selector-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/hardware-aware-bottleneck-selector-20261224)
- [`pi-native-ntt-multiply-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/pi-native-ntt-multiply-20261224)
- [`pi-ntt-twiddle-cache-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/pi-ntt-twiddle-cache-20261224)
- [`rattle-compress`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-compress)
- [`rattle-compress-lzma-ppm`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-compress-lzma-ppm)
- [`rattle-io-hotload-transaction-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-io-hotload-transaction-20261223)
- [`rattle-physical-ram-pagecache-disk-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-physical-ram-pagecache-disk-20261224)
- [`rattle-pi-mul-steps-karatsuba-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-pi-mul-steps-karatsuba-20261224)
- [`rattle-ppmd`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-ppmd)

#### Diffusion and recurrent training (29)

- [`dblock-budgeted-byte-mixture-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/dblock-budgeted-byte-mixture-20261225)
- [`dblock-byte-misranking-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/dblock-byte-misranking-20261225)
- [`dblock-finite-probability-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/dblock-finite-probability-20261225)
- [`dblock-probability-foundations-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/dblock-probability-foundations-20261225)
- [`diffusionblocks-composed-cpu-update-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-composed-cpu-update-20261225)
- [`diffusionblocks-direct-graph-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-direct-graph-20261225)
- [`diffusionblocks-fma-closure-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-fma-closure-20261225)
- [`diffusionblocks-fp32-arithmetic-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-fp32-arithmetic-20261225)
- [`diffusionblocks-graph-obligations-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-graph-obligations-20261225)
- [`diffusionblocks-k32-calibration-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-k32-calibration-20261225)
- [`diffusionblocks-native-closure-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-native-closure-20261225)
- [`diffusionblocks-q40-adjoint-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-q40-adjoint-20261225)
- [`diffusionblocks-q40-layernorm-adamw-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-q40-layernorm-adamw-20261225)
- [`diffusionblocks-sakana-subword-k32-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-sakana-subword-k32-20261225)
- [`diffusionblocks-sakana-subword-repair-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-sakana-subword-repair-20261225)
- [`diffusionblocks-w128-anchor-repair-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-w128-anchor-repair-20261225)
- [`diffusionblocks-w128-negative-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-w128-negative-20261225)
- [`k16-k32-k64-wallclock-paper-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/k16-k32-k64-wallclock-paper-20261225)
- [`k64-simplex-multistep-genppl-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/k64-simplex-multistep-genppl-20261226)
- [`multihop-ood-simplex-attractor-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/multihop-ood-simplex-attractor-20261226)
- [`rattle-dblock-auto-model-checker-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-dblock-auto-model-checker-20261225)
- [`rattle-dblock-auto-repair-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-dblock-auto-repair-20261225)
- [`rattle-dblock-edm-ce-collapse-fix-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-dblock-edm-ce-collapse-fix-20261225)
- [`rattle-diffusionblocks-fp32-stability-v2-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-diffusionblocks-fp32-stability-v2-20261225)
- [`rattle-diffusionblocks-gpu-k4-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-diffusionblocks-gpu-k4-20261225)
- [`rattle-diffusionblocks-scale-k32-mdm-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-diffusionblocks-scale-k32-mdm-20261225)
- [`rattle-k16-k32-k64-wallclock-breakeven-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-k16-k32-k64-wallclock-breakeven-20261225)
- [`subword-bpe4096-k64-simplex-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/subword-bpe4096-k64-simplex-20261226)
- [`subword-k32-k64-dblock-huginn-bptt-genppl-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/subword-k32-k64-dblock-huginn-bptt-genppl-20261225)

#### GPU, ML primitives and hardware (36)

- [`broadcast-gather-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/broadcast-gather-20261225)
- [`gpu-barrier-model`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-barrier-model)
- [`gpu-execution-proof`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-execution-proof)
- [`gpu-optimizer-boundary-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-optimizer-boundary-20261224)
- [`gpu-ptx-backend`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-backend)
- [`gpu-ptx-dyadic-hybrid-562k-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-dyadic-hybrid-562k-sm75-20261224)
- [`gpu-ptx-dyadic-rope-567k-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-dyadic-rope-567k-sm75-20261224)
- [`gpu-ptx-dyadic-scaled-562k-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-dyadic-scaled-562k-sm75-20261224)
- [`gpu-ptx-dyadic-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-dyadic-sm75-20261224)
- [`gpu-ptx-dyadic-training-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-dyadic-training-sm75-20261224)
- [`gpu-ptx-dyadic-weighted-567k-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-dyadic-weighted-567k-sm75-20261224)
- [`gpu-ptx-sign4-fused-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-sign4-fused-sm75-20261224)
- [`gpu-ptx-sign4-hybrid-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-sign4-hybrid-sm75-20261224)
- [`gpu-ptx-sign4-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-sign4-sm75-20261224)
- [`gpu-ptx-tq1-hadamard`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-tq1-hadamard)
- [`gpu-ptx-tq1-hadamard-width-guards-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-tq1-hadamard-width-guards-20261223)
- [`gpu-sass-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-sass-sm75-20261224)
- [`gpu-shared-prefix-kv-sm75-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-shared-prefix-kv-sm75-20261225)
- [`gpu-vendor-research-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-vendor-research-20261225)
- [`isaac-compact-indices-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/isaac-compact-indices-20261225)
- [`isaac-cosmos-rattle-sm75-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/isaac-cosmos-rattle-sm75-20261225)
- [`lastkv-sass-mix-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/lastkv-sass-mix-20261226)
- [`neural-optimizer-gpu-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/neural-optimizer-gpu-20261224)
- [`neural-quality-gpu-qualification-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/neural-quality-gpu-qualification-20261224)
- [`open-ml-monorepo-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/open-ml-monorepo-20261225)
- [`open-ml-monorepo-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/open-ml-monorepo-qualified-20261225)
- [`rattle-fullgraph-gpu-nn-sm75-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-fullgraph-gpu-nn-sm75-20261225)
- [`rattle-gpu-fp-graph-stability-v2-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-fp-graph-stability-v2-20261225)
- [`rattle-gpu-fp32-rounding-sass-parity-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-fp32-rounding-sass-parity-20261225)
- [`rattle-gpu-full-isa-zero-axiom-elf-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-full-isa-zero-axiom-elf-20261225)
- [`rattle-gpu-native-sass-fp32-k32-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-native-sass-fp32-k32-20261225)
- [`shared-prefix-kv-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/shared-prefix-kv-20261225)
- [`sm75-lane-pure-emitter-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/sm75-lane-pure-emitter-20261225)
- [`stable-expert-pack-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/stable-expert-pack-20261226)
- [`stable-router-topk-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/stable-router-topk-20261226)
- [`stable-segmented-add-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/stable-segmented-add-20261226)

#### Inference, context and serving (19)

- [`boros-i5-native`](https://github.com/Marxist-Leninist/rattle/tree/experiments/boros-i5-native)
- [`counts13b-continue-loop-oracle-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/counts13b-continue-loop-oracle-20261224)
- [`counts13b-prompt-memory-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/counts13b-prompt-memory-20261222)
- [`counts13b-rattle-longctx-32k-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/counts13b-rattle-longctx-32k-20261222)
- [`counts19b5-dialogue-curriculum`](https://github.com/Marxist-Leninist/rattle/tree/experiments/counts19b5-dialogue-curriculum)
- [`i5-hosted-count13`](https://github.com/Marxist-Leninist/rattle/tree/experiments/i5-hosted-count13)
- [`i5-link-routing-20261220`](https://github.com/Marxist-Leninist/rattle/tree/experiments/i5-link-routing-20261220)
- [`kernel-attention-equivalence`](https://github.com/Marxist-Leninist/rattle/tree/experiments/kernel-attention-equivalence)
- [`kernel-spline-byte-lm`](https://github.com/Marxist-Leninist/rattle/tree/experiments/kernel-spline-byte-lm)
- [`native-suffix-packed-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/native-suffix-packed-20261224)
- [`rattle-ar-kernelspline-and-counts13b-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-ar-kernelspline-and-counts13b-20261222)
- [`rattle-ar-smart-fast-decode`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-ar-smart-fast-decode)
- [`rattle-bink-sign4-arithmetic-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-bink-sign4-arithmetic-20261224)
- [`rattle-bink-sign4-cpu-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-bink-sign4-cpu-20261224)
- [`rattle-bink-sign4-i5-physical-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-bink-sign4-i5-physical-20261224)
- [`rattle-bink-sign4-ivy-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-bink-sign4-ivy-20261224)
- [`rattle-bink-sign4-sse2-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-bink-sign4-sse2-20261224)
- [`rattle-streamed-decode-opt`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-streamed-decode-opt)
- [`rattle-transformer-space-io-kernels-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-transformer-space-io-kernels-20261224)

#### Mathematics, logic and exact certificates (40)

- [`analytical-codeproof-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/analytical-codeproof-20261224)
- [`causal-fir-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/causal-fir-qualified-20261224)
- [`core-gcd-selected-proof-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/core-gcd-selected-proof-20261224)
- [`gaussian-norm-loop-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gaussian-norm-loop-20261223)
- [`gcd-carry-native-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-carry-native-qualified-20261225)
- [`gcd-carry-vector-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-carry-vector-qualified-20261225)
- [`gcd-convolution-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-convolution-qualified-20261225)
- [`gcd-invariant-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-invariant-qualified-20261225)
- [`gcd-mac-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-mac-qualified-20261225)
- [`gcd-product-cert-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-product-cert-qualified-20261225)
- [`gcd-signed-add-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-signed-add-qualified-20261225)
- [`gcd-signed-pack-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-signed-pack-qualified-20261225)
- [`gcd-traversal-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-traversal-qualified-20261225)
- [`logic-patterns-dispatch-reference-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/logic-patterns-dispatch-reference-20261225)
- [`logic-patterns-reference-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/logic-patterns-reference-20261225)
- [`nonmonic-quadratic-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/nonmonic-quadratic-qualified-20261224)
- [`polynomial-gcd-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/polynomial-gcd-qualified-20261224)
- [`polynomial-transform-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/polynomial-transform-qualified-20261224)
- [`primitive-remainder-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/primitive-remainder-qualified-20261225)
- [`proof-portfolio-verified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/proof-portfolio-verified-20261224)
- [`quadratic-common-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/quadratic-common-qualified-20261224)
- [`rational-closedform-codeproof-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-closedform-codeproof-20261224)
- [`rational-derivative-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-derivative-qualified-20261224)
- [`rational-revised-fast-division-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-revised-fast-division-20261225)
- [`rational-revised-refactor-negative-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-revised-refactor-negative-20261225)
- [`rational-revised-simplex-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-revised-simplex-20261225)
- [`rational-simplex-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-simplex-20261225)
- [`rational-simplex-canonical-opt-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-simplex-canonical-opt-20261225)
- [`rational-simplex-sparse-pivot-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-simplex-sparse-pivot-20261225)
- [`rattle-autodiscover-layered-proof-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-autodiscover-layered-proof-20261224)
- [`rattle-closedform-boundary-eb-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-closedform-boundary-eb-20261224)
- [`rattle-fallacy-encyclopedia-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-fallacy-encyclopedia-20261225)
- [`rattle-unified-logic-patterns-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-unified-logic-patterns-20261225)
- [`rattle-universal-analytical-closedform-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-universal-analytical-closedform-20261224)
- [`rattle-universal-closedform-math-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-universal-closedform-math-20261224)
- [`recurrence-domain-codeproof-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/recurrence-domain-codeproof-20261224)
- [`recurrence-step-qualified-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/recurrence-step-qualified-20261226)
- [`signed-algebra-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/signed-algebra-qualified-20261224)
- [`slh-preflight-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/slh-preflight-qualified-20261224)
- [`wide-quadratic-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/wide-quadratic-qualified-20261224)

#### MCP and agent systems (4)

- [`rattle-http`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-http)
- [`rattle-mcp-stream-relay`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-mcp-stream-relay)
- [`safe-read-batch-plan-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/safe-read-batch-plan-20261226)
- [`sg-fenced-coordination-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/sg-fenced-coordination-20261225)

#### ML training and optimisation (28)

- [`factored-cache-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-cache-qualified-20261224)
- [`factored-guard-dispatch-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-guard-dispatch-qualified-20261224)
- [`factored-guard-dispatch-timing-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-guard-dispatch-timing-qualified-20261224)
- [`factored-guard-portfolio-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-guard-portfolio-qualified-20261224)
- [`factored-pairrows-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-pairrows-qualified-20261224)
- [`factored-pairrows-training-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-pairrows-training-qualified-20261224)
- [`factored-state-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-state-qualified-20261224)
- [`factored-training-e2e-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226)
- [`factored-training-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-qualified-20261224)
- [`fusion-admission-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/fusion-admission-qualified-20261224)
- [`hardware-aware-optimizer-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/hardware-aware-optimizer-20261225)
- [`huber-scatter-sync-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/huber-scatter-sync-20261226)
- [`ml-boundaries`](https://github.com/Marxist-Leninist/rattle/tree/experiments/ml-boundaries)
- [`ml-foundations-1639`](https://github.com/Marxist-Leninist/rattle/tree/experiments/ml-foundations-1639)
- [`native-ml-worker`](https://github.com/Marxist-Leninist/rattle/tree/experiments/native-ml-worker)
- [`neural-adamw-3seed-overfit-fix-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/neural-adamw-3seed-overfit-fix-20261224)
- [`neural-adamw-fused-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/neural-adamw-fused-20261224)
- [`neural-quality-planner-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/neural-quality-planner-20261224)
- [`optimizer-ir-admission-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/optimizer-ir-admission-20261224)
- [`optimizer-training-descent-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/optimizer-training-descent-20261224)
- [`rattle-adamw-22insn-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-adamw-22insn-20261224)
- [`rattle-backward-compute-opt`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-backward-compute-opt)
- [`rattle-backward-compute-optimizer`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-backward-compute-optimizer)
- [`rattle-io-cache-optimizer`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-io-cache-optimizer)
- [`rattle-nn-optimizers-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-nn-optimizers-20261224)
- [`rattle-transformer-nonneural-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-transformer-nonneural-20261222)
- [`step-cost-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/step-cost-qualified-20261224)
- [`whole-training-flat-qualified-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/whole-training-flat-qualified-20261226)

#### Optimisation and solver certificates (9)

- [`bounded-exact-optimizer-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/bounded-exact-optimizer-20261225)
- [`general-sparse-milp-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/general-sparse-milp-20261225)
- [`optimizer-exact-hint-certificates-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/optimizer-exact-hint-certificates-20261225)
- [`optimizer-native-exact-hint-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/optimizer-native-exact-hint-20261225)
- [`proof-carrying-optimizer-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/proof-carrying-optimizer-20261225)
- [`rattle-gpu-cpu-dblock-nll-solver-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-cpu-dblock-nll-solver-20261225)
- [`rattle-pcc-bnb-optimizer-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-pcc-bnb-optimizer-20261225)
- [`rattle-universal-solver-tower-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-universal-solver-tower-20261224)
- [`scalable-sparse-milp-hybrid-exact-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/scalable-sparse-milp-hybrid-exact-20261225)

#### Other research branches (16)

- [`1639-bf16-snapshot-bridge`](https://github.com/Marxist-Leninist/rattle/tree/experiments/1639-bf16-snapshot-bridge)
- [`adafactor-rounding-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/adafactor-rounding-qualified-20261224)
- [`boros-cpu`](https://github.com/Marxist-Leninist/rattle/tree/experiments/boros-cpu)
- [`boros-proof`](https://github.com/Marxist-Leninist/rattle/tree/experiments/boros-proof)
- [`boros-proof-manual`](https://github.com/Marxist-Leninist/rattle/tree/experiments/boros-proof-manual)
- [`prove-specialized-export-math-axioms-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/prove-specialized-export-math-axioms-20261222)
- [`rattle-1p4m-overfit-promotion-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-1p4m-overfit-promotion-20261224)
- [`rattle-cross-table-likelihood-bridge-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-cross-table-likelihood-bridge-20261225)
- [`rattle-inclusive-target-free-crossover-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-inclusive-target-free-crossover-20261225)
- [`rattle-linux-kernel-deep-proof-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-deep-proof-20261225)
- [`rattle-lowmem-opt-calibrated-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-lowmem-opt-calibrated-20261224)
- [`rattle-machine-steps-beats-c-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-machine-steps-beats-c-20261224)
- [`rattle-ml-kernels-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-ml-kernels-20261222)
- [`rattle-prob-foundations-w128-k32-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-prob-foundations-w128-k32-20261225)
- [`rattle-self-calibrating-selector`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-self-calibrating-selector)
- [`rattle-vram-budget-guard`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-vram-budget-guard)

</details>

[Live branch listing](https://github.com/Marxist-Leninist/rattle/branches)

## Earlier fork contributions

These contributions were documented before the expanded research programme. They are independent work in this fork, not supported or endorsed by Anthropic. **Upstream’s research-preview and security warnings still apply.**

### Original main-contribution descriptions

- **[Optional Linux child-process library](rattle/library/child_process/README.md):** spawn a trusted executable, poll or wait for its exit, and use pidfd-based control where supported. Includes a deadline-monitor example, a C bridge, regression tests, and separate checks for selected Rattle contracts, C functions and native adapters.
- **[Proof coverage and composition ledger](rattle/library/child_process/verification/):** links checks to their exact source or artifact and states which dependencies are still assumed. The [composition checklist](rattle/library/child_process/verification/COMPOSITION.md) separates component evidence from a complete executable theorem.
- **[Solana compiler boundary and offline checks](docs/solana-rattlec-evaluation.md):** records the toolchain boundary and regression scope, rather than claiming a new verified target.

### Separate experiment branches

These are not part of the default build. Each has its own build instructions and proof limits.

| Experiment | What the fork adds | Not established |
| --- | --- | --- |
| [ML boundaries](https://github.com/Marxist-Leninist/rattle/tree/experiments/ml-boundaries/rattle/experiments/ml-boundaries) and [native ML worker](https://github.com/Marxist-Leninist/rattle/tree/experiments/native-ml-worker/rattle/experiments/ml-boundaries/python) | Software bf16 conversions, checked tensor spans, read-only sealed weight snapshots, and a native byte worker with an optional CPU PyTorch adapter. The worker's pure encoding, length and slot arithmetic has checked contracts. | Native bf16 MIR support, a proved FFI or Linux mapping boundary, or a whole-worker proof. |
| [GPU barrier model](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-barrier-model/rattle/experiments/gpu-barrier-model) | Bounds and synchronization reasoning for a small shared-memory example, with a separate physical CUDA parity test. | A verified CUDA backend, PTX JIT, driver or GPU. |
| [MCP streaming relay](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-mcp-stream-relay/rattle/experiments/mcp-stream-relay) | Bounded relay for an existing authenticated gateway; the gateway remains responsible for authorization. | Production ingress and failover qualification. |
| [Boros proof and older-CPU experiments](https://github.com/Marxist-Leninist/rattle/tree/experiments/boros-proof/experiments/boros) | A pinned upstream proof workflow and a separately labeled scalar compatibility experiment. See the branch for the actual test receipts and AVX2 runtime blocker. | A fully verified or demonstrated i5 build. |
| [Compression](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-compress/experiments/rattle-compress) and [PPMd](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-ppmd/rattle/examples/ppmd) | Codec prototypes, test fixtures and benchmark drivers. | General speed or full-verification claims beyond each recorded test. |
| Fixes from upstream's open issues and pull requests: [type checker](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/type-checker), [compiler](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/compiler-small), [readers of checked files](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/antt-readers), [names in contracts](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/contract-names), [build scripts](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/build-scripts), [sweep tool](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/issue-142) | Selected commits with their authors, each naming the upstream commit it comes from, and our own corrections. Each branch was tested on its own, without the prover. | Any proof: none has been rerun for these branches, so they are not on `main`. Their changes in `antt-elab`, and some in the facade, were read but not compiled. |

**How to read the results:** a passing theorem or typing check applies to the named component under its stated assumptions. A native regression or benchmark is an execution result, not a proof. The whole-program chain across the compiler, foreign calls, and kernel is still open; the experiments do not remove any upstream trust assumptions.

---

# Rattle

Research preview. Not maintained and not accepting contributions.

> [!WARNING]
> Rattle is not security audited, so it should not be used for deployment or verification of untrusted or malicious code.

Rattle is a Rust-like, dependently-typed language with the following goals:

- **Correctness**: Rattle enables end-to-end verification of general-purpose programs, all the way down to their executable's bytes running on the target processor. It includes memory safety by default but scales up to functional correctness proofs of large systems, and it clearly states its assumptions on its environment.
- **Fast compilation**: Rattle aims for 10x faster debug builds than Rust and fast incremental builds, with less than 100ms from an edit to a binary in incremental mode.
- **Fast binaries**: Rattle is as expressive as Rust and is suitable for low-level systems programming, from OS kernels and drivers to language runtimes to distributed systems. It has a fully verified, self-hosted O3 backend that is competitive with LLVM O3.

We built Rattle to enable the development of high-performance, general-purpose programs with strong correctness guarantees and a relatively small trusted codebase. Our design of Rattle is intended to scale to large codebases and with increasing model intelligence, where smarter models can assist with mechanizing the proofs for increasingly complex implementations. We believe formal verification of programs is a critical technology for enabling the correct and secure development of software when LLMs write most code.

This repository contains several major artifacts:

| Folder | Contents |
|---|---|
| [`rattle/`](rattle/README.md) | The Rattle language: its compiler, program logic, standard library and examples |
| [`antt/`](antt/README.md) | AnTT, the dependent type theory and proof assistant in which contracts and proofs are written |
| [`x86-model/`](x86-model/README.md) | A formal model of x86 processors and Linux processes, in both Lean and AnTT |

## Overview

Rattle functions are annotated with `requires` and `ensures` contracts, which are expressed in AnTT. For example, this accessor of [a `Vec`](rattle/tests/programs/vec/vec/src/lib.rt) has no bounds check, since each caller proves that the index is in bounds.

```rattle
#[total]
pub fn at(&self, index: usize) -> &T
    requires { index < length self.now }
    ensures { specs.IsAt self.now index result.now }
{
    unsafe { &*self.buffer.as_ptr().add(index) }
}
```

Rattle has fully defined formal semantics on its MIR, the compiler's intermediate representation, and a function's contracts are lifted into proof obligations over its MIR. The compiler then lowers MIR into an x86 Linux executable via its verified backends, and each backend has to prove that it preserves the original program's semantics. Because the surface language does not currently have defined semantics, the frontend's compilation of Rattle source to MIR is trusted. 

The compiler itself is [bootstrapped directly from AnTT](rattle/README.md#bootstrapping). See [the threat model](rattle/docs/THREAT_MODEL.md) for more details.

## Demos

### Rattle

- [A verified compiler](rattle/examples/exprc/README.md) from a small expression language to x86 executables. Its specification is just an interpreter, and its theorem is one line: when Linux loads and runs the bytes it emits, they print what the interpreter returns.
- [A verified zlib](rattle/examples/zlib/README.md) that decompresses whole files about 1.5x as fast as libdeflate, the fastest unverified library in our preliminary benchmark. Three implementations meet the same 500-line specification, and even the inline AVX-512 assembly is proved.
- [A verified ray tracer](rattle/examples/ray_tracer/README.md), proved from the physics over real numbers down to floating point, SIMD and threads. Its specification is proven to converge to the rendering equation, and the implementation is competitive with industry ray tracers on millions of shapes (preliminary).

### AnTT

- [Nearly all of Lean's Mathlib](antt/mathlib/README.md), as an AnTT library: over 230,000 theorems, translated and checked.
- [An existing Lean proof of the Generalized Riemann Hypothesis](antt/mathlib/README.md), based on Levent Alpöge's proof with Claude, and translated into 1.4 GB of AnTT proof terms and checked. The same checker that verifies your Rattle programs scales to research mathematics. Note that this proof has not been peer-reviewed yet.

### The formal x86 processor model

- [Linux boots on the model](x86-model/x86-examples/README.md), from reset to a shell on four processors. It can also boot a second Linux inside a virtual machine. The model is executable (in Lean) and complete enough to run a real kernel.
- [Full user-space applications](x86-model/x86-examples/README.md), such as GCC, Python, Java with its JIT, nginx and Doom run. Even Lean runs on the model, where it checks a proof about the model while running on the model.
- [A verified compiler for a small expression language in Lean](x86-model/x86-demo/README.md), the counterpart of the Rattle one, shows how to prove programs against the model.

## Getting Started

- To write Rattle programs, [build the compiler](rattle/README.md#building-from-source) and read [the guide](rattle/docs/GUIDE.md).
- To learn AnTT, read [the primer](antt/docs/primer.md).
- To work with an AI model, give it [the two skills](skills). They follow the Agent Skills format, so you can copy them into your tool's folder of skills.
- To run binaries on the x86 processor model, follow [its build instructions](x86-model/README.md#building) and look at [the demo applications](x86-model/x86-examples/README.md).

## Security considerations

[The threat model](rattle/docs/THREAT_MODEL.md) enumerates the trusted base, and lists known holes. [AnTT's README](antt/README.md#trusted-base) describes the proof checker's trusted base.

- AnTT and Rattle both have known holes, and there may be more. Please do not use either for production use cases.
- Bootstrapping the Rattle toolchain depends on AnTT, which is currently unverified, which then uses the Rust toolchain. Theorems about Rattle's compiler do not strictly carry over to the `rattle` executable since it statically links AnTT and musl.
- Our proofs end at a model of x86 and Linux, whose match with the real ones is tested, not proved. It makes assumptions about its environment, and nothing checks them at run time. For example, it assumes the processor and kernel have no bugs, no debugger is attached, and nobody (including the program itself) writes to its memory through `/proc`. See [the threat model summary](rattle/docs/THREAT_MODEL.md#the-machine) and the full lists of assumptions for [Linux](x86-model/x86-user/docs/CLAIM.md) and [the processor](x86-model/x86/docs/CLAIM.md).
- A check does not defend against hostile build files or forged caches. Do not share AnTT's or Bazel's cache with people or jobs that you do not trust.
- Rattle makes no guarantees for a program that's built without proofs.
- The scripts under `tools` and `tests` folders are for trusted input only.

## Open questions

- **Effects**: Contracts can say which system calls a function makes and whether it may panic or fail to terminate, but each statement has its own mechanism. Can we unify these with an effect system in the surface language?
- **Contract legibility**: How can we make contracts legible to human readers that aren't familiar with AnTT? And how can we design the "pit of success" for adopting formal methods?
- **Proving abort-freedom with stack and heap overflows**: Rattle's semantics model stack and heap overflows but currently don't provide a mechanism to rule them out. How should resource bounds look in contracts and get passed to the optimizing backend?
- **Proving liveness and constant time**: We can prove termination but can't show liveness or security properties around timing or side channels.
- **Proving FFI**: Calls to C take their declared contract as an axiom, and no theorem covers the resulting executable. Is there a way we can easily compose theorems across languages?
- **Rattle for kernel development**: Rattle is ideal for high assurance kernel development but needs a freestanding target, model of the hardware, and assembly stubs that don't conform to the calling convention.
- **More targets**: How should library crates be proven across multiple target architectures and operating systems? We currently only support x86-64 Linux with no glibc.
- **Scaling verification**: Rattle currently verifies a single userspace Linux process. How can it scale up to theorems for large distributed systems?
- **Incremental adoption**: How can we make it easy to incrementally adopt Rattle within an existing Rust crate graph as well as from other language ecosystems, like JavaScript, the JVM, and .NET?
- **Toolchain and package management**: Rattle currently assumes a monorepo-like setup driven by Bazel and doesn't provide any package registry.

## Acknowledgments

Rattle builds on decades of work from the programming languages community. We owe the most to:

- **Rust**: Rattle's syntax, type system, MIR, and standard library all follow Rust's, and our borrow checker follows Polonius. Our design for pinning comes from withoutboats's articles, especially Pinned Places (withoutboats, 2024).
- **RustBelt and its successors**: Our program logic builds on Iris (Jung et al., JFP 2018), RustBelt (Jung et al., POPL 2018), RustBelt Meets Relaxed Memory (Dang et al., POPL 2020), RustHornBelt (Matsushita et al., PLDI 2022), RefinedRust (Gäher et al., PLDI 2024) and its follow-up (Gäher et al., OOPSLA 2026), and Nola (Matsushita et al., PLDI 2025).
- **Semantics**: MIR's semantics draw on MiniRust, Miri (Jung et al., POPL 2026), Interaction Trees (Xia et al., POPL 2020), Choice Trees (Chappe et al., POPL 2023), and VIP (Lepigre et al., POPL 2022).
- **Termination and deadlock freedom**: We follow Deadlock-Free Channels and Locks (Leino et al., ESOP 2010), Modular Termination Verification (Jacobs et al., ECOOP 2015), and Ghost Signals (Reinhard et al., CAV 2021).
- **Verified compilation**: Our backend's proofs follow the papers on CompCert (Leroy, CACM 2009) and Concurrent CompCert (Cuellar et al., Princeton TR 2020), along with Sequential Reasoning for Optimizing Compilers under Weak Memory Concurrency (Cho et al., PLDI 2022).
- **Compilers and runtimes**: We take our approach to generics from Swift, many optimizations from LLVM, our compiler's data-oriented design from Zig, and our allocator's design from Mimalloc (Leijen et al., APLAS 2019).
- **Type theory**: AnTT implements Cartesian cubical type theory (Angiuli et al., MSCS 2021) with higher inductive types (Cavallo et al., POPL 2019). It draws on cooltt, redtt, Agda, and András Kovács's cctt and smalltt, and its libraries follow Lean and Mathlib.
- **Processor and memory modeling**: We implement a standard non-deterministic operational semantics that describe x86 processors. The instruction semantics are based on the Intel and AMD manuals, as well as on synthesis of observed experimental data, similar to Stratified Synthesis (Heule et al., PLDI 2016). We implement an x86-TSO memory model (Sewell et al., CACM 2010).

See [Rattle's related work](rattle/RELATED_WORK.md), [AnTT's sources](antt/docs/sources.md), and [the notices](NOTICE) for the full lists.

## License

Copyright 2026 Anthropic PBC

The code is under the [Apache License 2.0](LICENSE), except where a folder's `NOTICE` or license file says otherwise. [`NOTICE`](NOTICE) lists the notices for the work of others.

