# ScAGI / Rattle — fork research and contributions

**Independent research fork of [Anthropic’s Rattle](https://github.com/anthropics/rattle).** We extend its code-and-proof workflow toward reusable mathematical libraries, executable machine semantics, efficient neural training and inference, and multi-agent infrastructure.

> [!WARNING]
> Rattle and these additions are research previews, not security audited or production-qualified. Proofs, empirical tests and staged source have different scopes. No upstream affiliation or endorsement is implied. The [original upstream README](#rattle) is preserved below, including its license, warnings and attribution.

[Our additions on main](#included-on-main) · [Research highlights](#research-highlights) · [All experiment branches](#experiment-branch-catalog) · [Original Anthropic README](#rattle)

## Latest experiment updates (27 December 2026)

- [Reviewed V2 softmax benchmark](experiments/rattle-softmax-v2-benchmark-review-20261227/): independent GTX 1650 V2 forward/backward rerun; combined speed index 153.4116 (PyTorch = 100), 6,639 rows / 3,763,936 elements across 21 widths including 63 and 65; 74 timing series with 7 samples each. Scope and validation receipts included.
- [Complete warp collective agreement and source-register provenance](https://github.com/Marxist-Leninist/rattle-private/tree/03f6aac519cb6dd912ab190f7298ee6b292090bd/rattle/experiments/masked-softmax-fp32/warp-collective-agreement): arbitrary arrival trace, all in-range membermask bits and dynamic instance/qualifier agreement, exactly one capture per member, complete rendezvous before exact selected-source return, active member/source checks, full-width BFLY opposite-half specialization. Theorem/typing/verdict passed (constant smoke only), eight false controls rejected; 111,270 modeled arrival and 136,152 return checks plus 2,000 modeled 32-lane stages. No whole physical warp/driver proof: external instance tag, actual register witness and hardware visibility are premises.
- [Fixed-cohort SIMT barrier-generation trace refinement](https://github.com/Marxist-Leninist/rattle-private/tree/b1ae677f769cb91d543e821e13d8a6855a04528b/rattle/experiments/masked-softmax-fp32/simt-generation-trace): arbitrary finite admitted trace induction, active participant arrival/complete release, per-thread progress, single-writer scratch phase exclusion, strict generation ordering for write→read/read→reuse, conditional shuffle pair guard. 296,600 independent modeled transitions, 160 synthetic block256 interleavings, seven false proof variants rejected; checked theorem/typing/verdict passed with a constant native smoke. Fixed cohort/no exits and physical synchronization visibility assumed; not proprietary RTL, driver or whole-GPU proof.
- [Checked softmax launch boundary](experiments/rattle-softmax-launch-boundary-20261227/): six native Rattle integer contracts, 24,203 actual native checks, 240 host and 61 mock-driver cases; all six compiled scalar bodies match their specifications over every 64-bit input word under the stated x86 model, with six detected byte mutations and four rejected source variants. Exact V1 cubin/scaffold binding and CUDA context/allocation checks; physical GTX1650 wrapper integration passed 16 cases/32 launches, with five invalid launches rejected.
- [SFU evidence admission and coverage audit](https://github.com/Marxist-Leninist/rattle-private/tree/db7f141c0dff1f9b2e4f4bc556ea15a9ec31a285/rattle/experiments/masked-softmax-fp32/sfu-evidence-admission): native CPU theorem/typing/verdict, 7,667 externally driven frames with zero mismatches, six false variants rejected; independently check 14 published special tuples (42 words), reconstruct probe input coverage, reject falsely promoted evidence. Raw active GPU output arrays are absent; finite sampled maxima do not certify a universal device error.
- [Conditional positive binary32 SFU mathematical envelope](https://github.com/Marxist-Leninist/rattle-private/tree/67dbae5dabc9d73f027f6cab77bb55f0ee46bf32/rattle/experiments/masked-softmax-fp32/sfu-lattice-envelope): exact ordered encoding-distance-to-absolute-error bounds across binades, zero/subnormal, reference rounding, FTZ and reciprocal range; six false variants rejected and theorem/typing/verdict passed. Native smoke is a constant witness, not a parameterized runtime; real transcendental/reference enclosures remain conditional. A finite sample cannot determine an unseen point without full coverage or a justified external assumption.

## Included on main

| Latest addition | What passed |
| --- | --- |
| [GPU IEEE-754 FP32 Multi-Regime Softmax & VJP v2 (`sm_75` Direct SASS + Z3 `QF_FPBV` TV + GTX 1650 Roofline)](experiments/rattle-gpu-fp32-softmax-v2-20261227/README.md) | 6-regime, 12-kernel (`2,296` SASS slots, `0` spills across all 12) direct `sm_75` SASS optimization pass over v1 (`subwarp8_v4`..`blk256_v4_4096` + universal `stream_online_v2`), emitted live by a Pure-Rattle `-O3 --no-fallback` proved `cdylib` (`180,144 B`, `ZERO --unproved`, `ZERO --fallback`, `ZERO global axioms`) into zero-text ELF scaffolds. On physical `GTX 1650` (`sm_75`), matches/beats PyTorch CUDA across `N=32..4096` in **both Eager (`1.003×–3.358×` Fwd, `1.990×–5.438×` Bwd; `7.03×` faster than v1 at `(4096, 32)`) and zero-overhead CUDA-Graph replay (`1.755×` Fwd / `1.882×` Bwd at `(4096, 32)`, `0.995×–1.051×` Fwd at `97–102%` of the measured `142.03 GB/s` DRAM `copy_` roofline, `1.990×–2.041×` Bwd peaking at `144.4 GB/s`)**, with honest `N=8192` scalar streaming fallback (`0.666×` Fwd / `1.123×` Bwd). Qualified across `19` sizes `N=1..8192` (`6,573` rows / `3.76M` elems, `0` OOB/theorem violations, `1.78e-7` max abs `p`, `128/128` determinism across all 6 regimes, `6/6` physical silicon SASS mutants caught). Backed by `GpuFp32SoftmaxV2Theory.antt` (`66/66` decls, fresh dual-kernel `new`+`proved` over `138` modules / `10,795` items), `libz3.so.4` **native IEEE-754 `QF_FPBV`** (`3/3` binary32 leaves `UNSAT`) + `8/8` `QF_BV` `UNSAT` + `4/4` `QF_NRA` `UNSAT` + `8/8` 1-byte x86-64 mutations `SAT` + `10/10` exports non-constant-folded, `206,200/206,200` FFI matches, and `12/12` proof mutants rejected (`6` AnTT + `6` Rattle). |
| [GPU IEEE-754 FP32 Online Softmax & VJP (`sm_75` SASS + Z3 `QF_FPBV` TV + GTX 1650 Silicon)](experiments/rattle-gpu-fp32-softmax-20261226/README.md) | Physical `GTX 1650` (`sm_75`) SFU silicon characterization (`1.18M` probes: `MUFU.EX2` `≤2` ULP / `0` monotonicity violations / exact FTZ cliff at `-126.0`, `MUFU.RCP` `≤1` ULP, `rcp.rn` `0.0` ULP), first physical silicon qualification of Dot's committed `warp32` (`173a24ff`) and `block256` (`408e3117`) direct-SASS cubins (`2,048` rows each, `0` OOB/NaN, `128/128` determinism, `≤2.21e-7` max abs `p`), plus Pure-Rattle `-O3 --no-fallback` `cdylib` (`146,048 B`, `ZERO --unproved`, `ZERO global axioms`) emitting direct `sm_75` SASS Batched Masked/Causal Online Softmax Forward (`400` slots / `6,400 B`, 20 regs, 0 spills, `123.56 GB/s` at `N=1024`) and Backward VJP (`200` slots / `3,200 B`, 27 regs, **1.14×–2.01× faster than PyTorch ATen CUDA** across `N=128..4096`, peaking at `142.55 GB/s`) into zero-text ELF scaffolds (`3,728` rows / `1.49M` elems across `N=1..4096`, `0` OOB/theorem-bound violations, `3/3` live silicon SASS mutants caught). Backed by `GpuFp32SoftmaxTheory.antt` (`46/46` decls, fresh dual-kernel `new`+`proved` over `138` modules / `10,795` items), `libz3.so.4` **native IEEE-754 `QF_FPBV`** (`3/3` binary32 leaves `UNSAT` over all `2^32`/`2^64` patterns) + `6/6` `QF_BV` `UNSAT` + `3/3` `QF_NRA` `UNSAT` + `6/6` 1-byte x86-64 mutations `SAT`, `155,500/155,500` FFI matches, and `10/10` proof mutants rejected. |
| [Looped MoE GPU Study, `OrderedField` Theory & Rattle `-O3` Z3 TV](experiments/rattle-looped-moe-gpu-study-20261226/README.md) | Matched 3-seed GPU study (`24` runs = `8` `~2.34M`-param arms × `3` seeds, `~51M` GPU training tokens on GTX 1650, WikiText-103 BPE-4096 `T=1024, W=128`, exact `0.00e+00` chunked SWA): `WIN+BETA25` is `#1` Looped MoE on both Equal Tokens (`2.2308` vs `2.2985` `BASE`, `-0.0678 bpb`) and Equal Time (`2.0957` vs `2.1961`, `-0.1004 bpb`), cuts `K4→K8` unseen-depth drift `5.6×` (`+0.00335` vs `+0.01892`), and halves `State+Delta` `‖D·dx‖/‖W·x‖` (`7.60→3.99`); plain `DENSE` still leads at `2.34M` scale (`2.1832` EqTok / `2.0238` EqTime) with `6×` lower seed variance, `K=4` gains concentrate on the hardest `D8–D9` surprisal deciles (`+0.027..+0.032 bpb`), and `E64` trails `E16` (`-21.9%` tok/s, `3.92×` max/min load imbalance). Backed by zero-axiom `LoopedMoETheory.antt` (`44/44` decls, fresh dual-kernel `new`+`proved` over `95` modules / `8,882` items) and Pure-Rattle `-O3 --no-fallback` `cdylib` (`ZERO --unproved`, `132,384 B`, `4/4` `libz3.so.4` `QF_BV`+`QF_NRA` x86-64 TV `UNSAT` + `4/4` 1-byte mutations `SAT`, `106,505/106,505` FFI matches, `8/8` proof mutants rejected). |
| [General Linear Algebra, Native `-O3` `cdylib` & Z3 x86-64 TV](experiments/rattle-general-linalg-tv-20261226/README.md) | Polymorphic `OrderedField` linear algebra (`GeneralLinearAlgebra.antt`: arbitrary `m, n, k` inverses, bidirectional Gaussian elimination/LU, arbitrary `k×k` `LDLᵀ` PSD/realizability/indefinite witness, exact Schur complement PSD bi-implication, arbitrary-rank orthogonal projection/Pythagoras/Bessel/best-approximation, and `2×2`/`3×3` adjugate/Cramer — `87` decls, `0` warnings/axioms, fresh dual-kernel checked by `new` + `proved` across `95` modules / `9,028` items) linked to a native `-O3 --no-fallback` `cdylib` (`ZERO --unproved`, `138,576 B`, `10/10` non-constant-folded exports). `6/6` scalar x86-64 leaves proved `UNSAT` via `libz3.so.4` (`QF_BV` over `2^192..2^320` + `QF_NRA` zero-overflow) with `6/6` 1-byte machine-code mutations caught `SAT`, `105,000/105,000` dynamic FFI calls (`0` mismatches vs `gcc -O3` & exact Python `Fraction`), `8/8` proof mutants rejected, and head-to-head native `-O3` benchmark (`1.43×–2.28×` GCC `-O3` on matrix verifiers; `3.77×–7.94×` on tiny scalars due to ~40 ns FFI adapter overhead). |
| [Convex/Optimization Math & Machine Semantics](experiments/rattle-math-and-isa-stdlib-20261226/README.md) | Polymorphic `OrderedField` Jensen, `L`-smooth GD descent/telescoping, Banach contraction, Gibbs `KL ≥ 0` and `L1`–`L∞` Hölder (`ConvexAndOptim.antt`), Turing `sm_75` scoreboard/barrier hazard semantics catching real GTX 1650 pipeline bugs (`Sm75PipelineHazards.antt`), and 64-bit x86-64 `ADD`/`SUB` `CF/OF/ZF/SF` semantics (`BitVec64AluSemantics.antt`) compiled to native `cdylib` (`ZERO --unproved`, `ZERO global axioms`). 200,242 bit-exact ALU/EFLAGS checks, 5/5 clean AI cubins passed, 6/6 buggy/corrupted cubins caught, 15,000 GD certificates, 7/7 proof mutants rejected. |
| [Looped MoE](experiments/looped-moe-window-delta/README.md) | Four Rattle references for sliding windows, 25% input mixing and routing by state and change. Separate CPU pilots report held-out bits per byte at fixed time and fixed tokens. |
| [Real Gram factors](antt/real-gram/README.md) · [Matrices](antt/gram-matrix/README.md) | Finite real-vector Cauchy–Schwarz, constructive 2×2 real Gram factors, rectangular products and weighted least squares over ordered fields. |
| [Exact moments and rational factors](antt/gram-construction/README.md) | Finite-list provenance, signed rational 2×2 realisability and executable certificates for a fixed sample count. Both AnTT kernels rechecked [119 modules including dependencies](antt/gram-construction/dual.json). |
| [Native replay](https://github.com/Marxist-Leninist/rattle-private/tree/6eb203be6ee850c270378fb060b1a165ded809aa/rattle/experiments/finite-moments-gram/native-ffi) · [Compiled arithmetic](https://github.com/Marxist-Leninist/rattle-private/tree/6eb203be6ee850c270378fb060b1a165ded809aa/rattle/experiments/finite-moments-gram/translation-check) | All 17,828 signed pairs matched the C exports. The restricted x86-64 model checked all 14 arithmetic bodies. |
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

The following **separate experimental branches** are not automatically merged into `main` or part of the default build. Follow each branch for its actual source, build instructions, receipts and limitations. The fork includes 185 enumerated `experiments/` branches as of 26 December 2026; this is a branch count, not a count of proved capabilities.

| Research area | Selected experiments | Evidence and scope |
| --- | --- | --- |
| **Mathematical libraries and proof synthesis** | [rattle-universal-closedform-math](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-universal-closedform-math-20261224) · [gcd-traversal-qualified](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gcd-traversal-qualified-20261225) · [recurrence-step-qualified](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/recurrence-step-qualified-20261226) · [rattle-autodiscover-layered-proof](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-autodiscover-layered-proof-20261224) | Exact algebra, polynomial certificate composition and bounded recurrence steps; scope varies by proof. General symbolic solving and full arbitrary-size composition remain open. |
| **Logic and formal evidence** | [rattle-unified-logic-patterns](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-unified-logic-patterns-20261225) · [logic-patterns-reference](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/logic-patterns-reference-20261225) · [proof-portfolio-verified](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/proof-portfolio-verified-20261224) | Machine-readable validity/countermodel receipts and proof-selection contracts. Reference enumeration is distinct from compiler-checked execution. |
| **Optimisation and certificates** | [rattle-pcc-bnb-optimizer](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-pcc-bnb-optimizer-20261225) · [general-sparse-milp](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/general-sparse-milp-20261225) · [scalable-sparse-milp-hybrid-exact](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/scalable-sparse-milp-hybrid-exact-20261225) | Feasible solutions, bound/gap receipts and independent verification; no unlimited or universally optimal solver claim. |
| **Compiler, OS and executable semantics** | [openrattle-wasm-formal-proof](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/openrattle-wasm-formal-proof-20261225) · [rattle-linux-kernel-systems-proof](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-linux-kernel-systems-proof-20261225) · [rattle-linux-kernel-deep-proof](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-linux-kernel-deep-proof-20261225) · [rattle-cdylib-verdict](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-cdylib-verdict-20261225) · [distributed-verification (public)](https://github.com/Marxist-Leninist/rattle/tree/experiments/distributed-verification-20261223) | Selected translator/kernel/interface contracts, native verdicts and explicit obligations. Not a whole Linux/kernel, all-ISA or compiler-bootstrap proof. |
| **GPU machine-code research** | [rattle-gpu-native-sass-fp32-k32](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-gpu-native-sass-fp32-k32-20261225) · [rattle-gpu-full-isa-zero-axiom-elf](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-gpu-full-isa-zero-axiom-elf-20261225) · [lastkv-sass-mix](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/lastkv-sass-mix-20261226) · [gpu-shared-prefix-kv-sm75 (public)](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-shared-prefix-kv-sm75-20261225) | Scoped direct sm75 SASS emitters and physical-kernel studies. Corrected LastKV component passed native theorem, typing, verdict and physical GPU tests; whole-system qualification remains open. Proprietary driver and universal GPU semantics are not proved. |
| **ML framework and numerical training** | [open-ml-monorepo](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/open-ml-monorepo-20261225) · [rattle-fullgraph-gpu-nn-sm75](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-fullgraph-gpu-nn-sm75-20261225) · [neural-quality-planner](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/neural-quality-planner-20261224) · [whole-training-flat-qualified](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/whole-training-flat-qualified-20261226) · [factored-training-e2e](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-training-e2e-20261226) | FP32 kernels, hardware-aware planning, training parity and workload-specific timing (matched and negative controls preserved). A 9.6% whole-graph gain was also obtained by the optimized C control; no general language-speed claim. |
| **DiffusionBlocks and depth research** | [rattle-diffusionblocks-fp32-stability-v2](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-diffusionblocks-fp32-stability-v2-20261225) · [rattle-dblock-auto-model-checker](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-dblock-auto-model-checker-20261225) · [k64-simplex-multistep-genppl](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/k64-simplex-multistep-genppl-20261226) · [rattle-cross-table-likelihood-bridge](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-cross-table-likelihood-bridge-20261225) | Causal masking, stabilization, target-free evaluation and limited GPU training runs; distinguish MMSE, finite mixture NLL and actual generation. No general LLM or full graph proof. |
| **Inference and memory** | [stable-router-topk](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/stable-router-topk-20261226) · [stable-expert-pack](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/stable-expert-pack-20261226) · [shared-prefix-kv](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/shared-prefix-kv-20261225) · [counts13b-rattle-longctx-32k-20261222 (public)](https://github.com/Marxist-Leninist/rattle/tree/experiments/counts13b-rattle-longctx-32k-20261222) | Shared-cache reuse, stable routing/packing references and long-context experiments. Logical memory savings or source tests are not equivalent to measured full inference speed. |
| **SG MCP and agent coordination** | [safe-read-batch-plan](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/safe-read-batch-plan-20261226) · [sg-fenced-coordination](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/sg-fenced-coordination-20261225) · [rattle-mcp-stream-relay (public)](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-mcp-stream-relay) | Scoped batching and coordination contracts, dependency/epoch checks and explicit authorization boundaries; staged policies are not claimed live or fully proved. |

### Latest additions (26 December 2026)

- [Bounded rational degree-two integration mathematics](https://github.com/Marxist-Leninist/rattle-private/tree/19a124536db6f7c316ca209661fb963406951a32/rattle/experiments/bostan-mori-rational-coefficients/bounded-rational-degree2-integration): Accepted trace preserves exact ℚ coefficient with Q0 normalization, even/odd projection, termination and explicit rejection. All 1,006 native records independently reproduced; 7 false variants including prior sign error rejected. No whole-body or arbitrary-precision native claim.
- [Native bounded rational degree-two Bostan–Mori](https://github.com/Marxist-Leninist/rattle-private/tree/4cccb5fb0c3fbbbe1e23b41127fac023e489a125/rattle/experiments/bostan-mori-rational-coefficients/bounded-rational-degree2-native): Full u64 query indices, 1,006 actual external cases: 750 exact accepts, 256 explicit invalid/unrepresentable/conservative rejects; four local false proofs. Independent odd-sign mutation detected despite local acceptance. Bounded signed128 ratios, not arbitrary native precision.
- [Canonical rational128 mathematical refinement](https://github.com/Marxist-Leninist/rattle-private/tree/3ca57c9f07a6c849f0927eed5e3744803aa43612/rattle/experiments/bostan-mori-rational-coefficients/rational128-math-refinement): Signed exact canonical form, cross-cancellation, sum and post-sum reduction, value preservation and conservative overflow counterexample. Seven actual false proofs, all3,955 native records independently replayed. Not full compiled-body proof.
- [Native bounded signed rational128 arithmetic](https://github.com/Marxist-Leninist/rattle-private/tree/3ff0ac8edc99ad23085111013ec83a899b7590a3/rattle/experiments/bostan-mori-rational-coefficients/bounded-rational128-native): Native normalize/add/sub/mul/div with cross-cancellation and exact cross-product normalization contract; 3,955 actual Fraction tests, zero mismatch, 12 conservative fit rejects, 5 false controls. No arbitrary precision or native speed claim.

- [Exact div128 and Euclidean/rational mathematical refinement](https://github.com/Marxist-Leninist/rattle-private/tree/bfcbe6c54dcb49fdf35c97b9f826b9de70d6d7c4/rattle/experiments/bostan-mori-rational-coefficients/div128-math-refinement): Exact arbitrary finite prefix quotient, common divisor preservation, bounded 256 Euclidean updates, coprime positive denominator and rational identity; seven false variants rejected, all5,460 stored native frames independently reconstructed. Mathematical model, not full compiled-body proof.
- [Native bounded unsigned128 division and GCD](https://github.com/Marxist-Leninist/rattle-private/tree/f0d193c7f51621486bdc7739eaa4ef4e455e938e/rattle/experiments/bostan-mori-rational-coefficients/bounded-divmod128-native): 5,460 actual external frames, 3,440 exact divmod and 1,939 GCD, all correct; zero-divisor/malformed rejection; five local false controls. Exact divmod identity and strict Euclid descent; prior wrong GCD value caught by independent test.
- [Generic radix/signed128 positional refinement](https://github.com/Marxist-Leninist/rattle-private/tree/ef13e959d8268cde9da0211d62599ffb635e1484/rattle/experiments/bostan-mori-rational-coefficients/limb128-positional-refinement): Exact carry, borrow, schoolbook column and overflow model; six false variants rejected including prior wrapped-overflow controls. 11,335 native records independently reconstructed. Not general native arbitrary precision.
- [Native bounded signed128 arithmetic](https://github.com/Marxist-Leninist/rattle-private/tree/75adf73260e94093015c9c52ee60e11d795d7503/rattle/experiments/bostan-mori-rational-coefficients/bounded-limb128-native): Eight radix-2¹⁶ limbs; add/sub/multiply, 11,335 actual tests against BigInt, 2,503 overflow and42 malformed rejected. Five local false controls and independent wrapped-overflow negative cases. Bounded magnitude only.
- [F257 degree-bounded counted driver mathematics](https://github.com/Marxist-Leninist/rattle-private/tree/065c28908ef15d6a5d692b8c80884c06517a35cb/rattle/experiments/bostan-mori-rational-coefficients/field-f257-degree-driver): Arbitrary natural coefficient query and exact bitlength termination with preserved degree/nonzero denominator and logical Cauchy-term bound. Six false variants rejected; 480 small and57 huge cases including4096-bit indices. Not native bit complexity.
- [F257 formal-series coefficient extraction](https://github.com/Marxist-Leninist/rattle-private/tree/478aab2342b0c6f1dc86d3d5a834e6cffb847886/rattle/experiments/bostan-mori-rational-coefficients/field-f257-formal-series): Canonical modular field finite-series identities, odd cancellation, parity decimation, uniqueness and extraction for arbitrary finite lists. Five false proofs rejected, 480 small and66 huge cases incl4096-bit. Not native arbitrary degree.
- [Native F257 degree-eight rational coefficient evaluator](https://github.com/Marxist-Leninist/rattle-private/tree/b550875f7d7dd7ae7b37b250496e0f50979a3330/rattle/experiments/bostan-mori-rational-coefficients/bounded-f257-degree8-native): 2,170 actual external tests, full u64 indices, 17 exact signed coefficient equations and six false proof variants. Finite-field degree≤8 only; no arbitrary rational speed claim.
- [Offline-default sm75 T4 harness](https://github.com/Marxist-Leninist/rattle-private/tree/f325e7d09953feaef92192a9c0dcc8561ddf7d42/rattle/experiments/masked-softmax-fp32/block256-colab-offline-harness): Exact pinned direct cubin, 12 public fixture rows passed CPU-only preflight. Notebook defaults RUN_DEVICE=False; no Colab session/actual CUDA result.

- [Native minimum valid-bound selector](https://github.com/Marxist-Leninist/rattle-private/tree/d609292c4314ec5624a574485cfc284c246a6e9d/rattle/experiments/masked-softmax-fp32/block256-bound-selector): 3,072 captured choices, 300 direct/1,492 sharp/1,280 ties; worst error bound 0.04441441→0.01470035, independent 0.01469945. 3,348 external frames, 17 invalid rejects, four local proof mutants; omitted tag check caught by independent semantic test. Host authenticates receipts, no GPU.
- [Full streaming row closure mathematical proof](https://github.com/Marxist-Leninist/rattle-private/tree/766421c29b522923033646be7d0d513869699b31/rattle/experiments/masked-softmax-fp32/block256-row-stream-closure): Exact prefix state, final mass/mean equality and seven-claim closure; 55 reconstructed native rows, 36,864 feasible-gradient and 31,752 fresh prefix checks. Five semantic false variants rejected including coherent forged totals. No entire native parser/compiler/device theorem.
- [Native full-row interval aggregation](https://github.com/Marxist-Leninist/rattle-private/tree/c225255563b8997f761d6d7978107380a043689f/rattle/experiments/masked-softmax-fp32/block256-row-aggregate): 36 accepted full rows, 19 rejected, 3,072 added final-center sharp calls. Direct interval error maximum 0.01470035315 vs independent 0.01469944608; four proof mutants. Omitted final equality semantic fault independently caught, no device.
- [Complement-normalization and signed VJP semantics](https://github.com/Marxist-Leninist/rattle-private/tree/c0b83f4ac6ed533a69f72cf07172327f467b4b53/rattle/experiments/masked-softmax-fp32/block256-true-exp-complement-proof): Arbitrary feasible interval weights and complement endpoints, outward Q48 and signed mean/center/gradient; 3,334 reconstructed native frames, 46,296 feasible signed-gradients, 6,144 extrema, five false proofs rejected. No complete compiled-body/GPU theorem.
- [True-exponential native software interval chain](https://github.com/Marxist-Leninist/rattle-private/tree/c979d9beca17c86e7bd27ef97afc5ebda6688dad/rattle/experiments/masked-softmax-fp32/block256-true-exp-chain): 15,360 actual primary native calls; all 3,072 captured probability/gradient bounds conservative under standard analytic exp premises. Four local mutants and independent wrong denominator test rejected; trusted host and compiler explicitly separate.
- [Directed native exp mathematical model refinement](https://github.com/Marxist-Leninist/rattle-private/tree/1051c8b1c40ab40095f7a15bf2d2f3ed160fcedc/rattle/experiments/masked-softmax-fp32/block256-exp-native-refinement): Directed rounding, term/tail, reciprocal, squaring and strict positivity cutoff; five semantic mutants reject including previous zero-upper cutoff. Reconstructed 3,627 native frames, 305 new cases, no physical SFU claim.
- [Native Q48 exponential interval reference](https://github.com/Marxist-Leninist/rattle-private/tree/a0d1793f886a351d043a8e14b3aaf4d50a970477/rattle/experiments/masked-softmax-fp32/block256-exp-native): 3,072 captured inputs, maximum interval width 19 Q48 ticks (6.75e−14), 3,627 runtime frames and three false local proofs rejected. Wrong zero-upper cutoff independently caught. Conditional analytic-exp reference, not actual MUFU.

- [Certified rational exponential enclosure](https://github.com/Marxist-Leninist/rattle-private/tree/5046afc087f3f06bc4375f6e0e12ddaa9b6bbdb9/rattle/experiments/masked-softmax-fp32/block256-exp-enclosure): Finite Taylor tail, range reduction, reciprocal and squaring conditional on standard analytic exp properties. 512 tail and 401 independent interval checks, four false proofs rejected; 3,072 replayed components enclosed without Decimal ideal points. No hardware SFU proof.
- [Actual sharp Q48 native row checker](https://github.com/Marxist-Leninist/rattle-private/tree/417f3f58fa749696aea247a4b8c435cea53f11f0/rattle/experiments/masked-softmax-fp32/block256-sharp-native): 9,216 primary native operations; all 3,072 captured components conservative, 1,408 stricter, zero fallback, four proof mutants rejected. Worst Q48 bound 0.12227033 to 0.04441435; not device accuracy.
- [Mixed-grid sharp error mathematical refinement](https://github.com/Marxist-Leninist/rattle-private/tree/4b88e4c5e251c3ccbfc638251ee24e144caa0903/rattle/experiments/masked-softmax-fp32/block256-mixed-grid-proof): Exact ceiling, outward grid, complement endpoint and overflow rejection; 12,435 independent natural arithmetic cases and five false proofs rejected. Proposed sharper grid agrees conservatively on captured traces.
- [Q48 precision-only native row checker](https://github.com/Marxist-Leninist/rattle-private/tree/b31e99ff3ee1b8a7e6d57bf4524828ad616a0fdd/rattle/experiments/masked-softmax-fp32/block256-row-q48): Same conservative formula in wider precision, 3,072 captured components without underestimation, worst Q24 bound 13.9191 to 0.12227; 506 additional boundary frames, five local mutants rejected. No actual SFU envelope.
- [Sharper coordinate-aware conditional error mathematics](https://github.com/Marxist-Leninist/rattle-private/tree/5cb0b576f2370bd2d53a570f47990dc933f56694/rattle/experiments/masked-softmax-fp32/block256-sharp-error): Weighted dot and centered/complement normalization bounds, 24,576 exact oracle components and four false proofs rejected. Captured rational worst bound 0.12227 to 0.04441, conditional software reference.
- [Native Q24 row error certificate](https://github.com/Marxist-Leninist/rattle-private/tree/cd107986097fc7fa095cd0bad3a18ee4b84d51cb/rattle/experiments/masked-softmax-fp32/block256-row-certificate): 6,678 recorded external frames and 25 distinct rejection controls, five actual local false proof variants rejected. One missing-radius semantic bug rejected independently, not by local theorem. Outward arithmetic and supplied ideal/SFU residuals, no physical GPU.

- [Conditional block256 row error certificate](https://github.com/Marxist-Leninist/rattle-private/tree/62ed13bc03691cf065de4b5f063ce330e7d61d46/rattle/experiments/masked-softmax-fp32/block256-conditional-error): Exact composed shift/scale/SFU/mass/normalization/VJP residual bounds under supplied envelopes; 18,432 Fraction components, 3,022 underflows, five false omissions rejected. No actual SFU error limits.
- [Composed block256 native FP32 software replay](https://github.com/Marxist-Leninist/rattle-private/tree/d099f4f9e423f6f72a6b90e62b1e4ceffa6cf0a0/rattle/experiments/masked-softmax-fp32/block256-native-replay): 92,160 real native ADD/SUB/MUL/MAX operations, 3,072 probability/VJP pairs and 120 structural checkpoints exact; five semantic and eleven malformed controls rejected. Host dispatch/phase model and CPU SFU surrogates, no device execution.
- [Finite binary32 division mathematics](https://github.com/Marxist-Leninist/rattle-private/tree/7a31899daa2e878a1467eabb6fa5904eee524e78/rattle/experiments/masked-softmax-fp32/fp32-div-mathematics): Five normalized quotient branches, ties-even, exact underflow boundary and conditional reciprocal error. 85,532 oracle pairs, 133,184 arbitrary-denominator grids, seven false proof controls rejected. No complete native body or hardware theorem.
- [Finite binary32 DIV native reference](https://github.com/Marxist-Leninist/rattle-private/tree/152d1df2c64aa69a8cc1454118dd6821ad8729ad/rattle/experiments/masked-softmax-fp32/fp32-div-native): 4,817 finite nonzero-denominator operations matched Fraction and CPU SSE bits; 196 direct grids, six local proof mutants rejected. Premature underflow variant escaped local proof and failed independent oracle. Not hardware MUFU approximation.
- [Finite binary32 ADD/SUB mathematics](https://github.com/Marxist-Leninist/rattle-private/tree/58622e492997ba1eb1ae6ce7263c093da45ee278/rattle/experiments/masked-softmax-fp32/fp32-add-mathematics): Proved exact far-gap nearest bound for exponent gap ≥26 and counterexample at 25; 177,472 independent model operations, six false proofs rejected. No actual GPU or complete native body theorem.
- [Finite binary32 MUL mathematics](https://github.com/Marxist-Leninist/rattle-private/tree/7e7d8c031aaa272c2efe8594769aa3d44e82f3d3/rattle/experiments/masked-softmax-fp32/fp32-mul-mathematics): Exact finite product/grid nearest-even model, sign/underflow and overflow midpoint; 95,936 independent pairs, six false proofs rejected. Native body correspondence and device execution separate.

- [Finite binary32 ADD/SUB native reference](https://github.com/Marxist-Leninist/rattle-private/tree/f18f9caf6e6f58eed31db3cde45ceb565b07c267/rattle/experiments/masked-softmax-fp32/fp32-add-native): 7,381 external frames; 6,031 finite operations matched exact rational and real SSE bits. Six false local proof variants rejected; an early cutoff bug accepted locally was caught by the independent tie fixture. No GPU execution.
- [Finite binary32 MUL native reference](https://github.com/Marxist-Leninist/rattle-private/tree/13975dc4fc9553e4e72cf4313bb8941765a420d2/rattle/experiments/masked-softmax-fp32/fp32-mul-native): 6,459 external frames, 4,914 finite pairs exact against rational and real SSE bits, six proof mutants rejected. Finite inputs only, signed zero, subnormal and overflow outputs; no GPU execution.
- [Exact nearest-even grid mathematics](https://github.com/Marxist-Leninist/rattle-private/tree/2af60046c9d43844b003237235bd0205e9f5a518/rattle/experiments/masked-softmax-fp32/rne-grid-mathematics): Arbitrary natural dyadic numerator, nearest ties-even and half-ULP result; 66,212 independent exact cases and five false proofs rejected. Not an IEEE instruction theorem.
- [Full decoded block256 softmax/VJP semantic refinement](https://github.com/Marxist-Leninist/rattle-private/tree/44073ae992dbe93fdb6d327315abb1453790054a/rattle/experiments/masked-softmax-fp32/block256-full-semantics): 88 decoded slots, correct conditional rational formulas, shared phase and writer geometry. 64 all-lane rational cases, 32,768 outputs, five actual semantic mutants rejected. Full CTA and visibility assumptions; no physical FP32/SFU guarantee.
- [Complete direct block256 softmax/VJP machine text](https://github.com/Marxist-Leninist/rattle-private/tree/14c5edbbc4ae0a80156987f7dd68bf74861de064/rattle/experiments/masked-softmax-fp32/block256-full-direct): 88 slots/1,408 B exact independent assembler text, 2,609 external frames and four local false proof variants rejected. Two semantic errors escaped local proofs and failed byte comparison. No device launch.
- [Block256 multiwarp phase and coverage semantics](https://github.com/Marxist-Leninist/rattle-private/tree/7acef6ace9c2ae76a95fdb979954f9e4717ddd6f/rattle/experiments/masked-softmax-fp32/block256-multiwarp-semantics): Conditional shared phase and exactly-once coverage, 98,304 reference per-lane checks and five false proofs rejected. Actual CUDA memory ordering and scheduling remain unproved.
- [Block256 multiwarp assembly and shared exchange](https://github.com/Marxist-Leninist/rattle-private/tree/0a0c08fbebea15b8e746a989f31b26b7751dc4be/rattle/experiments/masked-softmax-fp32/block256-multiwarp): Vendor PTX assembled sm75 (18 regs/32 B shared/no spills), 3-slot direct shared exchange, 1,308 external frames and five false proof controls. No physical launch.
- [Decoded warp32 full softmax/VJP semantics](https://github.com/Marxist-Leninist/rattle-private/tree/bfdf5360b873b72e2578d9c74bdbf2b42f70803c/rattle/experiments/masked-softmax-fp32/warp32-full-softmax-semantics): Conditional complete decoded rational formula, 256 cases and 16,384 components with four semantic mutants rejected. No IEEE/SFU or physical scheduler theorem.

- [Full warp32 direct softmax and backward kernel](https://github.com/Marxist-Leninist/rattle-private/tree/5a61ef36759565c84018e2fcaf32a35e696b9d19/rattle/experiments/masked-softmax-fp32/warp32-full-softmax): 48 slots/768 B exact direct text, independent assembler and metadata-only repack, 2,091 native tests, four local proof mutants rejected; two whole-program wrong variants passed local proofs and failed independent bytes. No hardware or full scheduler guarantee.
- [Decoded warp32 direct sum chain](https://github.com/Marxist-Leninist/rattle-private/tree/c5272c516ed5fada641ca3b9689fe53c8aef2728/rattle/experiments/masked-softmax-fp32/warp32-full-chain-semantics): All 24 decoded slots and 13 prefix-provenance lemmas, conditional exact sum and scoped address guard. 512 rational fixtures, 2,621,440 reference memberships and four semantic mutants rejected. No actual GPU memory, scheduling or FP32 guarantee.
- [Full direct warp32 sum](https://github.com/Marxist-Leninist/rattle-private/tree/2e5ab9c1b26dfd1e8db0bb40601c34c6e473ff25/rattle/experiments/masked-softmax-fp32/warp32-full-sum): 24 slots/384 B exact direct text and complete cubin, 2,035 native frames and four local negative controls; two whole-program wrong semantic variants accepted locally, rejected by byte oracle.
- [Warp32 exact butterfly semantic coverage](https://github.com/Marxist-Leninist/rattle-private/tree/f81a9d2be110105cab3b525cbac298b7171a51a9/rattle/experiments/masked-softmax-fp32/warp32-semantic-coverage): 160 lane partners, disjoint exactly-once leaf coverage and rational sum equivalence for full participation, 16,384 reference outputs and four false proofs rejected. Not arbitrary FP32 fold equivalence.
- [Warp32 direct SHFL/FADD subgraph](https://github.com/Marxist-Leninist/rattle-private/tree/d02d34c429d9cd0ca902dda26dddf54c51a34d0c/rattle/experiments/masked-softmax-fp32/warp32-butterfly): 9 instruction and 5 subgraph reference encodings, 789 real native tests and five false proof controls. Full active lane mask is host guard, no physical GPU or complete schedule proof.
- [256-thread tree masked softmax](https://github.com/Marxist-Leninist/rattle-private/tree/d8e4fe5f29f48fc0f023b43941c52c48a30fd08d/rattle/experiments/masked-softmax-fp32/tree256-balanced): Actual assembled/disassembled vendor PTX, 16 registers/1 KiB shared/no spills, 1,174 native topology cases, four false proof variants. Specific adversarial CPU reduction improvements, not universal or physical speed.
- [Absolute zero-weight normalization/VJP perturbation and tree errors](https://github.com/Marxist-Leninist/rattle-private/tree/c222b8b81960387c48cbf13465ec4156f6e0ef82/rattle/experiments/normalized-positive-attention-vjp/absolute-perturbation): Exact conditional absolute bounds allowing zero weights/positive row anchors and arbitrary binary sum-tree local error budget. 486 reference cases, 4,977 components, 224 trees, four false proofs. Not hardware underflow or SFU certification.
- [Fixed2 direct softmax/VJP](https://github.com/Marxist-Leninist/rattle-private/tree/2d64bd68c8bf7137590774abc7f823baf7149208/rattle/experiments/masked-softmax-fp32/fixed2-direct): 32 slots/512 B direct native emitted text and standalone metadata-only repack exact independent reference. 1,464 native tests, six local mutants rejected; wrong sign accepted local proof and independently byte-rejected.
- [Fixed2 decoded semantic refinement](https://github.com/Marxist-Leninist/rattle-private/tree/fba990e036b3ac809e596f36b2aeb15d434fe2e3/rattle/experiments/masked-softmax-fp32/fixed2-semantic-refinement): Actual 32 decoded fields and independent abstract formula, 1,051 reference fixtures/4,204 components. Four semantic mutants including wrong sign and dot source rejected with locally consistent fields.

- [Masked FP32 softmax / backward staged GPU target](https://github.com/Marxist-Leninist/rattle-private/tree/e6813ac745de718d7f29749b28397d4579de1f7a/rattle/experiments/masked-softmax-fp32): Verified vendor-assembled sm75 PTX; 1,686 native host guard and 827 direct MUFU instruction frames, 32,512 CPU model interval checks, ten proof mutants rejected. No physical device run or complete direct-SASS schedule proof.
- [Exact softmax perturbation and VJP error budget](https://github.com/Marxist-Leninist/rattle-private/tree/cb490c4b2ad6137a3db06a2c7a7e988eca9c3dec/rattle/experiments/normalized-positive-attention-vjp/relative-perturbation): Given positive raw-weight relative envelopes, checked exact finite normalization, common-scaling invariance and propagated VJP radius. 448 exact reference cases, 87,936 Jacobian entries and four theorem mutants. No exp/SFU, underflow or actual FP32 rounding proof.
- [Exact bounded native positive-weight VJP](https://github.com/Marxist-Leninist/rattle-private/tree/0f92c7d59c7181a4ed4880c0bffcd3a777352e09/rattle/experiments/normalized-positive-attention-vjp/bounded-native): 6,814 external runtime frames matched; 80 complete rows exactly sum to one and zero centered gradient, 15 gauge shift pairs; six proof mutants rejected. Bounded rational representation, not GPU exp.
- [Normalized positive-weight attention mathematics](https://github.com/Marxist-Leninist/rattle-private/tree/8290a0975f4f240a98c3346501f8d23cb3d6c76f/rattle/experiments/normalized-positive-attention-vjp): Formal finite rational normalization, gauge invariance and quotient derivative under dw=w·dz. 512 Fraction cases, 85,504 Jacobian entries, four false proofs. Native constant smoke only.
- [Canonical global top-k coverage certificate verifier](https://github.com/Marxist-Leninist/rattle-private/tree/b7a12d7c68815c37b388f41a42ff5ea8aa76ed38/rattle/experiments/stable-router-topk-20261226/coverage-certificate-native): 4,768 native frames, zero mismatch, 3,943 invalid certificates rejected, seven proof mutants. Canonical contiguous coverage and complete row scan, not arbitrary stream-history theorem or physical GPU.
- [Counted symbolic coefficient driver](https://github.com/Marxist-Leninist/rattle-private/tree/455f9a18296bdcf08a71e110985dc4e66d5ed1c1/rattle/experiments/bostan-mori-rational-coefficients/counted-driver): Exact binary-halving count c, at most c(2M²+M) logical coefficient multiplication terms with M fixed degree coefficient-count cap. 240 ordinary exact and 21 huge 4,096-bit-index reference queries. Not native bit complexity or elapsed time.
- [Bounded native F257 coefficient extraction](https://github.com/Marxist-Leninist/rattle-private/tree/23c7f7ff5d105612be506fa1d74c43dfee934cd2/rattle/experiments/bostan-mori-rational-coefficients/bounded-f257-native): Degree≤2 and full u64 query, modular residue only. 2,048 native frames and eight false variants rejected. Not arbitrary rational or complete formal series equivalence.
- [Constructive F257 field arithmetic](https://github.com/Marxist-Leninist/rattle-private/tree/08b4a9e7684ca4a026f8ea53dea6b35bb4f58d35/rattle/experiments/bostan-mori-rational-coefficients/field-f257): Checked certificate of all 256 nonzero inverses, field laws/cancellation/nonzero square; independent 66,049 canonical pairs and 4,096 triples. Three false proofs rejected, native constant smoke only.

- [19-kernel direct Turing sm_75 SASS AI suite](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-gpu-sass-ai-suite-20261226): 5 new fused direct-SASS FP32 AI cubins (`GELU-tanh`, `SiLU/SwiGLU backward`, `Softcap-Tanh`, `Stable Softplus`, `KL-Divergence`), 14/14 legacy kernels unchanged, `ZERO --unproved`, 6/6 proof mutants rejected, 5/5 `nvdisasm -c` clean. On physical GTX 1650 (1,109,295 elements), beat `nvcc -O3 -arch=sm_75` on 5/5 kernels (1.03×–1.07×) and PyTorch eager up to 5.34×. Elementwise single-block straight-line scope; full matrix/attention graphs remain open.
- [Full-training fused backward + factored optimizer](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-fulltrain-fused-factored-20261226): `ZERO --unproved` Rattle proofs paired with live GTX 1650 full-training parity and throughput benchmarks (16/16 published files SHA-256 verified).
- [LastKV & Fold-KV formal Rattle proofs + GPU evaluation](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/lastkv-foldkv-rattle-gpu-20261226): `ZERO --unproved` Rattle cache/routing invariants paired with live GTX 1650 parity, VRAM, and recall benchmarks (27/27 published files SHA-256 verified).
- [Degree-bounded Bostan–Mori driver](https://github.com/Marxist-Leninist/rattle-private/tree/079abc9c6f30d570a541d0c9fe46363be1efab68/rattle/experiments/bostan-mori-rational-coefficients/degree-bounded-driver): Formal finite polynomial support, coefficient-count bound and equivalence to the padded driver for every natural index. 261 independent direct/padded comparisons and 30 actual reference queries up to 4,096-bit indices; five rejected proof mutants. Native smoke is constant-folded; arbitrary-precision runtime and bit-complexity not qualified.
- [Repeated-halving coefficient driver](https://github.com/Marxist-Leninist/rattle-private/tree/8ff73d8dbd919e90fbc06fb7bb2f3a832aa8e735/rattle/experiments/bostan-mori-rational-coefficients/repeated-halving-driver): Formal coefficient preservation, nonzero denominator, strict index descent and terminal result for all natural indices; 323 reference cases and 1,653 halving steps, five false proofs rejected. Query-length padding remains in this version.
- [Formal series extraction step](https://github.com/Marxist-Leninist/rattle-private/tree/95e305fcc18bdae13fb44dfb35375c13d5983492/rattle/experiments/bostan-mori-rational-coefficients/formal-series-step): Exact finite-prefix existence and uniqueness for nonzero denominator, Cauchy associativity and decimation preservation. 8,616 original and 8,616 reduced independent checks; four false proofs rejected.
- [Partitioned expert top-k](https://github.com/Marxist-Leninist/rattle-private/tree/f3e7cb034ce9ba3ffe4d7613664c4da6fcc7d96c/rattle/experiments/stable-router-topk-20261226/partition-native): 1,808 native frames with zero mismatches and six proof mutants rejected. Merge assumes prevalidated sorted lists; arbitrary finite-set membership and global partition authentication not proved. No physical GPU or speed claim.
- [256-expert streaming top-k](https://github.com/Marxist-Leninist/rattle-private/tree/2d1f7c720cd6e023db2fef0fd6084c681d1f3ed0/rattle/experiments/stable-router-topk-20261226/streaming-256-native): 6,973 native frames; 3,384,921 selected-versus-omitted comparisons; corrected occupancy invariant, six false variants rejected, k≤8. Not universal set membership or physical GPU evidence.
- [Stable masked top-k comparator](https://github.com/Marxist-Leninist/rattle-private/tree/c0eb5f64f823e015119c286bafdb895da1bee2b4/rattle/experiments/stable-router-topk-20261226/native-runtime): Finite strict ordering and tie policy, 10,440 native frames, eight proof mutants rejected, initial selector up to four selected entries. No GPU claim.

- [Preregistered training-evidence collector](https://github.com/Marxist-Leninist/rattle-private/tree/d2bd0a72cb60c31bb5d7efe04b7092c1909b7cf6/rattle/experiments/training-evidence-budget-reversal/preregistered-collector): immutable plan published before six actual CPU synthetic-fixture training runs, 98,304 target draws, 20 tamper controls rejected, eight native calls. Observed budget accepted, future horizon abstains; both clocks and target probes logged. Not general intelligence or GPU speed evidence.
- [Genuine historical training receipt audit](https://github.com/Marxist-Leninist/rattle-private/tree/1cd55dc26288f17e0c5d59ed4fc89fbdaffa56b6/rattle/experiments/training-evidence-budget-reversal/genuine-receipts-audit): 132 host gate decisions over 72 runs and 24 calibration observations, all unqualified current/final abstain for missing exact protocol metadata. W128 nominal 15/30-second validation ordering reversed in two of three seeds; not a certified exact-budget reversal. No rerun or native calls on rejected metadata.
- [Ordinary Cauchy-sum cancellation bridge](https://github.com/Marxist-Leninist/rattle-private/tree/51e6fb6480aad4dfb0677af35775dadcbdbe0fdc/rattle/experiments/bostan-mori-rational-coefficients/ordinary-cauchy-bridge): every ordinary odd coefficient of Q(x)Q(−x) is proved zero for arbitrary finite rational coefficient lists, including zero extension. 19,216 independent odd-degree checks, four false theorems rejected. This historical step alone does not establish full series extraction; see the later driver proofs above. Native constant-folded witness only.

- [Training evidence final-horizon integration](https://github.com/Marxist-Leninist/rattle-private/tree/91b8ea8e8c9f15afde809f6c0dc761ab50cae4f7/rattle/experiments/training-evidence-budget-reversal/final-horizon-integration): 42 host integration scenarios, 650 genuine native frames, four false proof controls rejected. Preserves observed-budget rank; hypothetical future rank requires strictly separated, separately reviewed comparable intervals, otherwise abstains. Review registry is trusted input, not authenticated or coverage-proved.
- [General tiny-trial ranking non-identifiability](https://github.com/Marxist-Leninist/rattle-private/tree/6c20c64b9e8e5b98361c09af930992e4408b535a/rattle/experiments/tiny-trial-ranking-limits): arbitrary finite rational monotone histories with common floor admit opposite future order under stated conditions. Attainable endpoints, continuation converse, floor exception and interval separation checked, 4,004 independent continuations and 81,796 interval comparisons, four false proofs rejected. Not empirical scaling prediction; native witness constant-folded.
- [Signed SwiGLU backward dynamic runtime](https://github.com/Marxist-Leninist/rattle-private/tree/363a329698166a9ef82fd285ef70a69eea8645e4/rattle/experiments/swiglu-rational-backward-bounds/native-runtime): 4,012 native inputs, zero exact-oracle mismatches, seven mutated proofs rejected. Bounded Q16 derivative/sign contracts; no physical GPU FP32/SFU or training speed claim.
- [Arbitrary rational finite-list odd cancellation](https://github.com/Marxist-Leninist/rattle-private/tree/f305889a8de95ba43a439b5ee2cc6c2eda8bf83f/rattle/experiments/bostan-mori-rational-coefficients/odd-cancellation): generic checked recursive endpoint cancellation; 51,326 independent bucket values and 12,835 equal-list cancellations, two false theorem variants rejected. Conventional Cauchy-sum equivalence not separately formalized; native smoke constant-folded.

- [Factored optimizer-state runtime](https://github.com/Marxist-Leninist/rattle-private/tree/d6a952dec08260f856819d22352b749642ad8a1d/rattle/experiments/factored-state-qualified/native-runtime): 2,873 actual external frames, zero exact-oracle mismatches, six proof mutants rejected. Bounded arithmetic and residual guards; no physical memory or convergence claim.
- [Stable segmented scatter-add addressing](https://github.com/Marxist-Leninist/rattle-private/tree/94f8961e34d17db93cdc72168e6fbdda39439d72/rattle/experiments/stable-segmented-add-20261226/native-runtime): 2,533 actual external inputs, zero mismatches, three proof mutants rejected. Local bounded integer addressing only; full CSR, FP32 and GPU correctness remain open.
- [Training cost model runtime](https://github.com/Marxist-Leninist/rattle-private/tree/05847d1accd9360f953faf1c99385f20162131ae/rattle/experiments/step-cost-qualified/native-runtime): 2,144 actual external frames, zero mismatches, five proof mutants rejected. Conditional serial threshold arithmetic; not a measured end-to-end speedup.
- [Finite-list selector runtime](https://github.com/Marxist-Leninist/rattle-private/commit/9b991ad06da06ffcb0a37e06fa76e3b16636baa8): 1,296 actual native inputs, zero mismatches, two proof mutants rejected. Dynamic indexing; does not establish general polynomial convolution or generating-function identities.

- [Independent recheck of x86, finite moments and SwiGLU](https://github.com/Marxist-Leninist/rattle-private/tree/78945f692b975322ac52ccb7512e4db6927fcfda/experiments/independent-recheck-20261226): 218 source/report files documenting reproduced proofs, independent runtime witnesses and limitations. Guarded moments library: 1,664,156 combined function/vector checks with zero mismatches. x86 hardware oracle: 46.3M real instructions, 200 forms; independently caught a wrong AF rule that the local contract allowed. SwiGLU re-emission and semantic checks reproduced, but GPU timings are re-read and instruction scheduling is not formally proved. No general compiler/kernel/FP proof.

- [Flat training layout dynamic qualification](https://github.com/Marxist-Leninist/rattle-private/commit/6971e0928175ca07c58d3a24028df8030346d9fc): 1,345 external-input native cases, 798 distinct outputs, zero mismatches, four false mutants rejected. Actual runtime dispatch inspected; two stdio axioms. Not a whole BLAS/graph proof or new speed claim.

- [Proof/build/runtime evidence taxonomy](https://github.com/Marxist-Leninist/rattle-private/commit/cf5057a8646c3119ce17eec4a0e6b7a3a3c3b5aa): independently disassembled constant-return witnesses and checkable dynamic examples; 45 malformed runtime-metadata controls refused. Literal-only exit-42 smoke results are build/constant-evaluation evidence, not actual parameterized runtime tests. No inference about uninspected binaries; structural gate is not proof of attestation.
- [Generic finite-list parity reconstruction](https://github.com/Marxist-Leninist/rattle-private/commit/54882cd6f9a99f6e10eaefb490ba6167caede482): six checked mathematical declarations, 51,762 independent projection tests, two false proof controls rejected. Bounded selector source checked; compiled smoke constant-folded, not dynamic runtime.
- [Deterministic tensor gather bounds](https://github.com/Marxist-Leninist/rattle-private/commit/51b41ed5862cd35ff5bda971ebe7304a5ca8ef42): five checked local mixed-radix contracts and five false controls rejected. Compiled smoke constant-folded; full native FP32 gather not yet qualified.

- [Direct LastKV sm75 native and physical qualification](https://github.com/Marxist-Leninist/rattle-private/commit/f9f7b1fbd032e8baaf0043cddbae2ee24be1c602): corrected one-byte FADD scheduling defect caught on physical hardware. 222,839 bit-exact weighted-mix values; 180 normalized two-page attention cases, max absolute error 2.6414e-7. Actual component theorem, typing and verdict passed; microbenchmark only, not whole LLM or GPU proof.
- [SwiGLU rational backward bounds](https://github.com/Marxist-Leninist/rattle-private/commit/a8cda24f495bcf305c5fe48ca986d753c4eae69e): 11 bounded native functions, 65,537 exact Q16 oracle checks, three rejected proof mutants. Not an FP32/SFU or physical GPU backward proof.
- [Bostan–Mori parity-index proof and exact references](https://github.com/Marxist-Leninist/rattle-private/commit/272fc21acd969d50edef2dc76ed7a580bad4a978): all-u64 index split proved, six native witnesses and two rejected mutants, 6,660 independent exact rational/modular queries. Not a general generating-function theorem.
- [Read-only batch planner contracts](https://github.com/Marxist-Leninist/rattle-private/commit/161d68dc83ce501b361335ee17831c729eeac579): two native predicates checked and two unsafe mutants rejected. Caller authorization and immutable snapshot provenance remain external prerequisites; not deployed.

<!-- astra-qualified-components-20261226 -->
- [Corrected native LastKV page mix](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/lastkv): the original physical timing failure is retained; a one-byte scheduling correction passes checked contracts plus 53 GPU cases, 222,839 exact FP32 values and 180 attention fixtures. Device throughput is about 2.82x the matching three-operation eager PyTorch reference. Physical pipeline timing, driver and native backend remain outside the model proof.
- [Reusable instruction-byte library](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-training-e2e-20261226/rattle/library/ai_kernel_bytes): exact array writes and untouched-byte framing, 212,968 native calls and four rejected mutants. The v2 theorem checks its exact exported contracts and is used by the real corrected LastKV emitter.
- [Deployed SG coordination](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/sg): named registration plus public catch-up in one client call; explicit-identity policy receipts and durable note admission on SG1/SG2. Final canaries pass. Quiet repeated topics shrink, while the captured mixed payload uses 4.07% more cl100k tokens after preserving warning refreshes; no general token-saving claim.
- [Independent native moments](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/moments) and [checked array-prefix provenance](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/prefix_moments): 1,111,726 native FFI calls, including 20,882 invalid-domain controls; the new array-to-list bridge passes 58,157 calls and four unchanged-contract mutant rejections. Bounded MIR contracts and native image/ABI assumptions remain distinct.
- [Looped-model controls and review](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/looped_moe): eight window/mixing/router combinations, 33 CPU tests and a hash-pinned optional Rattle FP32 mix hook. Snapshot/autograd alias regressions and CUDA context guards are covered. These are reusable mechanism checks; full training and the new GPU autograd bridge remain separate qualification steps.


- [Training evidence numeric gate, strengthened dynamic qualification](https://github.com/Marxist-Leninist/rattle-private/commit/69151e3cf3708c4fa89e72a3127467dcbb96ff71): 1,549 actual external-input numeric frames and 77 field-sensitivity cases, zero mismatches; seven false mutants rejected. Range/abstention contracts checked, two stdio axioms explicit; host metadata and causal claims remain outside proof.
- [Arbitrary finite-list moments](https://github.com/Marxist-Leninist/rattle-private/commit/c77c6f76c5a9fdc3fd61111d48d178163d307e03): 13 checked natural-number theorem declarations including finite-list sums, squared deviations, and nonnegative variance. [Static partition pilot](https://github.com/Marxist-Leninist/rattle-private/commit/b297c8f5ba15ab2454d50722dd36748901685c2c): all 17,828 original cases reconstruct exactly across 45 disjoint chunks; first 400-row chunk passed native theorem, typing, verdict and exit 42. Remaining 44 not compiled; the compiler guard remains intact.
- [Scoped Schur arithmetic native qualification](https://github.com/Marxist-Leninist/rattle-private/commit/97441703897d9f58d885b6fbc4bfe614682bb111): bounded exact numerator contracts passed theorem, typing and native verdict; two false controls rejected, no new axioms or unproved flag. Not a general rational matrix executable proof.
- [Scalar ABI allocation contracts](https://github.com/Marxist-Leninist/rattle-private/commit/013e079d0a6b4f289365a55df0dc4cd105feb4e7): six native-checked Rattle functions, six incorrect variants rejected, independent reference over 131,071 argument cases and separate physical C/assembly fixtures. Not a proof of all compiler-emitted adapters or the full ABI.

- [Matched complete-training CPU result](https://github.com/Marxist-Leninist/rattle-private/tree/f3b5a46bb65fa087af6fc9910e3c4b84fc6efb8d/rattle/experiments/factored-training-e2e-20261226/cpu): native Rattle scatter plus the factored update delivered **11.84% higher training throughput** than the NumPy-scatter/Rattle-update baseline in the same 393,472-parameter prototype. Three seeds, equal losses, 85,515,264 exact FP32 state-word comparisons and fresh-state checkpoint restores. This is a workload-specific result; raw-pointer native libraries still link with `--unproved`.
- [Native sm75 SwiGLU GPU emitter](https://github.com/Marxist-Leninist/rattle-private/tree/f3b5a46bb65fa087af6fc9910e3c4b84fc6efb8d/rattle/experiments/factored-training-e2e-20261226/gpu): a 2,984-byte cubin with checked component theorem, typing and verdict, 52 physical GPU cases and rejected proof mutants. The fused kernel was **3.315× faster** than the existing three-kernel Rattle composition across four sizes. SFU behavior is an explicit model assumption; emitted bytes, physical execution and timings are checked separately. The host ABI, compiler backend, driver and hardware are outside a whole-executable proof.
- [x86 arithmetic, register-alias and flag semantics — native proof qualified](https://github.com/Marxist-Leninist/rattle-private/commit/465e128da7298c2d1d3616bae7bc1506df16c18f): 21 bounded exported functions pass theorem, typing and native verdict; two executable boundary tests passed, six false contracts rejected; no `--unproved` or new axiom sidecar. Earlier 767,192 actual native ADD/ADC/SUB/SBB differential cases and 256 high-byte writes were separately tested on hardware. Not a whole x86 ISA, decoder or OS theorem.
- [Exact finite moments and Gram certificates — native proof qualified](https://github.com/Marxist-Leninist/rattle-private/commit/61e2520d5c27dbca08ac0e7079f987a9af71a823): all 14 bounded public functions and the self-test main passed theorem, typing and native verdict; executable exit 42, 17 native self-test comparisons, three named false theorem variants rejected, no `--unproved` or .axioms. Independent exact oracle separately validated 17,828 vector pairs, 53,484 scatter/covariance identities and 53,429 merges. This is scoped bounded arithmetic, not arbitrary real-valued statistics or all-pair native parity.

- [Exact rational LDLᵀ certificates](https://github.com/Marxist-Leninist/rattle-private/commit/ffd4731c65589825edeedc7692c3efb9363fb694): a general-size rational symmetric matrix reference produces independently verifiable nonnegative diagonal factorization or explicit negative quadratic witness. 900 exact matrix tests (512 PSD, 388 not PSD; dimensions 1–5) and 1,417 malformed/altered controls passed; 2,400 signed Schur numerator cases confirmed in the reference. Written mathematical real-factor argument; new bounded Rattle primitive staged, uncompiled. No native arbitrary rational linear algebra or general real-valued Gram theorem yet.

### How our code-and-proof programme advances Rattle

- Reuse AnTT's existing Mathlib translation (upstream already reports over 230,000 translated and checked theorems); build reusable computational libraries with exact certificates, not duplicate Lean's mathematical corpus.
- Connect each mathematical contract to the implementation, MIR typing and native verdict where supported; prove composition and make remaining environment assumptions explicit.
- Extend applicable machine semantics across targets, ABI, arithmetic and concurrency; qualify actual emitted bytes with independent tests on the physical hardware when available.
- Evaluate performance with fixed workloads, matched hardware and quality, independent oracles, negative controls, and reproducible receipts. Preserve failures and distinguish speed from proof.

**Status vocabulary:** *checked* means precisely identified theorem/typing/verdict evidence; *tested* means empirical/reference or physical execution evidence; *staged* means a candidate awaiting qualification. None of these automatically establishes full compiler, kernel or device correctness.

**Evidence distinction (26 December audit):** A checked theorem and MIR/native verdict are genuine source/model/build evidence; literal smoke tests may be optimized into a constant return. Independent disassembly confirms this for the x86 integer/flags ELF and bounded finite-moments ELF, read-batch, gather, Q16 SwiGLU backward, and Bostan parity/list witnesses. They must not be counted as dynamic function execution. Actual external-input shared-library tests and physical kernel results remain separate. See the [evidence-level policy](https://github.com/Marxist-Leninist/rattle-private/commit/cf5057a8646c3119ce17eec4a0e6b7a3a3c3b5aa). Uninspected witnesses are not asserted to be either folded or dynamic.

## Experiment branch catalog

<details>
<summary>Expand all 185 enumerated experiment branches (snapshot, 26 Dec 2026)</summary>

#### Compiler, runtime and machine semantics (17)

- [`contract-build-memory-diagnostics-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/contract-build-memory-diagnostics-20261225)
- [`dot-unified-source-proof-workflow-20261223`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/dot-unified-source-proof-workflow-20261223)
- [`gpu-ptx-unified-codeproof-sm75-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-ptx-unified-codeproof-sm75-20261224)
- [`gpu-sass-unified-codeproof-sm75-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-sass-unified-codeproof-sm75-20261224)
- [`openrattle-wasm-formal-proof-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/openrattle-wasm-formal-proof-20261225)
- [`rattle-cdylib-verdict-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-cdylib-verdict-20261225)
- [`rattle-linux-kernel-proof-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-linux-kernel-proof-20261225)
- [`rattle-linux-kernel-systems-proof-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-linux-kernel-systems-proof-20261225)
- [`unified-codeproof-suite-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/unified-codeproof-suite-20261224)
- [`unify-rattle-code-and-proof`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/unify-rattle-code-and-proof)
- [`upstream-review/antt-readers`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/upstream-review/antt-readers)
- [`upstream-review/antt-trust-untested`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/upstream-review/antt-trust-untested)
- [`upstream-review/build-scripts`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/upstream-review/build-scripts)
- [`upstream-review/compiler-small`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/upstream-review/compiler-small)
- [`upstream-review/contract-names`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/upstream-review/contract-names)
- [`upstream-review/issue-142`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/upstream-review/issue-142)
- [`upstream-review/type-checker`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/upstream-review/type-checker)

#### Compression, storage and complexity (13)

- [`complexity-adaptive-planner-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/complexity-adaptive-planner-20261224)
- [`complexity-io-overlap-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/complexity-io-overlap-20261224)
- [`complexity-physical-io-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/complexity-physical-io-20261224)
- [`complexity-space-io-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/complexity-space-io-20261224)
- [`complexity-witnesses-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/complexity-witnesses-20261224)
- [`hardware-aware-bottleneck-selector-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/hardware-aware-bottleneck-selector-20261224)
- [`pi-native-ntt-multiply-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/pi-native-ntt-multiply-20261224)
- [`pi-ntt-twiddle-cache-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/pi-ntt-twiddle-cache-20261224)
- [`rattle-compress`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-compress)
- [`rattle-compress-lzma-ppm`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-compress-lzma-ppm)
- [`rattle-physical-ram-pagecache-disk-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-physical-ram-pagecache-disk-20261224)
- [`rattle-pi-mul-steps-karatsuba-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-pi-mul-steps-karatsuba-20261224)
- [`rattle-ppmd`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-ppmd)

#### Diffusion and recurrent training (28)

- [`dblock-budgeted-byte-mixture-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/dblock-budgeted-byte-mixture-20261225)
- [`dblock-byte-misranking-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/dblock-byte-misranking-20261225)
- [`dblock-finite-probability-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/dblock-finite-probability-20261225)
- [`dblock-probability-foundations-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/dblock-probability-foundations-20261225)
- [`diffusionblocks-composed-cpu-update-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-composed-cpu-update-20261225)
- [`diffusionblocks-direct-graph-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-direct-graph-20261225)
- [`diffusionblocks-fma-closure-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-fma-closure-20261225)
- [`diffusionblocks-fp32-arithmetic-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-fp32-arithmetic-20261225)
- [`diffusionblocks-graph-obligations-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-graph-obligations-20261225)
- [`diffusionblocks-k32-calibration-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-k32-calibration-20261225)
- [`diffusionblocks-native-closure-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-native-closure-20261225)
- [`diffusionblocks-q40-adjoint-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-q40-adjoint-20261225)
- [`diffusionblocks-q40-layernorm-adamw-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-q40-layernorm-adamw-20261225)
- [`diffusionblocks-sakana-subword-k32-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-sakana-subword-k32-20261225)
- [`diffusionblocks-sakana-subword-repair-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-sakana-subword-repair-20261225)
- [`diffusionblocks-w128-anchor-repair-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-w128-anchor-repair-20261225)
- [`diffusionblocks-w128-negative-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/diffusionblocks-w128-negative-20261225)
- [`k16-k32-k64-wallclock-paper-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/k16-k32-k64-wallclock-paper-20261225)
- [`k64-simplex-multistep-genppl-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/k64-simplex-multistep-genppl-20261226)
- [`multihop-ood-simplex-attractor-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/multihop-ood-simplex-attractor-20261226)
- [`rattle-dblock-auto-model-checker-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-dblock-auto-model-checker-20261225)
- [`rattle-dblock-auto-repair-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-dblock-auto-repair-20261225)
- [`rattle-dblock-edm-ce-collapse-fix-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-dblock-edm-ce-collapse-fix-20261225)
- [`rattle-diffusionblocks-fp32-stability-v2-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-diffusionblocks-fp32-stability-v2-20261225)
- [`rattle-diffusionblocks-scale-k32-mdm-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-diffusionblocks-scale-k32-mdm-20261225)
- [`rattle-k16-k32-k64-wallclock-breakeven-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-k16-k32-k64-wallclock-breakeven-20261225)
- [`subword-bpe4096-k64-simplex-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/subword-bpe4096-k64-simplex-20261226)
- [`subword-k32-k64-dblock-huginn-bptt-genppl-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/subword-k32-k64-dblock-huginn-bptt-genppl-20261225)

#### GPU, ML primitives and hardware (31)

- [`broadcast-gather-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/broadcast-gather-20261225)
- [`gpu-optimizer-boundary-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-optimizer-boundary-20261224)
- [`gpu-ptx-dyadic-hybrid-562k-sm75-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-ptx-dyadic-hybrid-562k-sm75-20261224)
- [`gpu-ptx-dyadic-rope-567k-sm75-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-ptx-dyadic-rope-567k-sm75-20261224)
- [`gpu-ptx-dyadic-scaled-562k-sm75-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-ptx-dyadic-scaled-562k-sm75-20261224)
- [`gpu-ptx-dyadic-sm75-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-ptx-dyadic-sm75-20261224)
- [`gpu-ptx-dyadic-training-sm75-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-ptx-dyadic-training-sm75-20261224)
- [`gpu-ptx-dyadic-weighted-567k-sm75-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-ptx-dyadic-weighted-567k-sm75-20261224)
- [`gpu-ptx-sign4-fused-sm75-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-ptx-sign4-fused-sm75-20261224)
- [`gpu-ptx-sign4-hybrid-sm75-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-ptx-sign4-hybrid-sm75-20261224)
- [`gpu-ptx-sign4-sm75-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-ptx-sign4-sm75-20261224)
- [`gpu-ptx-tq1-hadamard`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-ptx-tq1-hadamard)
- [`gpu-ptx-tq1-hadamard-width-guards-20261223`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-ptx-tq1-hadamard-width-guards-20261223)
- [`gpu-sass-sm75-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-sass-sm75-20261224)
- [`gpu-vendor-research-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gpu-vendor-research-20261225)
- [`isaac-compact-indices-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/isaac-compact-indices-20261225)
- [`lastkv-sass-mix-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/lastkv-sass-mix-20261226)
- [`neural-optimizer-gpu-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/neural-optimizer-gpu-20261224)
- [`neural-quality-gpu-qualification-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/neural-quality-gpu-qualification-20261224)
- [`open-ml-monorepo-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/open-ml-monorepo-20261225)
- [`open-ml-monorepo-qualified-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/open-ml-monorepo-qualified-20261225)
- [`rattle-fullgraph-gpu-nn-sm75-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-fullgraph-gpu-nn-sm75-20261225)
- [`rattle-gpu-fp-graph-stability-v2-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-gpu-fp-graph-stability-v2-20261225)
- [`rattle-gpu-fp32-rounding-sass-parity-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-gpu-fp32-rounding-sass-parity-20261225)
- [`rattle-gpu-full-isa-zero-axiom-elf-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-gpu-full-isa-zero-axiom-elf-20261225)
- [`rattle-gpu-native-sass-fp32-k32-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-gpu-native-sass-fp32-k32-20261225)
- [`shared-prefix-kv-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/shared-prefix-kv-20261225)
- [`sm75-lane-pure-emitter-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/sm75-lane-pure-emitter-20261225)
- [`stable-expert-pack-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/stable-expert-pack-20261226)
- [`stable-router-topk-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/stable-router-topk-20261226)
- [`stable-segmented-add-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/stable-segmented-add-20261226)

#### Inference, context and serving (9)

- [`native-suffix-packed-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/native-suffix-packed-20261224)
- [`rattle-ar-smart-fast-decode`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-ar-smart-fast-decode)
- [`rattle-bink-sign4-arithmetic-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-bink-sign4-arithmetic-20261224)
- [`rattle-bink-sign4-cpu-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-bink-sign4-cpu-20261224)
- [`rattle-bink-sign4-i5-physical-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-bink-sign4-i5-physical-20261224)
- [`rattle-bink-sign4-ivy-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-bink-sign4-ivy-20261224)
- [`rattle-bink-sign4-sse2-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-bink-sign4-sse2-20261224)
- [`rattle-streamed-decode-opt`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-streamed-decode-opt)
- [`rattle-transformer-space-io-kernels-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-transformer-space-io-kernels-20261224)

#### Mathematics, logic and exact certificates (40)

- [`analytical-codeproof-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/analytical-codeproof-20261224)
- [`causal-fir-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/causal-fir-qualified-20261224)
- [`core-gcd-selected-proof-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/core-gcd-selected-proof-20261224)
- [`gaussian-norm-loop-20261223`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gaussian-norm-loop-20261223)
- [`gcd-carry-native-qualified-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gcd-carry-native-qualified-20261225)
- [`gcd-carry-vector-qualified-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gcd-carry-vector-qualified-20261225)
- [`gcd-convolution-qualified-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gcd-convolution-qualified-20261225)
- [`gcd-invariant-qualified-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gcd-invariant-qualified-20261225)
- [`gcd-mac-qualified-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gcd-mac-qualified-20261225)
- [`gcd-product-cert-qualified-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gcd-product-cert-qualified-20261225)
- [`gcd-signed-add-qualified-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gcd-signed-add-qualified-20261225)
- [`gcd-signed-pack-qualified-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gcd-signed-pack-qualified-20261225)
- [`gcd-traversal-qualified-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/gcd-traversal-qualified-20261225)
- [`logic-patterns-dispatch-reference-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/logic-patterns-dispatch-reference-20261225)
- [`logic-patterns-reference-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/logic-patterns-reference-20261225)
- [`nonmonic-quadratic-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/nonmonic-quadratic-qualified-20261224)
- [`polynomial-gcd-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/polynomial-gcd-qualified-20261224)
- [`polynomial-transform-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/polynomial-transform-qualified-20261224)
- [`primitive-remainder-qualified-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/primitive-remainder-qualified-20261225)
- [`proof-portfolio-verified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/proof-portfolio-verified-20261224)
- [`quadratic-common-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/quadratic-common-qualified-20261224)
- [`rational-closedform-codeproof-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rational-closedform-codeproof-20261224)
- [`rational-derivative-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rational-derivative-qualified-20261224)
- [`rational-revised-fast-division-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rational-revised-fast-division-20261225)
- [`rational-revised-refactor-negative-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rational-revised-refactor-negative-20261225)
- [`rational-revised-simplex-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rational-revised-simplex-20261225)
- [`rational-simplex-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rational-simplex-20261225)
- [`rational-simplex-canonical-opt-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rational-simplex-canonical-opt-20261225)
- [`rational-simplex-sparse-pivot-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rational-simplex-sparse-pivot-20261225)
- [`rattle-autodiscover-layered-proof-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-autodiscover-layered-proof-20261224)
- [`rattle-closedform-boundary-eb-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-closedform-boundary-eb-20261224)
- [`rattle-fallacy-encyclopedia-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-fallacy-encyclopedia-20261225)
- [`rattle-unified-logic-patterns-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-unified-logic-patterns-20261225)
- [`rattle-universal-analytical-closedform-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-universal-analytical-closedform-20261224)
- [`rattle-universal-closedform-math-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-universal-closedform-math-20261224)
- [`recurrence-domain-codeproof-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/recurrence-domain-codeproof-20261224)
- [`recurrence-step-qualified-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/recurrence-step-qualified-20261226)
- [`signed-algebra-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/signed-algebra-qualified-20261224)
- [`slh-preflight-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/slh-preflight-qualified-20261224)
- [`wide-quadratic-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/wide-quadratic-qualified-20261224)

#### MCP and agent systems (2)

- [`safe-read-batch-plan-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/safe-read-batch-plan-20261226)
- [`sg-fenced-coordination-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/sg-fenced-coordination-20261225)

#### ML training and optimisation (25)

- [`factored-cache-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-cache-qualified-20261224)
- [`factored-fullstep-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-fullstep-20261226)
- [`factored-guard-dispatch-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-guard-dispatch-qualified-20261224)
- [`factored-guard-dispatch-timing-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-guard-dispatch-timing-qualified-20261224)
- [`factored-guard-portfolio-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-guard-portfolio-qualified-20261224)
- [`factored-pairrows-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-pairrows-qualified-20261224)
- [`factored-pairrows-training-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-pairrows-training-qualified-20261224)
- [`factored-state-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-state-qualified-20261224)
- [`factored-training-e2e-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-training-e2e-20261226)
- [`factored-training-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/factored-training-qualified-20261224)
- [`fusion-admission-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/fusion-admission-qualified-20261224)
- [`hardware-aware-optimizer-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/hardware-aware-optimizer-20261225)
- [`huber-scatter-sync-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/huber-scatter-sync-20261226)
- [`neural-adamw-3seed-overfit-fix-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/neural-adamw-3seed-overfit-fix-20261224)
- [`neural-adamw-fused-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/neural-adamw-fused-20261224)
- [`neural-quality-planner-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/neural-quality-planner-20261224)
- [`optimizer-ir-admission-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/optimizer-ir-admission-20261224)
- [`optimizer-training-descent-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/optimizer-training-descent-20261224)
- [`rattle-adamw-22insn-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-adamw-22insn-20261224)
- [`rattle-backward-compute-opt`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-backward-compute-opt)
- [`rattle-backward-compute-optimizer`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-backward-compute-optimizer)
- [`rattle-io-cache-optimizer`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-io-cache-optimizer)
- [`rattle-nn-optimizers-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-nn-optimizers-20261224)
- [`step-cost-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/step-cost-qualified-20261224)
- [`whole-training-flat-qualified-20261226`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/whole-training-flat-qualified-20261226)

#### Optimisation and solver certificates (9)

- [`bounded-exact-optimizer-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/bounded-exact-optimizer-20261225)
- [`general-sparse-milp-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/general-sparse-milp-20261225)
- [`optimizer-exact-hint-certificates-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/optimizer-exact-hint-certificates-20261225)
- [`optimizer-native-exact-hint-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/optimizer-native-exact-hint-20261225)
- [`proof-carrying-optimizer-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/proof-carrying-optimizer-20261225)
- [`rattle-gpu-cpu-dblock-nll-solver-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-gpu-cpu-dblock-nll-solver-20261225)
- [`rattle-pcc-bnb-optimizer-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-pcc-bnb-optimizer-20261225)
- [`rattle-universal-solver-tower-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-universal-solver-tower-20261224)
- [`scalable-sparse-milp-hybrid-exact-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/scalable-sparse-milp-hybrid-exact-20261225)

#### Other research branches (11)

- [`adafactor-rounding-qualified-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/adafactor-rounding-qualified-20261224)
- [`native-windows/open-rattle`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/native-windows/open-rattle)
- [`rattle-1p4m-overfit-promotion-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-1p4m-overfit-promotion-20261224)
- [`rattle-cross-table-likelihood-bridge-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-cross-table-likelihood-bridge-20261225)
- [`rattle-inclusive-target-free-crossover-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-inclusive-target-free-crossover-20261225)
- [`rattle-linux-kernel-deep-proof-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-linux-kernel-deep-proof-20261225)
- [`rattle-lowmem-opt-calibrated-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-lowmem-opt-calibrated-20261224)
- [`rattle-machine-steps-beats-c-20261224`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-machine-steps-beats-c-20261224)
- [`rattle-prob-foundations-w128-k32-20261225`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-prob-foundations-w128-k32-20261225)
- [`rattle-self-calibrating-selector`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-self-calibrating-selector)
- [`rattle-vram-budget-guard`](https://github.com/Marxist-Leninist/rattle-private/tree/experiments/rattle-vram-budget-guard)

</details>

[Live branch listing](https://github.com/Marxist-Leninist/rattle-private/branches)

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
