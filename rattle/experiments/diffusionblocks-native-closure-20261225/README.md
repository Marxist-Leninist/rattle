# DiffusionBlocks: original emitter linkage, host boundary, exact partial graph arithmetic, finite-draw likelihood

Verified additive extension of the existing graph proof and original v2 commit 1f0b24c7d4c8e5b976399e648ea9fb2dc3d81643. No GPU run, active trainer modification, new spend, proprietary source substitution, or assertion of whole-graph proof.

## What actually passed

Ten Rattle source contracts passed theorem checking and MIR typing with the pinned 42-library checked host logic. All ten deliberately wrong variants were rejected by named mathematical obligations (not syntax). The **isolated scalar closure program** also passed actual Rattle native verdict and executed with exit status 0. Its exact source, theorem, typing and ELF hashes are in rattle_receipt.json. This executable is **not** the original libemit_v2.so and is **not** a drop-in PyTorch/CUDA implementation.

The original libemit_v2.so (SHA-256 51963f08c3ded4cc1125faff8e77d43884096c888a76b069298b680668b4f059) was independently inspected and exercised, CPU only. Two suites:
- 266 capacity tests (61 too small, zero writes; 205 sufficient, exact 14,427 PTX bytes, all canaries unchanged).
- 128 capacity tests covering all 32 real destination alignments (32 too small; 96 sufficient; exact writes and all canaries unchanged).

The actual pinned ELF has only libc.so.6 as DT_NEEDED, NODELETE, no writable/executable PT_LOAD, non-executable stack. Imports include pthread, mprotect and exit. The existing build script still uses Rattle link --unproved. Artifact inventory includes byte hashes for emitted PTX, built library, intermediate imports/image, libc, CUDA driver, ptxas, cubin, and the installed PyTorch version; the GPU artifacts were from the existing peer's read-only check. No executable artifacts are republished in this experiment.

## Actual emitter machine-code binding

ELF addresses and raw byte slices:
| Component | Exact ELF virtual address / observed transition |
|---|---|
| exports dynamic trampoline | 0x111d; LEA obtains 0x1129, add signed inline slot 0xb137, jump 0xc260 |
| Rattle export thunk | 0xc260 -> signed relative JMP 0xc0c0 |
| runtime ABI adapter | 0xc0c0, call at 0xc117 -> 0xc000; internal _enter/stack effects not proved |
| emitter body | 0xc000, 179 bytes; compare RSi with 0x385b=14,427, short returns all-one u64, otherwise copy; PTX source at 0x8000 exact bytes |
| vector branch | 0xc043–0xc0b2; first/last 64B and middle 64B copies, unaligned VMOVUPS, middle start 64−(dest & 31), stride 64 until index ≥14,363 |
| scalar branch | 0xc021–0xc037; byte loop increments index to 14,427 |

emitter_link_oracle.py binds exact binary hash, program-header mapping/permissions, raw branch-displacement chain, read-only PTX bytes and real FFI canaries. emitter_vector_oracle.py independently interprets copy intervals for every alignment; 461,664 logical byte positions covered, 462,848 stores including 1,184 same-value overlaps, no holes/out-of-bounds, 224 middle iterations per alignment. Changing start +1 or stride +1 creates 1 or 7,039 missing bytes respectively. Checked Rattle contracts prove exact vector-start and step arithmetic and scalar-copy progression. This reasoning assumes valid disjoint destination/source allocations, certified x86 instruction semantics, AVX support, correct mapped memory, caller ownership/no concurrent writes and successful runtime adapter. **No proof of original C ABI stack transition/loader, runtime _enter, memory permissions or whole ELF equivalence.**

## Remaining machine-state dependencies

| Actual graph/dependency | Qualified slice | Unproved boundary |
|---|---|---|
| emit_v2.rt / build script | Return-bit and copy-step contracts, actual linkage target chain and FFI tests, exact original PTX identity | Full original shared-link proof and runtime ABI/loader stack, x86 instruction semantics |
| CUDA launch from native_v2.py 116–134 | Exact ceil division 128-thread grid covering all legal n=1..131072; context identity plan (use owned, push if missing, reject other) | Driver state, CUDA handles/stack, asynchronous ordering and allocation lifetimes, exact parameter ABI; no proof of proprietary libcuda |
| ptxas / cubin | Exact version/hash, cubin hash matches prior real sm7.5 qualifier; previous 12-kernel observations not repeated | PTX→SASS compilation relation, actual GPU ISA/driver/hardware; ptxas source not available |
| PyTorch LayerNorm | Prior variance+eps and exact backward identities; new exact centered numerator in offset-binary units for width32; verified scalar native component | Actual ATen FP32 reductions/sqrt/affine/backward, conversion and graph integration |
| PyTorch attention | Prior actual 36-instruction PTX mask interpreter and checked mask/Q24 contracts; finite-draw fold and shifted mass here | ATen QK/softmax/V matmuls, ex2.approx/lg2.approx error and full gradient graph |
| AdamW | Prior exact beta2 positive moment numerator, new exact beta1 numerator with signed offset-binary representation; direct checked native scalar component | Actual FP32 bias corrections/division/sqrt/parameter-state update/fused-vs-foreach/autograd/rollback |
| standalone closure ELF | Checked theorem, typing, native verdict and run exit0 with exact pinned host logic | Not a proof of kernel/OS behavior or optimized original .so; no universal GPU graph claim |

For LayerNorm width32 define X=x+2²⁴, S=sum(x)+32·2²⁴, then encoded numerator 32X+2³⁰−S equals 2³⁰+(32x−sum x). This is exact provided bounded integer units, not a float reinterpretation. Decode by subtracting bias and divide by 32 mathematically. AdamW first moment beta1=9/10 has exact numerator 9(m+10⁹)+(g+10⁹); subtract 10¹⁰ and divide by 10 mathematically. These direct Rattle components do **not** implement square root, exponentials, general tensor reductions or floating conversion.

The stage boundary_validator.py is an **undeployed** fail-closed CPU reference for exact PTX hash, valid abstract launch and context handles, positive finite FP32 reciprocal, finite scaled logit and exponent arguments, and finite contiguous mixture shape. Actual v2 wrapper only checks tau positive finite before casting 1/tau to float32; tiny/huge finite tau can yield infinity/zero; finite logit multiplication or differences can overflow; all -inf inputs give max-shift NaN; PTX loader only checks version prefix and length. Tests reject 24 malformed cases plus one pinned-byte mutant, and verify four positives plus exact pinned PTX. This does not validate probability normalization or eliminate GPU check-to-use/lifetime races; integration needs stream-aware tests and no performance regression.

## Finite-draw mixture NLL versus exact marginal likelihood

For fixed model/temperature/context/target, draw latent noise and compute a normalized categorical softmax p_m(y|x) on the finite-step denoiser's output. The implemented estimator is arithmetic probability average p_hat=(1/M)·sum_m p_m(y|x). Its exact real log can be evaluated with logsumexp(log p_m)−log M. The PTX takes a max shift, one term=1, all other terms in [0,1], total in [1,M]; this requires finite inputs (or explicit -inf cases) and a suitable exponential implementation. The checked Rattle Q24 fold proves the integer mass invariant for up to64 terms, and max-shift mass has positive lower bound and upper bound64Q. It is an exact partial numerator component, not the PTX's transcendental evaluation.

Under ideal iid positive draws with fixed model/temperature, E[p_hat]=E[p]. By convexity of −log, E[−log p_hat]≥−log E[p], with equality in the degenerate constant case when integrable. For a fixed set of draws, −log(mean p)≤mean(−log p). For n+1 iid draws, its mean is the average of the n+1 leave-one-out n-draw means; Jensen and expectation prove expected NLL is nonincreasing with sample count. **No pathwise guarantee**: e.g., p1=.9, p2=.001, NLL increases .10536→.79740 when adding sample2. No best-draw selection on held-out test is justified.

Exact two-point model P=1/16 or 3/4 equally weighted: exact mean13/32. Enumerated binomial probabilities for every M=1…64; expected NLL decreases 1.53014→.90648 nats, but exact marginal NLL=.90079. A continuous Gaussian toy p(y=1|z)=.8 exp(−z²/2), z standard normal, has analytic marginal .8/sqrt2=.565685; four fixed draws estimate .524873, not exact.

The actual model's finite-step discrete decode/softmax mixture is **not** a proof of continuous diffusion density/path marginal; no exact continuous integral or density correction is established. Report `diffusion_likelihood_exact: false` for stochastic diffusion and stochastic loop single draw; label finite M, tau, sampling scheme and fixed checkpoint. M=1 bypass is same sampled categorical distribution, not exact marginal.

Independent float32 CPU surrogate of the actual max-shift, binary32 constants and sequential sum (not NVIDIA ex2.approx/lg2.approx accuracy) tested 72 scale/tau/M cases; max logprob error 1.76e−4 versus float64, simplex residual 1.89e−5. Deliberate missing logM divisor and mean-log/geometric mixture variants rejected 60/60 each; naive exp underflow exposed. These are observed test errors, not uniform GPU bounds.

Pinned published original mixture report (12 checkpoints × 2 raw/calibrated modes × 4 draw counts, 96 reported rows) was audited arithmetically: zero recomputation error for mean-single minus mixture NLL; every M>1 gain nonnegative, .014247… to 4.359561 bpb. All observed prefix sequences decrease, not a theorem of finite-prefix monotonicity. Validation-only temperature selection in eval_mixture_v2.py 87–104 uses fixed DEV seed7711; held-out test seed8821, 32 windows, M1/4/8/16. This audit is of stored result metadata only, no replay of raw logits. Current separate K32 peer diffusion scores use finite4 tau1, and loop stochastic single draws are not exact likelihood either; no new GPU or raw model/weights accessed for this extension.

## Reproduction
- Set verified host-closure RATTLE_COMPILER/RATTLE_LOGIC_BUNDLE/RATTLE_LOGIC_ARGS; run bash verify_rattle.sh.
- Run python3 -B closure_oracle.py; mixture_oracle.py; emitter_vector_oracle.py; boundary_validator_test.py.
- Supply the exact artifact directory containing libemit_v2.so and db_kernels_v2.ptx to ffi_canary.py and emitter_link_oracle.py. Both require known SHA-256 before loading. Use an isolated authorized test host only.

No binaries, private paths, secrets, training data or model weights are included. See SHA256SUMS.txt and individual receipts.
