# Qualified isolated N=8192 FP32 softmax candidate

**27 December 2026.** One bounded candidate passed its predeclared correctness and performance gate on the existing **NVIDIA GeForce GTX 1650, sm75**, using **PyTorch 2.14.1+cu132, CUDA 13.2 and driver 595.91.07**. It is available as an explicit experimental path. The production selector, all twelve original cubins, original backward kernel and previously published 46-file training/GEMM release remain unchanged.

## Result and single ranking

Primary timing measures a **chained forward plus backward operator pair**, with backward reading that pair's forward output. All methods use preallocated outputs. CUDA Graph capture and allocation are excluded; each replay contains 50 pairs. Three declared seeds have seven raw samples each, rotating method order, and every sample retained. No optimizer or transformer step is included.

The index is `100 * exp(mean(log(PyTorch median pair time / method median pair time)))`, equally weighting the three seeds. Correctness is required for ranking eligibility.

| Rank | Implementation | Combined index |
|---:|---|---:|
| 1 | Experimental N8192 forward + unchanged Rattle v2 backward | **111.019094** |
| 2 | PyTorch FP32 softmax + backward | **100.000000** |
| 3 | Unchanged Rattle v2 streaming forward + backward | **94.292457** |

| Seed | Candidate pair, µs | Unchanged v2 pair, µs | PyTorch pair, µs | Candidate time reduction vs v2 | Candidate time reduction vs PyTorch |
|---:|---:|---:|---:|---:|---:|
| 101 | 220.008965 | 259.482231 | 244.275208 | 15.2123% | 9.9340% |
| 202 | 220.482559 | 259.025288 | 244.257927 | 14.8799% | 9.7337% |
| 303 | 219.681911 | 258.774395 | 244.384632 | 15.1068% | 10.1081% |

The fixed gate required every seed to improve by at least 1% against both unchanged v2 and PyTorch, all correctness/admission checks, and no observed competing compute process. It passed. This qualifies the experimental artifact within its domain; production dispatch is not changed.

`candidate/gpu_report_v2.json` contains all 63 timing samples, medians, median absolute deviations, numerical metrics, input hashes and GPU snapshots. SHA256: `6bdbd1e4b1063ec4f696a63cd6e69eca33d5c577299857fef43b408d7bdfa88f`. SG's read-only `benchmark_evidence` accepted all three rows without errors or warnings. That normalization does not establish numerical correctness or broad reliability.

## Original regression retained

The original softmax review explicitly identifies a GTX1650. Its N8192/B128 row sums separately measured forward/backward medians: **258.1836795806885 µs Rattle versus 244.10560607910156 µs PyTorch**, about **5.77% slower**. The complete original report remains under `base/`.

Fresh unchanged-v2 timing remains slower than PyTorch. The candidate's improvement therefore has a fresh same-device baseline. The old receipt sums isolated operator medians; the new receipt directly times the chained pair. They are not pooled into one index. The separate GTX1660 SUPER hybrid-transformer failure belongs to earlier training work, not this softmax row.

## Change and exact artifacts

The source derives from the actual v2 `make_fwd_blk256_v4_4096` generator. Exactly five unroll loops change from four to eight float4 vectors per thread. A 256-thread CTA covers one row of 8192 floats. Original causal code remains in the generated body, but experimental admission accepts only noncausal calls.

The candidate is appended as kernel ID12. Original IDs0–11 retain exact instruction words and cubin bytes. Emitter bounds expand from 6400 bytes/400 slots to **10240 bytes/640 slots**; the total stored instruction count becomes 2936. The original selector still chooses streaming regime5 for N8192. A separate compiled scalar guard admits the new path explicitly.

The candidate has 640 SASS slots, 66 registers, 32 bytes shared memory, four BAR.SYNC sites, and zero stack frame/register spills. Its whole cubin is 13984 bytes, SHA256 `6cd13bc6bbae62694852b85ff9740fb26fdd0317f9d4206c9a8941abc1b99da1`; text SHA256 `167d24a261db53b57265a4786fc6ef24b368d75b71cf1d71aadb52c7498ad2e9`.

## Tested guarded entry point and domain

The exact tested entry point is `Native.closures("candidate_n8192", x, g, p, dx)` in **`candidate/qualify_n8192_v2.py`**. It returns the chained pair callable, which takes a CUDA stream handle. The corrected `main()` initializes a CUDA tensor/context before constructing `Native()`. The fixed qualification command on the recorded environment is:

```sh
/venv/main/bin/python -u candidate/qualify_n8192_v2.py
```

This command reruns the declared qualification; the work reported here is complete and requires no additional run. Importing the corrected harness does not execute its `main()`.

Admitted and tested inputs are **FP32 CUDA sm75, exact N8192, batch 1–128, noncausal, contiguous 16-byte-aligned separate buffers**; all tensors must belong to the current device. Finite logits must be within **[-80,80]**, with negative infinity allowed; upstream gradients must be finite and have absolute value at most **16**. The supplied data generator checks the value-domain conditions before upload. The reusable call assumes the caller has established those value conditions and device facts; it is not a general autograd integration.

The compiled `rattle_sm75_n8192_admit(n,b,input_aligned16,output_aligned16,causal,contiguous,nonaliasing)` checks the geometry flags. The host `Native.admit` derives the input/output flags and rejects invalid geometry before launch. This scalar proof does not independently establish the truth of arbitrary caller-supplied tensor flags or values. The backward body remains the original kernel ID11. There is no new fallback implementation.

## Proof and correctness evidence

Three new AnTT lemmas establish eight-vector column coverage and admitted element/byte offset bounds. Original injectivity, alignment, block geometry and numerical lemmas remain. CPU enumeration independently confirms that all 8192 indices occur exactly once and vector offsets are aligned.

All seven strict build stages—bodies, object, imports, shared image, theorem, typing and verdict—returned zero using `-O3 --no-fallback`, without an unproved flag. The installed compiler and 4903 dependency files were hashed before and after the build and remained unchanged. Emitter library SHA256: `0fb585c5a9d9787a5bfb07f7ddb5efb1889676625f86f27985dda84bc2a7a002`.

Before candidate GPU execution, the library emitted all 13 entries into zero-text scaffolds with exact text and whole-cubin identities. CPU checks passed 5832 scalar admission cases, 26 original selector cases, and seven negative controls for modified/truncated text, nonzero scaffold and invalid barriers. Strict build ID `6b884557ac89787422871c5291606b804ac4c88ab568aaecaa5e8cdc9a936716` reached central `completed`; all four declared outputs received SG shared-build artifact readback verification.

GPU correctness used batches 1,17,128 × seeds 101,202,303 × five patterns: **45 cases per method, 135 method/case comparisons**. Patterns cover normal, shifted, constant, partial/all masking and extreme finite rows. NumPy FP64 and PyTorch FP32 references were checked. PyTorch all-negative-infinity rows are explicitly normalized to zero for the Rattle convention; timing uses finite random rows and native PyTorch out operators.

Candidate maximum absolute probability error was **2.708166207954221e-7** against a 1e-6 gate; maximum absolute VJP error was **1.348834282266509e-6** against a 5e-6 gate. Maximum probability row-sum error was 3.4518906200098343e-7; maximum absolute VJP row sum was 1.7697497972646303e-6. Canaries and inputs remained intact, and masked rows were exactly zero. Eight invalid host tensor cases were rejected before dispatch; four comparison-checker negative controls were detected.

These are bounded contracts, exact emission identities and observed hardware checks. They do **not** establish universal NVIDIA behavior or a complete instruction-level refinement of SASS to mathematical softmax. The original compiler specialized-code warning is retained. No kernel speed is presented as training speed.

## Failed attempt, coordination and peer reference

The first physical harness stopped with CUDA201 at module load because no CUDA context was current. It ran zero numerical cases and zero timing trials. `candidate/gpu_report.json`, the original harness and its execution receipt are retained. The corrected harness creates one CUDA tensor before module load; candidate bytes, strict proof, test inputs and thresholds are unchanged. The second durable job completed. No second candidate or tuning after measurement was attempted.

Offline assembly build ID `365c3b0c4532765127740aca641f852c17701af65f4b1d158aee3eff4224f624` has a native successful exit and exact output receipt, while its central record remained `receipt`: SG's existing parser clipped the legacy async handle beyond a 3000-character scan. No redispatch or manual journal change occurred. Strict proof and GPU qualification have separate correctly completed central receipts. Assembly is not falsely labelled adapter-attested.

The peer's older candidate was unavailable during initial shared searches. SG message11319 at **02:29:42 UTC** later exposed public commit `6db0b2274b40c35026c83c468a5432fee636c05e`, path `rattle/experiments/masked-softmax-fp32/n8192-noncausal-direct`, claimed cubin SHA256 `2180f01f3d62c04ee4956f7fea93472d88aeff748e1c7d2f5658571bf0ee7694`, 7584 bytes/50 registers. These are peer-reported reference details, not independently fetched or timed here. This measured candidate is distinct; its artifacts and receipts were offered to active peers for reuse.

## Offline verification and remaining scope

Run `python3 -B verify_release.py` for file integrity and result recomputation. It does not execute GPU code. This package includes original inputs, transformations, PTX/SASS, strict sources, logs, dependency manifest, emitted library/cubins, fixed protocol, both harness attempts and raw receipts. Do not import the original full generator: it contains a top-level GPU smoke test. GPU reproduction requires the recorded environment and all admission conditions.

The existing GPU was idle after completion, with 1 MiB used and no compute process. Lease `Lc0e2a000a0` was released. No new rentals, lifecycle changes, large model/data transfers, production-selector edits or further optimization runs occurred. Exact small-transfer payloads and limited charge estimates are in `transfer_receipt.json`.

Complete native transformer optimizer-step qualification remains a separate unfinished objective. Earlier synthetic affine training, bounded GEMM and hybrid curve failures retain their original scope and results.
