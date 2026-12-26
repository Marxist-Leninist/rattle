# Full-training Rattle result — 26 December 2026

## Result and decision

The native Rattle embedding-gradient scatter increased complete-training-loop throughput by **11.84%** over the existing NumPy-scatter/Rattle-factor baseline in the specified CPU prototype. This is equivalent to **10.59% less measured training-loop time** for the same work. All four implementations produced bit-identical scored states, loss traces, RNG states, held-out results and resumed continuations.

The measured candidate is retained as the preferred implementation for this exact prototype. The experiment does not establish a speedup for the larger AGILLM trainers, a different CPU, a GPU training stack or another numerical format.

## Single combined ranking

Eligibility requires all numerical and continuation checks to pass. The index is the geometric mean of complete-loop throughput across the three seeds, normalized to 100 for the fastest eligible arm. There are no subjective quality or language bonuses. Each seed processes 393,216 target byte tokens in 768 steps.

| Rank | Implementation | Combined index | Byte tokens/s | Geometric mean loop time (s) |
| --- | --- | ---: | ---: | ---: |
| 1 | Native Rattle scatter + Rattle paired-row update | 100.00 | 13,398.8 | 29.347 |
| 2 | Native C scatter + matched C paired-row update | 89.84 | 12,037.6 | 32.666 |
| 3 | NumPy scatter + Rattle paired-row update (baseline) | 89.41 | 11,979.8 | 32.823 |
| 4 | NumPy scatter + matched C paired-row update | 83.54 | 11,193.9 | 35.128 |

Every arm shares NumPy matrix calculations, Python batch preparation and checks, and the same pinned Rattle AdamW bias update. The C rows replace the two named kernels; they are not an all-C trainer.

## Workload and timing controls

The existing model has 393,472 parameters, width 256, vocabulary 256, batch size 8 and sequence length 64. It runs on one pinned logical CPU of the reported Intel Xeon Skylake virtual CPU, with OpenBLAS verified at one thread. The software manifest retains the processor, operating system, Python, NumPy, BLAS and compiler information.

Seeds 26321, 26322 and 26323 each run 768 steps for all four implementations. Each scored block has 64 steps. Arm order rotates across blocks and seeds, and each arm receives disposable warmup steps before fresh scored state is created.

Scored time includes batch preparation, forward and backward calculations, identical Python packing and finite checks, and optimizer calls. It excludes initialization, warmup, checkpoint I/O, evaluation, hashing and cross-arm comparisons. The complete suite, including those activities, took 396.836 seconds. These two timing scopes must not be confused.

The paired-row C optimizer uses the same traversal, equations and admission checks as Rattle, with FP32 contraction disabled. Native scatter in both languages visits tokens in their original order, preserving repeated-index accumulation order.

## Numerical and checkpoint evidence

The scored trainer compared **85,515,264 FP32 state words** at block boundaries. It also compared the entire loss trace, RNG state and held-out scores. At step 384 the baseline continued uninterrupted while the other three arms restored the saved checkpoint into fresh arrays and RNG objects. Each then matched the baseline through step 768. All final native-Rattle checkpoints were read into fresh storage and verified.

The scatter receipt records 51 positive cases for each native implementation, 1,664,986 checked FP32 words, 48 invalid or no-op checks, and two negative witnesses detecting changed update order or overwritten accumulation. The matched C optimizer receipt records 192 update pairs over eight shapes, 9,726,192 exact FP32 state words and rejection checks for 42 invalid cases per implementation.

## Timing variation

Rattle ranked first for each of the three complete seed totals. Its geometric-mean throughput was 11.31% higher than the matched native C bundle in this run. The median paired-block C/Rattle time ratio was 1.0885, with median absolute deviation 0.0599; block ratios ranged from 0.8666 to 1.9762.

A C block used about 2.747 seconds of process CPU but 4.693 seconds of wall time. It remains in the primary ranking. All raw block timings are retained; no slow blocks were silently dropped. The result supports choosing Rattle for the measured prototype, not a universal language-speed claim. The 0.48% separation between the middle two arms is especially small relative to the observed variation.

## Proof boundary and reproduction

The CPU result is executable numerical verification. These raw-pointer native libraries still link with `--unproved`. It is not a proof of foreign memory allocation, the FFI, the compiler, all floating-point behavior or the entire trainer.

The private replay bundle includes measured sources and binaries, exact frozen corpus, six trained checkpoints, raw receipts and file hashes. Public source excludes corpus bytes, checkpoints and compiled libraries. The `reproduce_npz.py` adapter loads frozen private arrays without changing scored source; it was validated after the run and did not produce these timings.

Evidence: `qualification-main-v1/summary.json`, `manifest.json`, `blocks.jsonl`, three `seed-*.json` files, `native/verification.json` and `control/verification.json` in the CPU package. Source and binary hashes are pinned. Model quality is unchanged; no architecture or data-quality improvement is claimed.
