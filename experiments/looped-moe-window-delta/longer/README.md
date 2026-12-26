# Longer paired pilot on held-out Rattle documentation

This experiment trains the same small CPU looped model on public documentation. It doubles the synthetic pilot's fixed-token budget. The intermediate checkpoints test whether an early lead survives training. Changing both the data and the training budget prevents attributing a difference between pilots to either change alone.

## One combined ranking

The four score columns are arithmetic means of next-byte bits per byte (BPB) over three paired seeds. For each seed and each of the two main budgets, divide the arm's BPB by FULL+State+Delta BPB, then multiply the mean of those six ratios by 100. Lower is better. The two main budgets are 192 updates (36,864 target bytes) and a strict 5.0-second cumulative CPU training cutoff. Each receives 50% weight. Intermediate measurements at 48 and 96 updates (9,216 and 18,432 bytes) are diagnostics only. The last column shows completed updates at the time cutoff in seed order.


| Rank | Variant | Index ↓ | ¼ tokens | ½ tokens | Full tokens | Fixed time | Timed updates by seed |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | WIN+State | 98.928 | 4.8224 | 4.4851 | 4.2499 | 4.5110 | 76, 97, 101 |
| 2 | WIN+State+Delta | 99.143 | 4.8206 | 4.4786 | 4.2448 | 4.5373 | 64, 95, 98 |
| 3 | BETA25+State+Delta | 99.560 | 4.8409 | 4.5000 | 4.2699 | 4.5482 | 67, 94, 98 |
| 4 | WIN+BETA25+State+Delta | 99.865 | 4.8389 | 4.4948 | 4.2537 | 4.5960 | 51, 95, 98 |
| 5 | FULL+State+Delta | 100.000 | 4.8240 | 4.4853 | 4.2657 | 4.5950 | 52, 96, 96 |

**The winner depends on the budget.** WIN+State led the combined index and the time-budget mean. WIN+State+Delta had the lowest fixed-token BPB at 48, 96 and 192 updates. Both beat the baseline at 192 updates on all three seeds. The fixed-token lead between them changed direction from the synthetic pilot, which used a different data source and budget.

**One early comparison reversed.** WIN+BETA25+State+Delta trailed the baseline by 0.0149 BPB at 48 updates and 0.0095 at 96, then led by 0.0120 at 192. BETA25 alone remained behind the baseline at all three fixed-token checkpoints.

**The combined lead is fragile.** On seed 15321 the time budget allowed 76 WIN+State updates, 64 WIN+State+Delta updates and 52 baseline updates. Omitting that seed as a sensitivity check reverses the top two combined scores to 99.546 for WIN+State+Delta versus 99.634 for WIN+State. The table retains all seeds.

## Data and safeguards

- [Pinned public Rattle documentation](https://github.com/Marxist-Leninist/rattle/tree/73cc210410241a149c566c9ee19438c51b4326e3/rattle/docs) supplies the raw Markdown bytes. BY_HAND, MACROS, REFERENCE, THREAT_MODEL and THREAT_MODEL_DETAILS form the training pool. GUIDE is held out in full. File digests, counts and the split recipe are available in this folder. No source documents are bundled.
- Split each file into disjoint 65-byte records, dropping a short tail at each file's end. Reject any training record containing any exact 32-byte substring found anywhere in GUIDE. Dropping 120 matching records leaves 2,430 unique training examples. Deduplicate the remaining records, shuffle by seed and train without replacement. Common shorter strings and shared terminology can still occur. Validate on a fixed shuffled sample of 84 unique GUIDE records with 64 target bytes each, 5,376 target bytes total. Each held-out evaluation uses the same records. There is no independent final test set.
- The three initialisation seeds are 15321, 15322 and 15323. All five arms within a seed receive identical copies of the initial parameters and identical ordered batches. The execution order is reshuffled every step. One batch contains three records. AdamW uses learning rate 0.003, weight decay 0.01 and global gradient norm clipping at 1.
- The time cutoff uses the last whole update that finishes within 5.0 seconds, with both sides of the crossing recorded. The clock includes forward, backward, clipping and optimiser updates. It excludes loading, checkpoint copies and evaluation. The host was shared and experienced contention, especially at startup. Treat timed scores and close rankings as noisy. Fixed-token scores are more reproducible.

## Scope of the experiment

The byte language model has 55,216 allocated parameters, width 24, two attention heads, 64 positions, four shared blocks and two passes with no dense flanks. At each block, four routed width-32 experts use top-two softmax weighting alongside one always-active expert. WIN masks attention to the last 16 positions including the current one in the first three blocks of each pass. Every fourth block is fully causal. The other arms use full causal attention throughout. All arms perform dense masked attention and dense expert computation. This cannot establish a throughput saving from sparse kernels or describe behaviour at production scale.

State uses `W x` on each block's normalised post-attention residual. State+Delta adds `D (x − previous_x)` from the same block and token on the preceding pass, starting on pass two. Gradients flow through both states. The State-only arm omits the delta calculation while retaining the same allocated parameters. BETA25 feeds `0.75 current + 0.25 initial` into each pass, where initial is the pre-loop input. The training script checks causal prefix invariance and router gradients.

## Reproduce

Use a local git checkout containing the pinned revision. The scripts never fetch remote files or modify the checkout. Python 3.10+ and PyTorch are needed for training. The verifier and split checker use only the standard library and git.

```sh
python3 verify.py
python3 sensitivity.py
python3 check_split.py /path/to/rattle
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B train.py --repo /path/to/rattle --output replay.json
python3 verify.py replay.json
python3 check_split.py /path/to/rattle replay.json
```

The [seed sensitivity summary](sensitivity.json) reports mean differences from the baseline at all three checkpoints, paired win counts and the effect of omitting each seed. All three seeds stay in the main ranking. The [training receipt](longer.json) stores per-seed scores, time cutoffs, source and data hashes. The [split check](split.json) independently reconstructs the held-out bytes and reports digests for the three ordered fixed-token training streams. Wall-time results depend on local load.
