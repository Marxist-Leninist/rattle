# Tiny paired looped-MoE training pilot

This CPU experiment tests five routing and attention choices on a synthetic byte-prediction task. It is a reproducibility check for the experiment design. It cannot rank production-scale models or predict GPU speed. Only the model and training code in this folder were used.

## One combined ranking

For each seed and budget divide the arm's held-out bits per byte (BPB) by that seed's full-attention State+Delta baseline. Multiply the mean of the six ratios by 100. The two budgets have equal weight. Lower is better and the baseline scores 100. BPB columns give arithmetic means across three seeds. The final column lists completed updates in seed order.


| Rank | Variant | Index ↓ | BPB at fixed tokens ↓ | BPB at fixed time ↓ | Time-budget updates by seed |
|---:|---|---:|---:|---:|---|
| 1 | WIN+State | 97.274 | 2.0217 | 2.6941 | 57, 59, 57 |
| 2 | WIN+State+Delta | 97.677 | 2.0322 | 2.7018 | 57, 59, 56 |
| 3 | WIN+BETA25+State+Delta | 99.366 | 2.0283 | 2.8047 | 51, 56, 57 |
| 4 | FULL+State+Delta | 100.000 | 2.0505 | 2.8103 | 51, 58, 58 |
| 5 | BETA25+State+Delta | 100.472 | 2.0499 | 2.8368 | 52, 57, 57 |

WIN+State beat the full-attention State+Delta baseline in all three seeds under both budgets. The fixed-token differences were −0.0173, −0.0326 and −0.0367 BPB. Its margin over WIN+State+Delta was small, and the direction varied by seed. Because the two leading arms have different active routing costs and the wall-time cutoffs contain different numbers of updates, these results cannot isolate a hardware speed improvement.


## Model and controls

- The model predicts the next ASCII byte with a 256-way head. Hidden size 24, two attention heads, four physical transformer blocks reused for two passes, no extra dense blocks at the ends. There are 55,216 allocated parameters, including the inactive delta weights in the State-only arm.
- All blocks use pre-layer-normalised causal attention. WIN attends to the most recent 16 positions including the current one in blocks 1–3 and all available positions in block 4. The input length is 64. The masks are dense, so this run cannot measure the throughput benefit of sparse or banded attention.
- Each block has four routed feed-forward experts, top-two softmax weighting and one always-active expert. Every expert output is computed before mixing, so this implementation provides no sparse-dispatch saving. All experts have width 32.
- State uses logits `W x` on the normalised post-attention residual. State+Delta adds `D (x − previous_x)` from pass two, at the same block and position. Gradients flow through both states. Each block shares weights across passes. BETA25 feeds `0.75 current + 0.25 initial` into each pass, with initial equal to the pre-loop token and position embeddings.
- Seeds 15321, 15322 and 15323 have identical initial weight copies across arms and identical ordered training batches within a seed. The arm order is reshuffled deterministically every update. AdamW uses learning rate 0.003 and weight decay 0.01, with global gradient norm clipped to 1. Each update predicts 3 × 64 = 192 bytes.
- The fixed-token checkpoint is at 96 updates (18,432 target bytes). The fixed-time checkpoint is the last update within 3.0 seconds of cumulative CPU training wall time. Both are measured on a single trajectory per arm and seed. The timed part includes forward, backward, gradient clipping and optimiser updates. It excludes data generation, copying checkpoints and evaluation. Each receipt records the elapsed time before and after the cutoff. The crossing update is excluded. Shared-host scheduling can change the time-budget result.
- Each synthetic 65-byte example includes a random eight-letter key repeated after intervening fields. The held-out set uses an independent seed, 990176. Each arm predicts the same 5,376 target bytes across 84 unique records, checked for exact overlap with training records. Scores average the next-byte negative log-likelihood divided by ln(2). The repeated template makes this task much easier than general text.
- All five arms passed prefix-causality and router-gradient checks before training. The small number of seeds, brief optimisation, synthetic data and single CPU constrain interpretation. Differences between similar scores require more seeds and a target-hardware run.

## Reproduce

Use Python 3.10+ and PyTorch. The reference run uses one CPU thread. The receipt records the installed PyTorch version and source digest. No downloads, access tokens, trainer integrations or model checkpoints are needed.

```sh
python3 verify.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B train.py --output replay.json
python3 verify.py replay.json
```

`verify.py` only needs the standard library. It checks the source digest, paired seeds, budget cutoffs, token counts, BPB means, paired differences and combined index against [pilot.json](pilot.json). The wall-time checkpoint depends on local load. Fixed-token scores are more suitable for checking reproducibility.
