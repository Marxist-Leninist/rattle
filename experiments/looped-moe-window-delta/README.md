# Shared loop routing and attention references

This experiment separates scalar correctness from the question of which architecture trains best. It draws on [Hux's 404M screen](https://x.com/h_korzeniewski/status/2136590634446373331). The training pilots are small independent comparisons. They use different data, model sizes and budgets from the source.

## What runs in Rattle

[loop.rt](loop.rt) defines four total C exports. The input position and physical layer are zero based.

- `first_key` returns the first visible key in causal attention. Positions from max(0, position − 1023) through the query are visible in three layers out of four. The fourth layer sees the full causal prefix. A kernel must also enforce the upper limit at the query.
- `beta25_num` returns three times the current state plus the pre-loop input. Divide by four to obtain the exact mixture. For signed bytes stored with a bias of 128, subtract 512 before dividing. No rounding policy is imposed.
- `route_pos` and `route_neg` supply two unsigned contributions. Subtract the latter from the former in signed or sufficiently wide arithmetic, then sum across coordinates. With each input offset by 128 this gives W·x + D·(x − previous). Use previous = x on the first pass or encode D as 128 for state-only. The router has no pass index.

[Native replay](receipt.json) matched 135,201 window endpoints, all 65,536 pairs of input bytes for the residual mix, 321,889 signed components and 416 complete 768-wide logits. The test reused 16 weight pairs at depths 1, 2, 4 and 6, including 78 top-k comparisons. Top-k selection and the vector reduction are in Python. Correct arithmetic at six passes gives no evidence about learned extrapolation.

The theorem, typing, optimised verdict, executable smoke test and shared verdict passed. Four intentionally altered formulas were rejected. The [shared verdict](shared-verdict.txt) records its assumptions. The optimised object and foreign calling environment remain outside those functional proofs. The native code is a bounded reference. The separate PyTorch pilots use floating point and do not call this shared library.

## Reproduction

Use an x86-64 Linux host, C compiler, Python 3 and the matching [Rattle checked toolchain](https://github.com/Marxist-Leninist/rattle/tree/5bb2850aa9309caf3b4e041881b53f92c998d3c6/rattle/experiments/finite-moments-gram/native-ffi). The binary toolchain must already be available. [build.py](build.py) verifies compiler, logic and core digests, writes to a fresh temporary directory and runs [replay.py](replay.py).

```sh
RATTLE_TOOLCHAIN=/path/to/bundle python3 -B build.py
python3 -B pilot/verify.py
```

## Training pilots

The [synthetic pilot](pilot/README.md) uses three paired seeds and 55,216 parameters. Its 16-token window on 64-token inputs makes the local restriction observable. WIN+State led its equal-weight index across both budgets. Per-seed results did not cleanly separate it from WIN+State+Delta. The pilot uses dense masks and computes all experts. Its time measurements are CPU wall time. No GPU speed claim follows.

The [second pilot](longer/README.md) trains on Rattle documentation with the guide held out. At a fixed count of 36,864 predicted bytes, WIN+State+Delta had the lowest mean BPB (4.2448). WIN+State led the combined index (98.928) and the 5-second CPU checkpoint (4.5110 BPB). Host contention changed the number of completed updates substantially. Omitting the first seed switches the combined lead to WIN+State+Delta. Both windowed arms warrant a matched hardware comparison.

Early pruning would have been misleading. WIN+BETA25+State+Delta trailed full attention by 0.0095 BPB halfway through the text run and led it by 0.0120 BPB at the end. Neither pilot establishes a scale law, a sparse GPU speedup or a reason to switch a running trainer.
