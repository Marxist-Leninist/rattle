# Native Huber gradients, ordered embedding updates and coordination

These are independent experiments. Each linked directory contains sources,
reproduction instructions, measured results and the limits of verification.

- [sm_75 Huber gradient](rattle-sm75-huber-gradient-20261226/README.md) adds an emitter for a fused prediction gradient. On a GTX 1650 all 380,055 outputs across 75 launches matched the reference bit for bit. The original 13 images were unchanged.
- [Ordered scatter](../rattle/experiments/ordered-scatter/README.md) accelerates repeated-index embedding gradients in a small CPU training loop. The sibling base.py is byte-identical to the public qualification at 0252360cccb5b9d4c309d0488aade649e5ca5336.
- [Coordination gate](coordination-gate/README.md) checks four flags before a caller may suppress an unchanged entry. Deployment configuration and agent records are outside this example.

## CPU training comparison

The index is 100 times the median of six paired throughput ratios to NumPy across three seeds, first using direct native calls and then using checked wrappers. Both trials rotate run order. All 18 final state hashes and 54 held-out losses matched their per-seed references.

| Rank | Scatter implementation | Throughput index |
| ---: | --- | ---: |
| 1 | Rattle | 109.15 |
| 2 | C | 108.26 |
| 3 | NumPy | 100.00 |

Rattle beat NumPy on all six pairs. C led in the first trial and Rattle in the second. The difference between the two native versions is too small and inconsistent to establish a winner. This comparison measures CPU training, not the new GPU kernel. The CPU scatter link uses the unproved build mode.
