# Machine-specific solver service-time calibration

This extension uses the exact native bounded optimizer and independent verification
from the sibling `bounded-exact-optimizer-20261225` branch. No inference about
unknown Orion hardware, network overhead, or cross-machine speed is justified.

Features are computed from actual algorithm geometry:
- DP transitions: sum of admitted item-specific rectangle sizes; workspace
  16 bytes per value/mask cell; lower/upper logical element-access bytes, not
  physical DRAM traffic. Dense verifier full-cell copies and transition sizes.
- Balanced cut: 2^(n-fix) masks, exact popcount steps, binomial balanced subset
  count, edge term counts; packed input logically revisited per scored subset.
  Verification bit matrix and edge cells tracked separately.
- Host fingerprint includes CPU family/model/ISA flags, kernel, cache geometry,
  cgroup CPU and memory limits. Reported MHz is not measured effective frequency.

Nonnegative empirical fit `service_seconds = beta0 + beta1*feature1/1e6 +
beta2*feature2/1e6`. No causal separation of bandwidth and arithmetic from
collinear features. The interval multiplier is the max separate calibration
split multiplicative residual (minimum1.15). It is empirical, not a probabilistic
guarantee. Candidate selector abstains outside fitted geometry, unknown fingerprint,
unqualified workload, overlapping intervals or insufficient byte budget.

Initial v1 individual wall-time measurements failed utility: broad 3.3–26.5×
interval factors, occasional multi-fold heldout errors; preserved, not promoted.
Fresh v2 batches use parent process CPU clock (verifier) and native child
/proc process CPU ticks (solver), repeated tasks, independent train/interval/test
geometries, NNLS weighted by observed training service time. Abstain on insufficient
tick resolution; separate wall times retained but not predicted. Qualification
threshold fixed before measurement: ≥4 actual in-domain heldout cases, median
absolute relative error≤25%, maximum≤100%, empirical coverage≥80%, factor≤3.

| Qualified service model | Holdout median absolute relative error | Worst | Covered | Interval factor |
| --- | ---: | ---: | ---: | ---: |
| resource DP native solve | 4.80% | 41.36% | 5/5 | 1.559 |
| dense DP independent verifier | 13.91% | 34.20% | 6/6 | 1.973 |
| balanced cut native solve | 18.84% | 26.54% | 4/5 | 1.337 |
| bit-sliced cut independent verifier | 11.93% | 23.96% | 6/6 | 1.458 |

46 rows, 28 predictions, 6 abstentions, 2 independent incorrect-machine/algorithm
controls. All four models passed their frozen qualification; this is evidence on
this host and bounded geometry only. CPU service excludes waiting, network,
operating-system scheduling delay and unknown hardware. Solver and verifier
costs separate; sum is service, not wall completion time. No predicted industrial
MILP or Orion speed. The model is not a fitted competitor model, so abstain when
choosing against unknown Orion/other unqualified engines. No empirical physical
memory-controller traffic or cycles claimed.

`hardware-v2/selector.rt` scopes cost rounding, sum, budget/interval dominance
and abstention contracts. `selector_policy.py` checks 10,000 random choices,
30,000 rejected wrong-fingerprint/unqualified/invalid-budget controls and 9 cost
rounding edges. Rattle theorem not yet run for this extension; empirical fit is
not formally proved. Existing native solver --unproved remains unchanged.

Reproduction: from this research directory containing the base optimizer files,
run earlier base tests and `native-dev/build.sh`; then
`cd hardware-v1; python calibrate.py`, `cd ../hardware-v2; python calibrate_cpu.py`,
`python selector_policy.py`. These scripts assume CPU8 exists, as on the
calibration host; adjust the selected CPU intentionally, record new fingerprint
and recalibrate before choosing. No actual private machine ID, data or credential.
