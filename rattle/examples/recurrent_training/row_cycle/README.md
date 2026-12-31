# Repeated supplemental rows

This optional experiment addresses a schedule that repeats in lockstep with a supplemental dataset. It is disabled in the live trainer and in the published model. The existing four-microbatch schedule, number of tokens and number of supplemental examples are unchanged.

With 6,000 rows and two supplemental rows per step, a pass takes 3,000 steps. That is exactly 375 cycles of the eight-step exchange in the parent example. Repeating the exchange alone always gives the same 1,500 row indices a deep exit. None sees both deep exits.

This version permutes supplemental IDs only within each group of 16. It moves each ID and its assistant mask together. Constant-depth counts and the first two bridge rows stay fixed. For an eight-step block, number the supplemental positions from zero, two per optimizer step. The two groups of positions are

~~~text
1 0 12 2 3 13 14 15
4 5  8 7 6  9 10 11
~~~

In each line, the first position exits at K4 and the fifth exits at K6. The other six positions split evenly between K1 and K2. Move each row forward by one place within its line on every pass through the supplemental data. A row reaches a deep exit once in any four consecutive visits and both exits in eight visits.

The Rattle program proves bounds, inverse routing, a bounded wait to a deep position and the four-place move between deep positions. The Python audit connects those ranks to the actual microbatch depths and checks every ID, all eight starting positions and 24,000 steps. The proof does not establish an improvement in model quality.

## Verify

From this directory run `python3 -B audit_cycle.py`. Add `--torch` to exercise aligned masks and bridge inputs with synthetic tensors. To rebuild the program and the six negative controls, run `python3 -B controls.py /tmp/row-cycle-evidence` with a proof-enabled Linux Rattle toolchain.

## Try in a separate training comparison

Use the same one-based optimizer step after restoring a checkpoint. Pass in a fresh base batch, a matching FP32 scale tensor, a long integer supplemental table and a Boolean or uint8 mask. The table must contain a positive multiple of 16 rows. Use this adapter in place of the earlier row exchange to avoid applying it twice. Keep a record of the activation step, data hashes and source revision. A clean transition belongs at a full eight-step boundary.

The audit uses a hypothetical start at step 12,001. The remaining 13,000 steps would allow at least four visits to all 6,000 indices. This is a coverage calculation. No run or change is scheduled.
