# Binary shared recurrent training math (experimental)

This source models the four-layer tied window of a large binary transformer.
For each recurrent pass p, the unique owner is start + off, while the
per-pass gradient/cache slot is 4p + off. For K passes the window has 4K
contributions but four unique optimizer-owner updates. This is a count of
updates/schedule units, not a speedup measurement.

For a binary forward matrix B = sign(W), retain the real/quantized master
state W. A residual recurrent pass has h' = h + beta(F_B(h) - h).
Through repeated shared parameters the chain rule (under the chosen smooth
surrogate) gives the shared gradient as the sum over all invocations:
G_B = sum_p (partial h_{p+1}/partial B)^T lambda_{p+1}.
Accumulate the contributions and apply one update to each unique owner,
retaining the optimizer moments. The derivative of sign is not established
by this formula; an STE or another explicit training surrogate is required.
Do not silently divide the sum by the number of passes; any objective
normalization must match the baseline.

The offset-encoded integer accumulation oracle uses g + 32768 for g in
[-32768,32768], accumulates K encoded values, then subtracts K*32768.
The Rattle proof covers the bounded recurrence bookkeeping and packed
row sizing for <=32768 columns (one sign bit and 8-byte row count).
It does not prove actual floating-point gradients, quantization accuracy,
kernel code, model quality or GPU speed.

The separate small NumPy recurrent binary-forward matrix experiments compare
the shared surrogate gradient with finite differences of the relaxed
continuous weight matrix, and verify exactly one shared update. This is
not an end-to-end language model. Before applying to a real 905B training
run, qualify K1 same-source forward/backward, packed deltas and checkpoint
recovery; compare K2/K4 matched data, optimizer and steps plus equal-wall
metrics, retain SAT-variable/NAT and validate heldout quality.
