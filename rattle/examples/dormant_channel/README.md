# Dormant-channel certificate example (AGILLM 700M)
This is a read-only, conservative mathematical analysis for a FFN channel, not automatic model pruning or training surgery. No checkpoints, model data, services or live trainer changes are included.

## Exact certificate
For each FFN channel j, let z_j = w_j·x+b_j, a_j = ReLU(z_j), and c_j = W2[:,j] a_j. Only these conditions certify zero **local inference contribution** for every finite input (assuming every intermediate is finite as well):
* All elements of output column W2[:,j] are exactly zero, or
* All elements of incoming row w_j exactly zero **and b_j <= 0** for ReLU. A positive bias survives and may contribute a constant, which is not silently deleted.
For SwiGLU/other product gates, if the gate affine input is identically zero (row and bias zero, with activation zero at 0), or the up affine value identically zero (row and bias zero), the product is zero. The second factor and intermediate operations must be finite. Do not assume arbitrary activations vanish at zero. Gates, residuals, sidecars and shared/recurrent uses require separate structural evidence. A fixed output bias remains unchanged.

Class codes: 0 unknown (nonfinite or unqualified frame), 1 retain/indeterminate, 2 exact inference-zero with a potentially trainable local path, 3 exact inference-zero with both local data-gradient multipliers zero. Even code 3 never authorizes removing parameters during training. For scalar upstream gradient dY, dW2=dY*a and dz=(dY*W2)*phi'(z); zero W2 blocks this input-side gradient but not dW2 when a != 0. Zero a blocks dW2 but dz can be nonzero (SiLU'(0)=1/2, an external analytic fact not proved here), e.g. nonzero W2. Optimizer momentum, decay, other paths, derivative conventions, recurrence and shared parameters can alter zero parameters. The local multiplier model is not a full autodiff proof.

## Conservative bound for near-zero channels
For each certified finite x with |x_i| <= X, local exact-real arithmetic gives |z_j| <= X sum_i |w_ji| + |b_j|. ReLU satisfies |a_j| <= |z_j|, so |c_kj| <= |W2_kj| (X sum_i |w_ji| + |b_j|). The triangle bound combines dropped local coordinates. For product gate with known finite factor magnitudes G,U and |sigmoid(g)|<=1, use |W2_kj| G U. Neither small local bound nor small FP16/export coefficient implies low training significance or downstream loss/logit error. Propagating bounds through recurrent loops/normalization/attention requires independently justified Lipschitz and domain bounds. Do not choose pruning thresholds from this example.

## Proof boundary
`src/Lib.antt` proves the signed-integer-numerator algebra (common positive-denominator rational scaling), arbitrary-length zero-row dot product, ReLU bias conditions, local output/gradient identities, product and triangle bounds, and a recursive dot-step bound. The Nat native extension is enabled and reported in the trust record; there are no explicit assumed axioms, holes or native warnings in the reported check. There is no theorem connecting the Antt algebra directly to IEEE-754 arithmetic, the separately tested native classifier machine code, training steps or model behavior. NaN, infinities, overflow, signed zero, rounding, FTZ, quantization and operation reordering are outside the proof. Conservative integration must certify the exact source FP32/master weights and dtype, not just an FP16/BF16 export (rounding can create zeros). Use exact comparison, no epsilon, and explicit finite/domain checks; defer missing/nonfinite evidence to code 0. Dimensions must be validated/channels nonempty (the all-zero scan alone treats an empty slice vacuously).

## Reproduce
Antt and Rattle may be separately obtained as existing toolchains; set paths to installed executables and Antt library. The original check used a pre-existing Preview4 Antt and pinned classic compiler a43b4aa87c1c0a1c4d4ce4b2f973978d974b2659 for native Rattle code. The runtime fixture is deliberately compiled with `--unproved`; its tests are empirical implementation checks, not a native theorem verdict.

```sh
python3 check.py --rattle "$RATTLE" --core "$RATTLE_STD/core.rti"
python3 verify_proof.py --antt "$ANTT" --lib "$ANTT_LIB"
```

Expected: 16,000 independent Fraction cases, 4 concrete negative controls, 88 native truth-table and 4 zero-scan cases, all 5 deliberate runtime mutations rejected. Antt accepts 28 declarations; all 4 false declarations in negative.antt are rejected when appended in an isolated temp project. No GPU benchmark, speedup, checkpoint integration or training claim.

## Integration
Read-only classifier: validate source-hash metadata, parameter names, layout and shape; inspect FP32 exact zero and finite values from a separately checked checkpoint. Report each output-zero, activation-zero and intersection, positive-bias incoming-only count and unresolved metadata separately. Record layer/channel, relevant bias, source dtype/hash, exact status, finite conditions, and conservative output error bound only with a signed input envelope and exact arithmetic. Do not equate export-only zeros with FP32 structural zeros, or mutate trainer weights/optimizer state/SAT-var. Check actual per-block runtime, recurrent use and identity path before any inference-only optimization. Use separate frozen-checkpoint A/B parity and held-out output/loss tests, and label empirical speedup separately from this mathematical result.
