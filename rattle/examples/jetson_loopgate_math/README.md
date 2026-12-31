# Rattle Recurrent Loop-Gate Mathematics & Anti-Loop-Collapse Suite (`jetson_loopgate_math`)

This example upgrades Rattle's PTX backend, zero-axiom AnTT proof library (`ptx-model/antt/src/LoopGateMath.antt`), and pure-Rattle SM 8.7 / SM 7.5 GPU kernels to natively model and prevent **recurrent loop-gate collapse** in looped transformers.

## Diagnosing gate collapse

Use the [portable gate library and trace reader](../recurrent_training/loop_gate/README.md) to check the arithmetic behind three distinct effects.

1. **Projection and momentum.** A clamp in the forward path can have a zero derivative outside its interval. At an endpoint the derivative depends on the implementation. Projecting the optimiser state after a step is different. Its first moment can keep proposing steps out of range even when a fresh gradient points back in.
2. **Selection by the loss.** A per-token hinge adds weight only where it is active. This can reverse the sign of the net gradient. Compute the two signed sums on the same examples to test whether it actually happened.
3. **Repeated residuals.** Five gates of 0.30 sum to 1.50, yet the coefficient on the direct old-state path is 0.70⁵ = 0.16807. The sum measures a chosen depth budget. The full Jacobian also depends on the recurrent proposals, so a budget violation alone cannot establish overshoot.

## Compiler PTX Builtins Added (`rattle/compiler/backend/ptx/src/builtins.rt`)

- All targets (`sm_70`+): `rattle_gpu_abs_f32` (`abs.f32`), `rattle_gpu_sqrt_approx_f32` (`sqrt.approx.f32`), `rattle_gpu_rcp_approx_f32` (`rcp.approx.f32`), `rattle_gpu_lg2_approx_f32` (`lg2.approx.f32`).
- Turing/Ampere/Orin/Hopper (`sm_75`+; statically refused on `sm_70`):
  - `rattle_gpu_tanh_approx_f32` (`tanh.approx.f32`)
  - `rattle_gpu_sigmoid_approx_f32` (`0.5 * tanh(0.5 * x) + 0.5`, overflow-free for all finite/`±inf` inputs)
  - `rattle_gpu_loop_gate_f32(z, g_min, g_max)` (NaN-sanitizing smooth affine-sigmoid gate in `[g_min, g_max]`, mapping `NaN -> g_min`)
  - `rattle_gpu_loop_barrier_grad_f32(z, lambda_b)` (singularity-free exact logit-space log-barrier gradient `lambda_b * clamp(tanh(z / 2), -1, 1)`, mapping `NaN -> -lambda_b`)

## Zero-Axiom Formal Proofs (`proof/src/Lib.antt` & `ptx-model/antt/src/LoopGateMath.antt`)

Checked via `antt check --no-cache` (`56` declarations admitted, `0` rejected, `0` holes, `0` axioms, `0` warnings; `16/16` adversarial negative mutants rejected by `check_proof.py`):

1. **Smooth affine-sigmoid interiority & non-vanishing derivative**: `gMin <= gateGuarded <= gMax`, `NaN -> gMin`, strict interior ceiling `gateAffine < gMax`, and `dg/dz > 0` for all `0 < s < 1000`.
2. **Singularity-free logit-space log-barrier anti-collapse equilibrium**: universally proves that for every finite downward gradient bound `M` and `lambda_b > 0`, whenever `m * delta * s + 2 * lambda_b * s < lambda_b * 1000`, upward log-barrier restoration strictly dominates collapse pressure, while `|dB/dz| <= lambda_b` everywhere (no `1 / (g - g_min)` pole).
3. **Per-token hinge reversal and sign preservation under a common sequence weight** (plus exact `ignore_index = -100` zeroing).
4. **Projected AdamW boundary-momentum anti-latch**: clears into-boundary latch momentum while preserving escape and interior momentum.
5. **Bound on the sum of gate fractions**: proves `sum_{j=0}^{4} g'_j <= B_max` universally for rescaled 5-slot gates while leaving within-budget gates unchanged.
6. **Forever-training adaptive gate-LR governor bounds**.

## Pure-Rattle GPU Kernels & Physical Jetson AGX Orin (SM 8.7) Qualification

- `sm_87.ptx` (6 kernels, `src/lib.rt`): `loop_gate_forward_f32`, `loop_gate_backward_barrier_f32`, `loop_gate_adamw_projected_f32`, `depth_budget_rescale_f32`, `seq_mean_hinge_weights_f32`, `loop_residual_affine_bf16x2`.
- `sm_75.ptx` (5 portable FP32 kernels, `src/sm75.rt`): same anti-collapse suite for Turing (`RTX 2060` / `GTX 1660S` / `T4`) without BF16.
- Assembled on Jetson AGX Orin (`ptxas -O3 -arch=sm_87 -v` and `-arch=sm_75 -v`): **0 bytes stack frame, 0 spill stores, 0 spill loads** across all 6 SM 8.7 kernels (`12–19` registers) and all 5 SM 7.5 kernels (`12–18` registers).
- Physical SM 8.7 execution (`check_device.py`): max gate error `2.01e-6`, max barrier error `1.36e-7`, `seq_mean_hinge_weights_f32` exact `0.0` diff, 300-step GPU adversarial collapse test (`dL/dg = +1.0`) held strict interior equilibrium `g* = 0.079323 > 0.06` (`dg/dz = 0.01869 > 0`), K=6 depth budget damped `1.50 -> 0.50`, and `loop_residual_affine_bf16x2` ran `12.98x` faster than PyTorch eager (`0.0569 ms` vs `0.7378 ms` for 512K BF16 elements).

## Verification Commands

```bash
python3 rattle/examples/jetson_loopgate_math/check_release.py
python3 rattle/examples/jetson_loopgate_math/test_driver.py
python3 rattle/examples/jetson_loopgate_math/check_proof.py
python3 rattle/examples/jetson_loopgate_math/check_device.py   # on NVIDIA SM87 GPU
```
