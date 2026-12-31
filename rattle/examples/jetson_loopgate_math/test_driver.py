#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-side unit tests (zero GPU required) for Rattle LoopGateMath reference model and PTX artifacts."""

from __future__ import annotations

import math
from pathlib import Path

from rattle_loopgate_driver import (
    SM75_KERNELS,
    SM87_KERNELS,
    bf16_bits_to_f32,
    f32_to_bf16_bits,
    ref_adamw_projected,
    ref_backward_barrier,
    ref_barrier_grad,
    ref_depth_budget_rescale,
    ref_loop_gate,
    ref_loop_gate_deriv,
    ref_seq_mean_hinge_weights,
)

HERE = Path(__file__).resolve().parent


def test_ptx_entries_and_instructions() -> None:
    sm87 = (HERE / "sm_87.ptx").read_text("utf-8")
    assert ".target sm_87\n" in sm87
    assert sm87.count(".visible .entry ") == len(SM87_KERNELS)
    for name in SM87_KERNELS:
        assert f".visible .entry {name}(" in sm87, f"missing SM87 entry {name}"
    for instr in ("tanh.approx.f32 ", "cvt.rn.bf16x2.f32 ", "lg2.approx.f32 ", "rcp.approx.f32 ", "sqrt.approx.f32 ", "abs.f32 "):
        assert instr in sm87, f"missing SM87 instruction {instr}"

    sm75 = (HERE / "sm_75.ptx").read_text("utf-8")
    assert ".target sm_75\n" in sm75
    assert sm75.count(".visible .entry ") == len(SM75_KERNELS)
    for name in SM75_KERNELS:
        assert f".visible .entry {name}(" in sm75, f"missing SM75 entry {name}"
    assert "tanh.approx.f32 " in sm75
    assert "bf16" not in sm75


def test_smooth_gate_and_anti_collapse_equilibrium() -> None:
    g_min, g_max, lam = 0.06, 0.65, 0.02
    assert abs(ref_loop_gate(0.0, g_min, g_max) - 0.355) < 1e-7
    assert ref_loop_gate(float("nan"), g_min, g_max) == g_min
    assert ref_loop_gate(float("-inf"), g_min, g_max) == g_min
    assert ref_loop_gate(float("inf"), g_min, g_max) == g_max
    assert ref_barrier_grad(0.0, lam) == 0.0
    assert ref_barrier_grad(float("nan"), lam) == -lam

    # Adversarial collapse test: persistent strong positive loss gradient dL/dg = +1.0
    # Hard-clamped tanh collapses straight into 0.06; smooth affine + log-barrier holds g* > 0.06!
    z = -2.0
    m, v = 0.0, 0.0
    for step in range(1, 301):
        grad_z = ref_backward_barrier(z, 1.0, g_min, g_max, lam, 10.0)
        z, m, v = ref_adamw_projected(
            z, m, v, grad_z, lr=0.05, beta1=0.9, beta2=0.999, eps=1e-8,
            bc1_inv=1.0 / (1.0 - 0.9 ** step), bc2_inv=1.0 / (1.0 - 0.999 ** step),
            z_lo=-8.0, z_hi=8.0,
        )
    g_final = ref_loop_gate(z, g_min, g_max)
    assert g_final > g_min + 0.015, f"gate collapsed to {g_final}"
    assert ref_loop_gate_deriv(z, g_min, g_max) > 0.0


def test_projected_adamw_anti_latch() -> None:
    # At z_lo with downward-pushing positive grad -> momentum cleared to 0.0
    z_new, m_proj, _ = ref_adamw_projected(
        -8.0, 0.5, 0.1, 2.0, 0.1, 0.9, 0.999, 1e-8, 1.0, 1.0, -8.0, 8.0
    )
    assert z_new == -8.0 and m_proj == 0.0
    # At z_lo with upward-escape negative grad -> negative momentum preserved and z moves up!
    z_up, m_up, _ = ref_adamw_projected(
        -8.0, -0.5, 0.1, -2.0, 0.1, 0.9, 0.999, 1e-8, 1.0, 1.0, -8.0, 8.0
    )
    assert z_up > -8.0 and m_up < 0.0


def test_depth_budget_and_seq_mean_hinge() -> None:
    # K=6 overshoot g=0.30 x 5 = 1.50 -> damped to 0.10 each, sum = 0.50
    out, (total, alpha, log2_ret) = ref_depth_budget_rescale([0.30] * 5, 0.50)
    assert abs(total - 1.50) < 1e-6
    assert abs(alpha - (1.0 / 3.0)) < 1e-6
    assert abs(sum(out) - 0.50) < 1e-6
    assert all(abs(g - 0.10) < 1e-6 for g in out)
    assert log2_ret < 0.0

    # Within-budget gates stay identical
    out2, (_, alpha2, _) = ref_depth_budget_rescale([0.08] * 5, 0.50)
    assert alpha2 == 1.0 and out2 == [0.08] * 5

    # Per-token vs sequence-mean hinge sign preservation
    dL_dg = [-4.0, -4.0, 2.0, 3.0]
    tok_diff = [-2.0, -2.0, 1.0, 2.0]
    tok_grad = sum(g for d, g in zip(tok_diff, dL_dg) if d > 0.0)
    assert sum(dL_dg) < 0.0 and tok_grad > 0.0  # per-token flipped sign!

    w = ref_seq_mean_hinge_weights([3.90], [3.85], [10, 20, -100, 40], margin=0.02, scale=0.55, seq_len=4)
    assert w == [0.55, 0.55, 0.0, 0.55]
    # All valid tokens receive identical positive scalar -> preserves true mean gradient sign!
    w_all = ref_seq_mean_hinge_weights([3.90], [3.85], [10, 20, 30, 40], margin=0.02, scale=0.55, seq_len=4)
    assert sum(wi * gi for wi, gi in zip(w_all, dL_dg)) < 0.0

    # BF16 round-trip sanity
    b = f32_to_bf16_bits(0.355)
    assert abs(bf16_bits_to_f32(b) - 0.355) < 0.002


def main() -> None:
    test_ptx_entries_and_instructions()
    test_smooth_gate_and_anti_collapse_equilibrium()
    test_projected_adamw_anti_latch()
    test_depth_budget_and_seq_mean_hinge()
    print("test_driver.py: ALL 4 TEST SUITES PASS (SM87 6 kernels + SM75 5 kernels + anti-collapse math)")


if __name__ == "__main__":
    main()
