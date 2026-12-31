# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Negative controls for the SM87 host wrapper. Never dispatch deliberately invalid inputs."""
from unittest.mock import patch

import torch


def device_controls(drv):
    gate = torch.arange(8, dtype=torch.float32, device="cuda")
    act = torch.zeros(8, dtype=torch.bfloat16, device="cuda")
    wide = torch.zeros(10, dtype=torch.bfloat16, device="cuda")[1:9]
    ids = torch.full((8,), 7, dtype=torch.int64, device="cuda")
    host = torch.ones(8)
    tests = [
        lambda: drv.clamp_loop_gates_f32(gate, n=9),
        lambda: drv.clamp_loop_gates_f32(gate, n=-1),
        lambda: drv.clamp_loop_gates_f32(gate, n=True),
        lambda: drv.clamp_loop_gates_f32(gate, n=2**32),
        lambda: drv.clamp_loop_gates_f32(gate, gamma_min=.8),
        lambda: drv.clamp_loop_gates_f32(gate, gamma_max=float("nan")),
        lambda: drv.clamp_loop_gates_f32(gate[::2]),
        lambda: drv.clamp_loop_gates_master_bf16(gate, act[:2]),
        lambda: drv.clamp_loop_gates_master_bf16(gate, gate.view(torch.bfloat16)),
        lambda: drv.gated_residual_clamped(act, act.view(2, 4), .2),
        lambda: drv.gated_residual_clamped(wide, act, .2),
        lambda: drv.gated_residual_clamped(act[:7], act[:7], .2),
        lambda: drv.loop_mix_cond(act, act, act[:3], .1),
        lambda: drv.loop_mix_cond(act, act[:4], act[:2], .1),
        lambda: drv.monotonic_hinge_weights(gate, host, gate, gate, ids, .03, .25),
        lambda: drv.monotonic_hinge_weights(gate, gate, gate[:7], gate, ids, .03, .25),
        lambda: drv.monotonic_hinge_weights(gate, gate, gate, gate, ids.view(2, 4), .03, .25),
        lambda: drv.monotonic_hinge_weights(gate, gate, gate, gate, ids, float("inf"), .25),
        lambda: drv.monotonic_hinge_weights(gate, gate, gate, gate, ids.int(), .03, .25),
    ]
    with patch.object(drv, "_launch", side_effect=AssertionError("unsafe dispatch")) as launch:
        for index, op in enumerate(tests):
            try:
                op()
            except ValueError:
                continue
            raise AssertionError(f"accepted malformed call {index}")
        drv.clamp_loop_gates_f32(gate, n=0)
        launch.assert_not_called()
    return len(tests)
