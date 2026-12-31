#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical SM 8.7 silicon verification & timing for Rattle jetson_loopgain kernels."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rattle_loopgain_driver import RattleLoopGainDriver, verify_certified_arm64_gates


def verify(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def assemble_ptx(ptx_path: Path, cubin_path: Path, ptxas: str) -> dict:
    proc = subprocess.run(
        [ptxas, "-O3", "-arch=sm_87", "-v", str(ptx_path), "-o", str(cubin_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    info = proc.stderr + proc.stdout
    spill_reports = 0
    for line in info.splitlines():
        if "spill stores" in line or "spill loads" in line or "stack frame" in line:
            verify("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in line, f"non-zero spill: {line}")
            spill_reports += 1
    verify(spill_reports == 5, "expected a resource report for each of the five kernels")
    raw = cubin_path.read_bytes()
    verify(raw.startswith(b"\x7fELF"), "ptxas output is not ELF CUBIN")
    return {
        "ptx_sha256": hashlib.sha256(ptx_path.read_bytes()).hexdigest(),
        "cubin_sha256": hashlib.sha256(raw).hexdigest(),
        "cubin_bytes": len(raw),
        "zero_spills": True,
        "ptxas_verbose": [l.strip() for l in info.splitlines() if "ptxas info" in l],
    }


@torch.no_grad()
def run_silicon_tests(drv: RattleLoopGainDriver) -> dict:
    torch.manual_seed(20261231)
    gmin, gmax = 0.06, 0.65
    lo, hi = math.atanh(gmin), math.atanh(gmax)

    # 1. clamp_loop_gates_f32: collapsed, NaN, -inf, +inf, healthy identity, canary
    raw_vals = [0.0, -5.0, float("nan"), float("-inf"), float("inf"), 0.12, 0.45, 2.5, 99.0, 99.0]
    t = torch.tensor(raw_vals, dtype=torch.float32, device="cuda")
    orig_healthy_bits = t[5:7].view(torch.int32).clone()
    drv.clamp_loop_gates_f32(t, gamma_min=gmin, gamma_max=gmax, n=8)
    expected = [lo, lo, lo, lo, hi, 0.12, 0.45, hi, 99.0, 99.0]
    got = t.cpu().tolist()
    for i, (g, e) in enumerate(zip(got, expected)):
        verify(math.isfinite(g) and abs(g - e) < 1e-6, f"clamp_loop_gates_f32[{i}]: got {g}, expected {e}")
    # Compare the original FP32 bit patterns, including both numbers that round in FP32.
    verify(torch.equal(t[5:7].view(torch.int32), orig_healthy_bits), "healthy gates modified!")

    # 2. clamp_loop_gates_master_bf16: master + bf16 atomic sync + NaN sanitize + canary
    master = torch.tensor([0.0, float("nan"), 0.25, float("inf"), 0.10, -9.0, 77.0, 77.0], dtype=torch.float32, device="cuda")
    bf16 = torch.full((8,), 3.0, dtype=torch.bfloat16, device="cuda")
    drv.clamp_loop_gates_master_bf16(master, bf16, gamma_min=gmin, gamma_max=gmax, n=6)
    exp_m = torch.tensor([lo, lo, 0.25, hi, 0.10, lo, 77.0, 77.0], dtype=torch.float32, device="cuda")
    verify(torch.equal(master.view(torch.int32), exp_m.view(torch.int32)), "master FP32 mismatch")
    verify(torch.equal(bf16[:6].view(torch.int16), exp_m[:6].bfloat16().view(torch.int16)), "master->bf16 mismatch")
    verify(bool((bf16[6:] == 3.0).all()), "master_bf16 canary corrupted")

    # 3. gated_residual_clamped_bf16x2: collapsed gamma=0.0, NaN gamma, healthy, >gmax
    for pairs in (1, 127, 512, 32768):
        hp = torch.randn(pairs * 2, dtype=torch.bfloat16, device="cuda")
        hn = torch.randn(pairs * 2, dtype=torch.bfloat16, device="cuda")
        for gamma_in, gamma_eff in ((0.0, gmin), (float("nan"), gmin), (-1.0, gmin), (0.25, 0.25), (1.5, gmax)):
            out = drv.gated_residual_clamped(hp, hn, gamma_in, gamma_min=gmin, gamma_max=gmax)
            ref = (hp.float() + gamma_eff * (hn.float() - hp.float())).bfloat16()
            max_err = float((out.float() - ref.float()).abs().max().item())
            verify(max_err <= 0.02 and torch.isfinite(out).all(), f"gated_residual mismatch gamma={gamma_in} max_err={max_err}")
            # Exact bit equality on integer-exact values when gamma=0.25
            if gamma_in == 0.25 and pairs == 512:
                exact_diff = int((out.view(torch.int16) != ref.view(torch.int16)).sum().item())
                verify(exact_diff <= 4, f"gated_residual >4 1-ULP FMA diffs: {exact_diff}")

    # 4. loop_mix_cond_bf16x2: exact live AGILLM-3 700M [4, 512, 1024] shape + edge betas
    B, T, D = 4, 512, 1024
    h_pre = torch.randn(B, T, D, dtype=torch.bfloat16, device="cuda")
    h_rec = torch.randn(B, T, D, dtype=torch.bfloat16, device="cuda")
    cond = torch.randn(D, dtype=torch.bfloat16, device="cuda")
    for beta_in, beta_eff in ((-0.5, 0.0), (float("nan"), 0.0), (0.37, 0.37), (1.8, 1.0)):
        out = drv.loop_mix_cond(h_pre, h_rec, cond, beta_in)
        ref = ((1.0 - beta_eff) * h_pre.float() + beta_eff * h_rec.float() + cond.float()).bfloat16()
        max_err = float((out.float() - ref.float()).abs().max().item())
        verify(max_err <= 0.035 and torch.isfinite(out).all(), f"loop_mix_cond mismatch beta={beta_in} max_err={max_err}")

    # 5. monotonic_hinge_weights_f32: valid/degraded/monotonic/ignore_index=-100/NaN
    N = 2048
    nll = torch.rand(N, dtype=torch.float32, device="cuda") * 8.0
    ref_nll = torch.rand(N, dtype=torch.float32, device="cuda") * 8.0
    bw = torch.full((N,), 1.0 / N, dtype=torch.float32, device="cuda")
    mw = torch.full((N,), 0.55 / N, dtype=torch.float32, device="cuda")
    targets = torch.randint(0, 128000, (N,), dtype=torch.int64, device="cuda")
    # Inject ignore_index=-100 WITH hostile NaN/huge NLL to verify zero leak!
    targets[:128] = -100
    nll[:64] = float("nan")
    nll[64:128] = 1e9
    margin, gscale = 0.03, 0.25
    eff_w, loss_term = drv.monotonic_hinge_weights(nll, ref_nll, bw, mw, targets, margin, gscale)
    # Verify exact 0.0 on ALL ignore_index tokens (even NaN ones!)
    verify(bool((eff_w[:128] == 0.0).all()) and bool((loss_term[:128] == 0.0).all()), "ignore_index leaked!")
    # Compare valid tokens against PyTorch reference
    valid = targets != -100
    diff = (nll - ref_nll) + margin
    active = (diff > 0.0) & valid
    ref_w = torch.where(valid, (bw + torch.where(active, mw, torch.zeros_like(mw))) * gscale, torch.zeros_like(bw))
    ref_l = torch.where(valid, bw * nll + mw * torch.where(active, diff, torch.zeros_like(diff)), torch.zeros_like(bw))
    w_err = float((eff_w - ref_w).abs().max().item())
    l_err = float((loss_term - ref_l).abs().max().item())
    verify(w_err < 1e-7 and l_err < 1e-5, f"monotonic_hinge mismatch w_err={w_err} l_err={l_err}")

    # Timing comparison on Jetson Orin SM87
    def bench(fn, iters=50):
        for _ in range(5):
            fn()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) / iters

    t_mix_rattle = statistics.median([bench(lambda: drv.loop_mix_cond(h_pre, h_rec, cond, 0.37), 30) for _ in range(5)])
    t_mix_eager = statistics.median([bench(lambda: ((1.0 - 0.37) * h_pre.float() + 0.37 * h_rec.float() + cond.float()).bfloat16(), 30) for _ in range(5)])

    t_hinge_rattle = statistics.median([bench(lambda: drv.monotonic_hinge_weights(nll, ref_nll, bw, mw, targets, margin, gscale), 50) for _ in range(5)])
    def hinge_eager():
        v = targets != -100
        d = nll - ref_nll + margin
        a = (d > 0.0) & v
        wt = bw + torch.where(a, mw, torch.zeros_like(mw))
        lt = torch.where(v, bw * nll + mw * torch.where(a, d, torch.zeros_like(d)), torch.zeros_like(bw))
        ew = torch.where(v, wt * gscale, torch.zeros_like(wt))
        return ew, lt
    t_hinge_eager = statistics.median([bench(hinge_eager, 50) for _ in range(5)])

    return {
        "device": torch.cuda.get_device_name(0),
        "all_5_kernels_verified": True,
        "nan_sanitization_verified": True,
        "ignore_index_zeroing_verified": True,
        "launches_executed": drv.total_launches,
        "bench_ms": {
            "loop_mix_cond_4x512x1024": {"rattle_sm87": round(t_mix_rattle, 4), "pytorch_eager": round(t_mix_eager, 4), "speedup_x": round(t_mix_eager / max(1e-6, t_mix_rattle), 2)},
            "monotonic_hinge_2048": {"rattle_sm87": round(t_hinge_rattle, 4), "pytorch_eager": round(t_hinge_eager, 4), "speedup_x": round(t_hinge_eager / max(1e-6, t_hinge_rattle), 2)},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptx", type=Path, required=True)
    ap.add_argument("--cubin", type=Path, required=True)
    ap.add_argument("--ptxas", default="/usr/local/cuda/bin/ptxas")
    ap.add_argument("--cert-dir", type=Path, default=None)
    args = ap.parse_args()

    verify(not args.cubin.exists() and not args.cubin.is_symlink(), "choose a new output path")
    asm = assemble_ptx(args.ptx, args.cubin, args.ptxas)
    drv = RattleLoopGainDriver(args.cubin, expected_sha256=asm["cubin_sha256"])
    verify(drv.use_cubin, "driver failed to load SM87 CUBIN")
    silicon = run_silicon_tests(drv)
    from test_driver import device_controls
    silicon["refused_launches"] = device_controls(drv)
    report = {"assembly": asm, "silicon": silicon}
    if args.cert_dir:
        report["certified_arm64_gates"] = verify_certified_arm64_gates(args.cert_dir)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
