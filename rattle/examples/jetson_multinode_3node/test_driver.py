#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify SM87/SM75 PTX kernel contracts (host-safe) and optional silicon accuracy on CUDA GPUs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check_ptx_exports() -> dict:
    sm87 = (HERE / "sm_87.ptx").read_text(encoding="utf-8")
    sm75 = (HERE / "sm_75.ptx").read_text(encoding="utf-8")
    expected_sm87 = (
        "rattle_clb_int4_stats_sm87",
        "rattle_clb_int4_merge_bf16_sm87",
        "rattle_clb_pack_bf16_to_fp16_sm87",
        "rattle_clb_int4_peer_dot_sm87",
        "rattle_clb_int4_dual_merge_bf16_sm87",
    )
    expected_sm75 = (
        "rattle_clb_pack_int4_sm75",
        "rattle_clb_inv_edm_weight_sm75",
    )
    assert ".target sm_87\n" in sm87, "sm_87.ptx missing .target sm_87"
    assert ".target sm_75\n" in sm75, "sm_75.ptx missing .target sm_75"
    for k in expected_sm87:
        assert f".visible .entry {k}(" in sm87, f"missing SM87 entry {k}"
    for k in expected_sm75:
        assert f".visible .entry {k}(" in sm75, f"missing SM75 entry {k}"
    return {"sm87_entries": len(expected_sm87), "sm75_entries": len(expected_sm75)}


def check_sm87_silicon(base_dir: Path) -> dict:
    import torch
    from rattle_clb_3node_driver import RattleCLB3NodeSM87Driver

    drv = RattleCLB3NodeSM87Driver(base_dir)
    assert drv.available, f"SM87 driver unavailable in {base_dir}"
    torch.manual_seed(42)
    n = 65536
    master = torch.randn(n, device="cuda", dtype=torch.float32)
    weight = master.to(torch.bfloat16).contiguous()
    q1_s = torch.randint(-8, 8, (n,), device="cuda", dtype=torch.int32)
    q2_s = torch.randint(-8, 8, (n,), device="cuda", dtype=torch.int32)
    q1_p = ((q1_s[0::2] + 8) | ((q1_s[1::2] + 8) << 4)).to(torch.uint8).contiguous()
    q2_p = ((q2_s[0::2] + 8) | ((q2_s[1::2] + 8) << 4)).to(torch.uint8).contiguous()
    sc1, sc2 = 1.25e-4, 9.5e-5
    buf = torch.zeros(3, device="cuda", dtype=torch.float32)
    drv.int4_peer_dot(q1_p, q2_p, sc1, sc2, buf)
    torch.cuda.synchronize()
    ref_dot = float(((q1_s.float() * sc1) * (q2_s.float() * sc2)).sum().item())
    peer_rel_err = abs(buf[0].item() - ref_dot) / max(abs(ref_dot), 1e-12)
    assert peer_rel_err < 1e-5, f"peer_dot rel_err={peer_rel_err}"

    m_ref = master.clone() + (q1_s.float() * (0.115 * sc1)) + (q2_s.float() * (0.115 * sc2))
    w_ref = m_ref.to(torch.bfloat16)
    drv.int4_dual_merge_bf16(master, weight, q1_p, q2_p, 0.115 * sc1, 0.115 * sc2)
    torch.cuda.synchronize()
    max_err = float((master - m_ref).abs().max().item())
    bf16_exact = bool(torch.equal(weight.view(torch.int16), w_ref.view(torch.int16)))
    assert max_err < 1e-6 and bf16_exact, f"dual_merge mismatch max_err={max_err} exact={bf16_exact}"
    return {
        "cubin_sha256": drv.cubin_sha256,
        "peer_dot_rel_err": peer_rel_err,
        "dual_merge_max_err": max_err,
        "dual_merge_bf16_bit_exact": bf16_exact,
        "launches": drv.launches,
    }


def check_sm75_silicon(base_dir: Path) -> dict:
    import torch
    from rattle_clb_3node_driver import RattleCLBSM75Driver

    drv = RattleCLBSM75Driver(base_dir)
    assert drv.available, f"SM75 driver unavailable in {base_dir}"
    torch.manual_seed(7)
    n = 65536
    w = torch.randn(n, device="cuda", dtype=torch.float32)
    anc = w - 0.005 * torch.randn(n, device="cuda", dtype=torch.float32)
    delta = w - anc
    scale = float(delta.abs().max().item()) / 7.0
    q = drv.pack_int4(w, anc, scale)
    torch.cuda.synchronize()
    ref_s = torch.clamp(torch.round(delta / scale), -8, 7).to(torch.int32)
    ref_p = ((ref_s[0::2] + 8) | ((ref_s[1::2] + 8) << 4)).to(torch.uint8)
    bit_exact = bool(torch.equal(q, ref_p))
    assert bit_exact, "SM75 INT4 pack mismatch"
    w_edm = drv.inv_edm_weight(0.5, 0.0625)
    edm_err = abs(w_edm - (0.25 / (0.25 + 0.0625)))
    assert edm_err < 1e-6, f"SM75 Inv-EDM err={edm_err}"
    return {
        "cubin_sha256": drv.cubin_sha256,
        "pack_int4_bit_exact": bit_exact,
        "inv_edm_err": edm_err,
        "launches": drv.launches,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sm87-dir", type=Path, default=None, help="Directory with compiled SM87 cubin + receipt")
    ap.add_argument("--sm75-dir", type=Path, default=None, help="Directory with compiled SM75 cubin + receipt")
    args = ap.parse_args()
    out = {"host_ptx": check_ptx_exports()}
    if args.sm87_dir is not None:
        out["sm87_silicon"] = check_sm87_silicon(args.sm87_dir)
    if args.sm75_dir is not None:
        out["sm75_silicon"] = check_sm75_silicon(args.sm75_dir)
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
