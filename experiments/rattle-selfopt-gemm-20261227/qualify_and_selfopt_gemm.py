#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Physical GTX 1650 Qualification, Poison-Fill Replay Audit & Rattle Proof-Guided Self-Optimization."""
from __future__ import annotations
import argparse
import ctypes as C
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
import numpy as np
import torch

from rattle_selfopt_gemm import (
    RattleGemmDriver, CanaryBuffer, View, GemmPlan, GemmBackwardPlan, POLICIES
)

# Exact CASES, TIMING_CASES, SEEDS, ATOL, RTOL from qualify_rattle_batched_gemm.py
EXACT_CASES = [
    (1, 3, 5, 7), (2, 5, 7, 3), (3, 1, 1, 1), (2, 17, 33, 9),
    (1, 7, 1024, 3), (1, 3, 1025, 5), (2, 3, 2051, 3), (1, 1025, 7, 3),
]
LARGE_CASES = [
    (1, 128, 128, 128),
    (4, 64, 256, 64),
    (1, 256, 256, 256),
    (1, 512, 512, 512),
]
TIMING_CASES_EXACT = [(2, 8, 16, 16), (2, 16, 32, 24), (1, 32, 64, 32)]
TIMING_CASES_LARGE = [(1, 128, 128, 128), (4, 64, 256, 64), (1, 256, 256, 256), (1, 512, 512, 512)]
REPLAY_CASES = [(2, 17, 33, 9), (1, 65, 67, 63)]
SEEDS = [101, 202, 303]
ATOL = 3e-4
RTOL = 3e-4
POLICY_ORDER = list(POLICIES.keys())


class NoTorchArithmetic:
    """Blocks PyTorch GEMM entrypoints during candidate execution to prevent hidden fallback."""
    FUNCS = ("bmm", "matmul", "mm", "addmm", "baddbmm", "einsum")

    def __enter__(self):
        self._saved = {}
        for name in self.FUNCS:
            if hasattr(torch, name):
                self._saved[name] = getattr(torch, name)
                setattr(torch, name, self._forbid(name))
        return self

    def _forbid(self, name):
        def _boom(*args, **kwargs):
            raise RuntimeError(f"FORBIDDEN PyTorch arithmetic call during Rattle candidate: torch.{name}")
        return _boom

    def __exit__(self, *exc):
        for name, fn in self._saved.items():
            setattr(torch, name, fn)


def comparison(actual, expected):
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    diff = np.abs(a - b)
    return {
        "passed": bool(np.isfinite(a).all() and np.allclose(a, b, atol=ATOL, rtol=RTOL)),
        "max_abs": float(np.max(diff)),
        "rel_l2": float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)),
        "elements": int(a.size),
    }


def make_inputs(shape, seed):
    b, m, k, n = shape
    rng = np.random.default_rng(seed)
    a = (rng.normal(size=(b, m, k)) / math.sqrt(k)).astype(np.float32)
    bm = (rng.normal(size=(b, k, n)) / math.sqrt(k)).astype(np.float32)
    g = (rng.normal(size=(b, m, n)) / math.sqrt(max(m, n))).astype(np.float32)
    return a, bm, g


def make_views(driver, a, b, g):
    va = View(CanaryBuffer(driver, a.shape, a), a.shape)
    vb = View(CanaryBuffer(driver, b.shape, b), b.shape)
    vg = View(CanaryBuffer(driver, g.shape, g), g.shape)
    vc = View(CanaryBuffer(driver, g.shape), g.shape)
    da = View(CanaryBuffer(driver, a.shape), a.shape)
    db = View(CanaryBuffer(driver, b.shape), b.shape)
    return va, vb, vg, vc, da, db


def verify_policy_on_case(driver, policy, shape, seed):
    start = len(driver.buffers)
    a, b, g = make_inputs(shape, seed)
    va, vb, vg, vc, da, db = make_views(driver, a, b, g)
    # Poison outputs before execution
    vc.buffer.poison(float("nan"))
    da.buffer.poison(float("nan"))
    db.buffer.poison(float("nan"))
    fwd = GemmPlan(driver, CanaryBuffer, va, vb, vc, policy=policy)
    bwd = GemmBackwardPlan(driver, CanaryBuffer, va, vb, vg, da, db, policy=policy)
    with NoTorchArithmetic():
        fwd.execute()
        bwd.execute()
        driver.sync()

    ta = torch.tensor(a, device="cuda", requires_grad=True)
    tb = torch.tensor(b, device="cuda", requires_grad=True)
    tg = torch.tensor(g, device="cuda")
    out = torch.bmm(ta, tb)
    (out * tg).sum().backward()
    torch.cuda.synchronize()

    got = [vc.buffer.read(), da.buffer.read(), db.buffer.read()]
    t_ref = [out.detach().cpu().numpy(), ta.grad.detach().cpu().numpy(), tb.grad.detach().cpu().numpy()]
    a64, b64, g64 = a.astype(np.float64), b.astype(np.float64), g.astype(np.float64)
    fp64_ref = [
        a64 @ b64,
        g64 @ b64.transpose(0, 2, 1),
        a64.transpose(0, 2, 1) @ g64,
    ]
    vs_torch = {k: comparison(x, y) for k, x, y in zip(("forward", "da", "db"), got, t_ref)}
    vs_fp64 = {k: comparison(x, y) for k, x, y in zip(("forward", "da", "db"), got, fp64_ref)}
    unchanged = all(np.array_equal(v.buffer.read(), x) for v, x in zip((va, vb, vg), (a, b, g)))
    canaries = driver.check_canaries()
    passed = (
        all(x["passed"] for x in vs_torch.values())
        and all(x["passed"] for x in vs_fp64.values())
        and unchanged and canaries
    )
    driver.release_buffers(start)
    del ta, tb, tg, out
    return {
        "policy": policy, "shape": list(shape), "seed": seed, "passed": passed,
        "max_abs_vs_torch": max(x["max_abs"] for x in vs_torch.values()),
        "max_abs_vs_fp64": max(x["max_abs"] for x in vs_fp64.values()),
        "inputs_unchanged": unchanged, "canaries": canaries, "scratch_bytes": fwd.scratch_bytes + bwd.scratch_bytes,
    }


def verify_poison_replay(driver, policy, shape):
    """Per codex-rattle-replay-audit-0302: poison outputs, run, overwrite inputs at SAME addresses, poison again, replay SAME plans."""
    start = len(driver.buffers)
    a1, b1, g1 = make_inputs(shape, 404)
    va, vb, vg, vc, da, db = make_views(driver, a1, b1, g1)
    fwd = GemmPlan(driver, CanaryBuffer, va, vb, vc, policy=policy)
    bwd = GemmBackwardPlan(driver, CanaryBuffer, va, vb, vg, da, db, policy=policy)

    # Run 1 with NaN poison
    vc.buffer.poison(float("nan"))
    da.buffer.poison(float("nan"))
    db.buffer.poison(float("nan"))
    with NoTorchArithmetic():
        fwd.execute(); bwd.execute(); driver.sync()
    r1 = [vc.buffer.read(), da.buffer.read(), db.buffer.read()]
    ref1 = [
        a1.astype(np.float64) @ b1.astype(np.float64),
        g1.astype(np.float64) @ b1.astype(np.float64).transpose(0, 2, 1),
        a1.astype(np.float64).transpose(0, 2, 1) @ g1.astype(np.float64),
    ]
    ok1 = all(comparison(x, y)["passed"] for x, y in zip(r1, ref1))

    # Overwrite A, B, dC IN-PLACE at EXACT SAME pointers + poison outputs with -99999.0
    a2, b2, g2 = make_inputs(shape, 909)
    va.buffer.write(a2)
    vb.buffer.write(b2)
    vg.buffer.write(g2)
    vc.buffer.poison(-99999.0)
    da.buffer.poison(-99999.0)
    db.buffer.poison(-99999.0)

    # Replay EXACT SAME fwd and bwd plans!
    with NoTorchArithmetic():
        fwd.execute(); bwd.execute(); driver.sync()
    r2 = [vc.buffer.read(), da.buffer.read(), db.buffer.read()]
    ref2 = [
        a2.astype(np.float64) @ b2.astype(np.float64),
        g2.astype(np.float64) @ b2.astype(np.float64).transpose(0, 2, 1),
        a2.astype(np.float64).transpose(0, 2, 1) @ g2.astype(np.float64),
    ]
    ok2 = all(comparison(x, y)["passed"] for x, y in zip(r2, ref2))
    changed = all(not np.allclose(x, y, atol=1e-2) for x, y in zip(r1, r2))
    canaries = driver.check_canaries()
    driver.release_buffers(start)
    return {"policy": policy, "shape": list(shape), "run1_ok": ok1, "run2_same_addr_ok": ok2, "outputs_changed": changed, "canaries": canaries, "passed": bool(ok1 and ok2 and changed and canaries)}


def time_methods_on_shape(driver, shape, methods, seeds=SEEDS, trials=7, inner_reps=1):
    """Rotating paired timing of multiple methods (including 'pytorch') across seeds and trials."""
    per_seed = {m: [] for m in methods}
    for s_idx, seed in enumerate(seeds):
        start = len(driver.buffers)
        a, b, g = make_inputs(shape, seed)
        va, vb, vg, vc, da, db = make_views(driver, a, b, g)
        ta = torch.tensor(a, device="cuda")
        tb = torch.tensor(b, device="cuda")
        tg = torch.tensor(g, device="cuda")

        plans = {}
        for m in methods:
            if m != "pytorch":
                plans[m] = (
                    GemmPlan(driver, CanaryBuffer, va, vb, vc, policy=m),
                    GemmBackwardPlan(driver, CanaryBuffer, va, vb, vg, da, db, policy=m),
                )

        def run_one(m):
            if m == "pytorch":
                for _ in range(inner_reps):
                    c = torch.bmm(ta, tb)
                    da_t = torch.bmm(tg, tb.transpose(1, 2))
                    db_t = torch.bmm(ta.transpose(1, 2), tg)
                torch.cuda.synchronize()
                return c, da_t, db_t
            else:
                fwd, bwd = plans[m]
                with NoTorchArithmetic():
                    for _ in range(inner_reps):
                        fwd.execute()
                        bwd.execute()
                    driver.sync()

        # Warmup all methods
        for m in methods:
            run_one(m)

        samples = {m: [] for m in methods}
        for tr in range(trials):
            rot = (tr + s_idx) % len(methods)
            order = methods[rot:] + methods[:rot]
            for m in order:
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                run_one(m)
                dt_ns = (time.perf_counter_ns() - t0) / inner_reps
                samples[m].append(dt_ns)

        for m in methods:
            per_seed[m].append(statistics.median(samples[m]))

        driver.release_buffers(start)
        del ta, tb, tg

    out = {}
    pt_med = statistics.median(per_seed["pytorch"])
    for m in methods:
        med_ns = statistics.median(per_seed[m])
        ratios = [per_seed["pytorch"][i] / per_seed[m][i] for i in range(len(seeds))]
        gmean_idx = 100.0 * math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        out[m] = {
            "median_ns": int(round(med_ns)),
            "median_us": round(med_ns / 1000.0, 2),
            "per_seed_us": [round(x / 1000.0, 2) for x in per_seed[m]],
            "index_vs_pytorch": round(gmean_idx, 2),
            "speedup_vs_old_rattle_2_55": round(gmean_idx / 2.550172, 2),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubins", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--proved-so", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    driver = RattleGemmDriver(args.cubins, args.meta, args.proved_so)
    report = {
        "schema": "rattle-selfopt-gemm-qualification-v1",
        "device": {"name": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "cuda": str(torch.version.cuda)},
        "proved_so_loaded": driver.proved_so is not None,
        "kernel_identities": driver.identities,
        "policies": POLICIES,
    }

    # 1. Correctness qualification: ALL 7 policies across ALL 8 EXACT_CASES (seed 101) + full 3-seed on C2/C3/C4/C6 + LARGE_CASES!
    print("=== [1/4] CORRECTNESS QUALIFICATION (ALL 7 POLICIES) ===", flush=True)
    policy_pass = {p: True for p in POLICY_ORDER}
    correctness_rows = []
    for p in POLICY_ORDER:
        for shape in EXACT_CASES:
            seeds_here = SEEDS if p in ("C3_smem16_fused", "C6_smem64_bk16_4x4", "C8_pipe64_bk8_8x4", "C9_pipe64_bk16_8x4") else [101]
            for seed in seeds_here:
                r = verify_policy_on_case(driver, p, shape, seed)
                correctness_rows.append(r)
                if not r["passed"]:
                    policy_pass[p] = False
                    print(f"  [FAIL] {p} {shape} seed={seed}: {r}", flush=True)
        for shape in LARGE_CASES:
            r = verify_policy_on_case(driver, p, shape, 101)
            correctness_rows.append(r)
            if not r["passed"]:
                policy_pass[p] = False
                print(f"  [FAIL] {p} {shape} seed=101: {r}", flush=True)
        print(f"  [POLICY {p:18s}] all_passed={policy_pass[p]} (cases checked)", flush=True)
    report["correctness"] = {
        "total_runs": len(correctness_rows),
        "total_tensor_checks": len(correctness_rows) * 6,  # 3 outputs x (vs_torch + vs_fp64)
        "all_passed": all(r["passed"] for r in correctness_rows),
        "per_policy_passed": policy_pass,
        "max_abs_vs_torch": max(r["max_abs_vs_torch"] for r in correctness_rows),
        "max_abs_vs_fp64": max(r["max_abs_vs_fp64"] for r in correctness_rows),
    }
    assert report["correctness"]["all_passed"], "Correctness failure!"

    # 2. Poison-Fill + Changed-Input Same-Address Replay Audit
    print("=== [2/4] POISON-FILL & SAME-ADDRESS REPLAY AUDIT ===", flush=True)
    replay_rows = []
    for p in POLICY_ORDER:
        for shape in REPLAY_CASES:
            rr = verify_poison_replay(driver, p, shape)
            replay_rows.append(rr)
            if not rr["passed"]:
                policy_pass[p] = False
                print(f"  [REPLAY FAIL] {p} {shape}: {rr}", flush=True)
    report["replay_audit"] = {
        "total_checks": len(replay_rows),
        "all_passed": all(r["passed"] for r in replay_rows),
        "cases": replay_rows,
    }
    print(f"  Replay audit: {len(replay_rows)}/{len(replay_rows)} PASSED={report['replay_audit']['all_passed']}", flush=True)
    assert report["replay_audit"]["all_passed"], "Replay audit failure!"

    # 3. Physical GTX 1650 Self-Optimization Candidate Sweep
    print("=== [3/4] SELF-OPTIMIZATION CANDIDATE SWEEP ON GTX 1650 ===", flush=True)
    methods_all = ["pytorch"] + POLICY_ORDER
    sweep_exact_single = {}
    sweep_exact_chained = {}
    sweep_large = {}

    for shape in TIMING_CASES_EXACT:
        key = "x".join(map(str, shape))
        sweep_exact_single[key] = time_methods_on_shape(driver, shape, methods_all, seeds=SEEDS, trials=7, inner_reps=1)
        sweep_exact_chained[key] = time_methods_on_shape(driver, shape, methods_all, seeds=SEEDS, trials=7, inner_reps=20)
        best_p = max(POLICY_ORDER, key=lambda p: sweep_exact_single[key][p]["index_vs_pytorch"])
        print(f"  EXACT {key:12s} (1x): PyTorch={sweep_exact_single[key]['pytorch']['median_us']:6.1f}us | Best={best_p} {sweep_exact_single[key][best_p]['median_us']:6.1f}us (idx={sweep_exact_single[key][best_p]['index_vs_pytorch']:.2f})", flush=True)
        best_c = max(POLICY_ORDER, key=lambda p: sweep_exact_chained[key][p]["index_vs_pytorch"])
        print(f"  EXACT {key:12s}(20x): PyTorch={sweep_exact_chained[key]['pytorch']['median_us']:6.1f}us | Best={best_c} {sweep_exact_chained[key][best_c]['median_us']:6.1f}us (idx={sweep_exact_chained[key][best_c]['index_vs_pytorch']:.2f})", flush=True)

    for shape in TIMING_CASES_LARGE:
        key = "x".join(map(str, shape))
        sweep_large[key] = time_methods_on_shape(driver, shape, methods_all, seeds=SEEDS, trials=7, inner_reps=5)
        best_l = max(POLICY_ORDER, key=lambda p: sweep_large[key][p]["index_vs_pytorch"])
        print(f"  LARGE {key:14s}: PyTorch={sweep_large[key]['pytorch']['median_us']:7.1f}us | Best={best_l} {sweep_large[key][best_l]['median_us']:7.1f}us (idx={sweep_large[key][best_l]['index_vs_pytorch']:.2f})", flush=True)

    report["sweep_exact_single"] = sweep_exact_single
    report["sweep_exact_chained"] = sweep_exact_chained
    report["sweep_large"] = sweep_large

    # 4. Rattle-Proved Self-Optimization Selection + Negative-Control Mutant Rejection + Confirmatory Run
    print("=== [4/4] RATTLE-PROVED SELF-OPTIMIZATION SELECTION & CONFIRMATORY RUN ===", flush=True)
    def rattle_select_regime(regime_name, table, shape_keys):
        cand_ns = []
        cand_ok = []
        for p in POLICY_ORDER:
            g_ns = math.exp(sum(math.log(max(1, table[k][p]["median_ns"])) for k in shape_keys) / len(shape_keys))
            cand_ns.append(int(round(g_ns)))
            cand_ok.append(1 if policy_pass[p] else 0)
        mutant_idx = len(cand_ns)
        cand_ns.append(1000)
        cand_ok.append(0)
        n_cands = len(cand_ns)
        if driver.proved_so is not None:
            ok_arr = (C.c_int64 * 16)(*(cand_ok + [0] * (16 - n_cands)))
            ns_arr = (C.c_int64 * 16)(*(cand_ns + [0] * (16 - n_cands)))
            win_idx = int(driver.proved_so.rattle_gemm_selfopt_select(n_cands, ok_arr, ns_arr))
            admitted = int(driver.proved_so.rattle_gemm_selfopt_admit_winner(win_idx, cand_ok[win_idx], cand_ns[win_idx], cand_ns[0]))
            mutant_admitted = int(driver.proved_so.rattle_gemm_selfopt_admit_winner(mutant_idx, 0, 1000, cand_ns[0]))
            assert mutant_admitted == 0, "Negative control mutant MUST be rejected!"
        else:
            valid = [i for i in range(n_cands) if cand_ok[i] == 1 and cand_ns[i] > 0]
            win_idx = min(valid, key=lambda i: cand_ns[i])
            admitted = 1 if cand_ns[win_idx] < cand_ns[0] else 0
            mutant_admitted = 0
        assert win_idx != mutant_idx, "Selector MUST NEVER pick unproved mutant!"
        winner_name = POLICY_ORDER[win_idx]
        return {
            "regime": regime_name, "shapes": shape_keys,
            "winner_idx": win_idx, "winner_policy": winner_name,
            "winner_gmean_ns": cand_ns[win_idx], "c0_baseline_gmean_ns": cand_ns[0],
            "admitted_beats_c0": bool(admitted == 1),
            "unproved_mutant_rejected": bool(mutant_admitted == 0 and win_idx != mutant_idx),
            "used_proved_so": driver.proved_so is not None,
        }

    sel_tiny = rattle_select_regime("tiny_exact", sweep_exact_single, ["2x8x16x16", "2x16x32x24", "1x32x64x32"])
    sel_med = rattle_select_regime("medium_transformer", sweep_large, ["1x128x128x128", "4x64x256x64"])
    sel_large = rattle_select_regime("large_transformer", sweep_large, ["1x256x256x256", "1x512x512x512"])

    driver.auto_policy_table["tiny_policy"] = sel_tiny["winner_policy"]
    driver.auto_policy_table["med_policy"] = sel_med["winner_policy"]
    driver.auto_policy_table["large_policy"] = sel_large["winner_policy"]
    # Adjust thresholds so (1,128,128,128) & (4,64,256,64) hit med_policy and >=256x256 hits large_policy
    driver.auto_policy_table["tiny_max_mn"] = 2048
    driver.auto_policy_table["med_max_mn"] = 32768

    report["selfopt_selection"] = {
        "tiny": sel_tiny, "medium": sel_med, "large": sel_large,
        "selected_dispatch_table": dict(driver.auto_policy_table),
    }
    print(f"  PROVED WINNERS -> tiny={sel_tiny['winner_policy']}, med={sel_med['winner_policy']}, large={sel_large['winner_policy']}", flush=True)

    # Confirmatory fresh paired run of AUTO_SELFOPT vs PyTorch across ALL 7 shapes!
    confirm_exact_1x = {}
    confirm_exact_20x = {}
    confirm_large = {}
    for shape in TIMING_CASES_EXACT:
        k = "x".join(map(str, shape))
        confirm_exact_1x[k] = time_methods_on_shape(driver, shape, ["pytorch", "AUTO_SELFOPT"], seeds=SEEDS, trials=7, inner_reps=1)
        confirm_exact_20x[k] = time_methods_on_shape(driver, shape, ["pytorch", "AUTO_SELFOPT"], seeds=SEEDS, trials=7, inner_reps=20)
    for shape in TIMING_CASES_LARGE:
        k = "x".join(map(str, shape))
        confirm_large[k] = time_methods_on_shape(driver, shape, ["pytorch", "AUTO_SELFOPT"], seeds=SEEDS, trials=7, inner_reps=5)

    # Geometric mean combined speed indices across suites
    def suite_gmean(tbl):
        vals = [tbl[k]["AUTO_SELFOPT"]["index_vs_pytorch"] for k in tbl]
        return round(math.exp(sum(math.log(v) for v in vals) / len(vals)), 2)

    g_exact_1x = suite_gmean(confirm_exact_1x)
    g_exact_20x = suite_gmean(confirm_exact_20x)
    g_large = suite_gmean(confirm_large)

    report["confirmatory_auto_selfopt"] = {
        "exact_timing_cases_1x": confirm_exact_1x,
        "exact_timing_cases_20x": confirm_exact_20x,
        "large_transformer_cases": confirm_large,
        "combined_index_exact_1x_vs_pytorch100": g_exact_1x,
        "combined_index_exact_20x_vs_pytorch100": g_exact_20x,
        "combined_index_large_vs_pytorch100": g_large,
        "speedup_exact_1x_vs_old_rattle_2_55": round(g_exact_1x / 2.550172, 2),
        "speedup_exact_20x_vs_old_rattle_2_55": round(g_exact_20x / 2.550172, 2),
    }

    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"=== FINAL CONFIRMATORY AUTO_SELFOPT RESULTS ===", flush=True)
    print(f"  Exact TIMING_CASES (1x single-pair):  Rattle={g_exact_1x:.2f} vs PyTorch=100.00 ({g_exact_1x/2.550172:.1f}x faster than old Rattle 2.55!)", flush=True)
    print(f"  Exact TIMING_CASES (20x chained):     Rattle={g_exact_20x:.2f} vs PyTorch=100.00 ({g_exact_20x/2.550172:.1f}x faster than old Rattle 2.55!)", flush=True)
    print(f"  Large Transformer (128..512):         Rattle={g_large:.2f} vs PyTorch=100.00", flush=True)
    print(f"  Wrote full report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
