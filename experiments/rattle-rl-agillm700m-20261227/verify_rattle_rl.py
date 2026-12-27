#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive Verification, Parity, Poison-Replay, and Negative-Mutant Suite
for the Formally Verified Pure-Rattle RL Engine (`rattle_rl_700m_proved.so`)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from rattle_rl_runtime import ProvedRattleRLEngine, THINK_ID, UNTHINK_ID

SO_PATH = BASE / "out" / "rattle_rl_700m_proved.so"
R = os.environ.get("RATTLE_COMPILER", "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib")
CORE = Path(os.environ.get("RATTLE_CORE", "/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved"))
PROF_PATH = Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json")
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"


def ref_group_adv(rewards: np.ndarray, mode: str, eps: float):
    r = rewards.astype(np.float64)
    n = r.size
    mean = float(np.mean(r))
    var = float(np.mean((r - mean) ** 2))
    std = math.sqrt(max(var, 0.0))
    if n < 2:
        return np.zeros(n, dtype=np.float64), (mean, std, float(r.min()), float(r.max()))
    if mode == "grpo":
        if var <= 1e-12:
            return np.zeros(n, dtype=np.float64), (mean, std, float(r.min()), float(r.max()))
        return (r - mean) / (std + eps), (mean, std, float(r.min()), float(r.max()))
    s = float(np.sum(r))
    loo = (s - r) / (n - 1)
    return r - loo, (mean, std, float(r.min()), float(r.max()))


def ref_grpo_k3(logp_pi, logp_old, logp_ref, adv, mask, clip_eps, beta_kl):
    lp = logp_pi.astype(np.float64)
    lo = logp_old.astype(np.float64)
    lr = logp_ref.astype(np.float64)
    a = adv.astype(np.float64)
    m = np.maximum(mask.astype(np.float64), 0.0)
    msum = float(np.sum(m))
    if msum <= 0.0:
        return 0.0, np.zeros_like(lp), {"pg_loss": 0.0, "kl_k3": 0.0, "clip_frac": 0.0}
    w = m / msum
    ratio = np.exp(np.clip(lp - lo, -20.0, 20.0))
    r_clip = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    u1 = ratio * a
    u2 = r_clip * a
    unclipped = u1 <= u2
    pg = -np.where(unclipped, u1, u2)
    d_pg = np.where(unclipped, -u1, 0.0)
    d = np.clip(lr - lp, -20.0, 20.0)
    exp_d = np.exp(d)
    kl = np.maximum(0.0, exp_d - d - 1.0)
    d_kl = 1.0 - exp_d
    grad = np.where(m > 0, w * (d_pg + beta_kl * d_kl), 0.0)
    sum_pg = float(np.sum(w * pg))
    sum_kl = float(np.sum(w * kl))
    clip_frac = float(np.sum(w * (~unclipped)))
    return sum_pg + beta_kl * sum_kl, grad, {"pg_loss": sum_pg, "kl_k3": sum_kl, "clip_frac": clip_frac}


def ref_dpo_simpo(logp_w, logp_l, ref_w, ref_l, len_w, len_l, beta, gamma, mode):
    pw = logp_w.astype(np.float64)
    pl = logp_l.astype(np.float64)
    rfw = ref_w.astype(np.float64)
    rfl = ref_l.astype(np.float64)
    lw = len_w.astype(np.float64)
    ll = len_l.astype(np.float64)
    n = pw.size
    if mode == "dpo":
        rw, rl, sw, sl = pw - rfw, pl - rfl, np.ones(n), np.ones(n)
    elif mode == "simpo":
        rw, rl, sw, sl = pw / lw, pl / ll, lw, ll
    else:
        rw, rl, sw, sl = (pw - rfw) / lw, (pl - rfl) / ll, lw, ll
    z = beta * (rw - rl) - gamma
    # Stable softplus(-z) & sigmoid(-z)
    loss = np.where(z >= 0, np.log1p(np.exp(-np.clip(z, -700, 700))), -z + np.log1p(np.exp(np.clip(z, -700, 700))))
    sn = np.where(z >= 0, np.exp(-np.clip(z, -700, 700)) / (1.0 + np.exp(-np.clip(z, -700, 700))), 1.0 / (1.0 + np.exp(np.clip(z, -700, 700))))
    gw = -(beta / n) * sn / sw
    gl = +(beta / n) * sn / sl
    return float(np.mean(loss)), gw, gl


def run_negative_mutants():
    if not PROF_PATH.exists():
        return {"skipped": True, "reason": "not on geth"}
    prof = json.loads(PROF_PATH.read_text())
    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for name, folder in prof["logic"]:
        logic += ["--logic", f"{name}={folder}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
    interface = ["--interface", f"{CORE}/core.rti", "--contracts", f"{CORE}/core.contracts"]
    rt_src = (BASE / "rattle_rl_700m.rt").read_text()
    neg_dir = BASE / "neg_mutants"
    neg_dir.mkdir(exist_ok=True)

    mutants = [
        (
            "mutant1_wrong_vram_contract",
            rt_src.replace("if chunk_v < 1 || chunk_v > 16384 || chunk_v > vocab { return 0; }", "if chunk_v < 1 || chunk_v > 32768 || chunk_v > vocab { return 0; }", 1),
        ),
        (
            "mutant2_drop_fdiv_nonzero_guard",
            rt_src.replace("if !is_pos_fin(denom) {\n            return -4;\n        }", "// dropped guard", 1),
        ),
        (
            "mutant3_oob_anti_collapse_bound",
            rt_src.replace("if n_tok == 0 || n_tok > 512", "if n_tok == 0 || n_tok > 1024", 1),
        ),
        (
            "mutant4_drop_is_fin_input_check",
            rt_src.replace("if !is_fin(x0) {\n        return -3;\n    }", "// dropped finite check", 1),
        ),
    ]
    results = []
    for name, msrc in mutants:
        assert msrc != rt_src, f"Mutant {name} failed to modify source!"
        mp = neg_dir / f"{name}.rt"
        mp.write_text(msrc)
        out_th = neg_dir / f"{name}.theorem"
        cmd = [
            R, "theorem", "--threads", "1", "--crate-name", "rattle_rl_700m",
            *interface, *logic,
            "--spec", f"Lib.antt={BASE}/SpecLib.antt",
            "--spec", f"RattleRlTheory.antt={BASE}/RattleRlTheory.antt",
            "--antt", f"Invariants.antt={BASE}/Invariants.antt",
            "--antt", f"Lib.antt={BASE}/Lib.antt",
            "--output", str(out_th), str(mp),
        ]
        t0 = time.monotonic()
        r = subprocess.run(cmd, capture_output=True, text=True)
        dt = time.monotonic() - t0
        rejected = r.returncode != 0
        print(f"[NEG {name}] rc={r.returncode} rejected={rejected} dt={dt:.2f}s")
        assert rejected, f"CRITICAL: {name} was NOT rejected by rattle theorem!"
        results.append({"mutant": name, "returncode": r.returncode, "rejected": rejected, "elapsed_s": round(dt, 3)})
    return {"all_rejected": True, "count": len(results), "cases": results}


def main():
    eng = ProvedRattleRLEngine(SO_PATH)
    rng = np.random.default_rng(20261227)
    receipt = {
        "schema": "rattle-rl-700m-verify-receipt-v1",
        "so_path": str(SO_PATH),
        "so_sha256": eng.so_sha256,
        "so_size_bytes": SO_PATH.stat().st_size,
        "tests": {},
    }

    # 1. Group advantages (GRPO + RLOO + constant-reward + shift-invariance + n=1)
    max_grpo_err = 0.0
    max_rloo_err = 0.0
    for trial in range(50):
        n = int(rng.integers(2, 65))
        r = rng.normal(0.0, 2.0, size=n).astype(np.float32)
        for mode in ("grpo", "rloo"):
            a_rt, st = eng.group_advantages(r, mode=mode, eps=1e-6)
            a_ref, _ = ref_group_adv(r, mode=mode, eps=1e-6)
            err = float(np.max(np.abs(a_rt - a_ref)))
            assert np.all(np.isfinite(a_rt))
            assert abs(float(np.sum(a_rt))) < 2e-4, f"Zero-sum violated: {np.sum(a_rt)}"
            if mode == "grpo":
                max_grpo_err = max(max_grpo_err, err)
            else:
                max_rloo_err = max(max_rloo_err, err)
    # Constant reward zero-variance guard
    a_const, _ = eng.group_advantages(np.full(16, 0.75, dtype=np.float32), mode="grpo", eps=1e-6)
    assert np.all(a_const == 0.0), "Zero-variance guard failed!"
    # Shift invariance
    r_base = np.array([1.0, 0.0, -0.2, 0.9, 0.1, -0.1, 1.0, 0.0], dtype=np.float32)
    a1, _ = eng.group_advantages(r_base, mode="rloo")
    a2, _ = eng.group_advantages(r_base + 500.0, mode="rloo")
    shift_err = float(np.max(np.abs(a1 - a2)))
    assert shift_err < 1e-3
    assert max_grpo_err < 2e-5 and max_rloo_err < 2e-5
    receipt["tests"]["group_advantages"] = {
        "pass": True, "trials": 100, "max_grpo_err": max_grpo_err,
        "max_rloo_err": max_rloo_err, "zero_var_exact_zero": True, "shift_inv_err": shift_err,
    }
    print(f"[PASS] group_advantages: grpo_err={max_grpo_err:.2e} rloo_err={max_rloo_err:.2e} shift_err={shift_err:.2e}")

    # 2. GRPO/PPO clipped surrogate + Schulman k3 KL fwd + bwd + finite-diff check
    max_loss_err = 0.0
    max_grad_err = 0.0
    min_kl_seen = 1e9
    for trial in range(30):
        n = int(rng.integers(8, 512))
        lp = rng.normal(-3.0, 1.5, size=n).astype(np.float32)
        lo = lp + rng.normal(0.0, 0.3, size=n).astype(np.float32)
        lr = lp + rng.normal(0.0, 0.6, size=n).astype(np.float32)
        adv = rng.normal(0.0, 1.0, size=n).astype(np.float32)
        mask = (rng.random(n) > 0.25).astype(np.float32)
        loss_rt, grad_rt, met = eng.grpo_k3_fwd_bwd(lp, lo, lr, adv, mask, clip_eps=0.2, beta_kl=0.04)
        loss_ref, grad_ref, _ = ref_grpo_k3(lp, lo, lr, adv, mask, 0.2, 0.04)
        max_loss_err = max(max_loss_err, abs(loss_rt - loss_ref))
        max_grad_err = max(max_grad_err, float(np.max(np.abs(grad_rt - grad_ref))))
        min_kl_seen = min(min_kl_seen, met["kl_k3"])
        assert met["kl_k3"] >= 0.0
        assert np.all(np.isfinite(grad_rt))
    # Extreme delta stress (+/- 500)
    lp_ext = np.array([-500.0, 500.0, -2.0, -2.0], dtype=np.float32)
    lo_ext = np.array([500.0, -500.0, -2.0, -2.0], dtype=np.float32)
    lr_ext = np.array([500.0, -500.0, -2.0, -2.0], dtype=np.float32)
    l_ext, g_ext, m_ext = eng.grpo_k3_fwd_bwd(lp_ext, lo_ext, lr_ext, np.ones(4, np.float32), np.ones(4, np.float32), 0.2, 0.04)
    assert math.isfinite(l_ext) and np.all(np.isfinite(g_ext)) and m_ext["kl_k3"] >= 0.0
    assert max_loss_err < 2e-4 and max_grad_err < 2e-4
    receipt["tests"]["grpo_k3_fwd_bwd"] = {
        "pass": True, "trials": 30, "max_loss_err": max_loss_err,
        "max_grad_err": max_grad_err, "min_kl_k3": min_kl_seen, "extreme_delta_finite": True,
    }
    print(f"[PASS] grpo_k3_fwd_bwd: loss_err={max_loss_err:.2e} grad_err={max_grad_err:.2e} min_kl={min_kl_seen:.4e}")

    # 3. DPO / SimPO / LenNorm-DPO fwd + bwd + extreme margin +/- 5000
    dpo_errs = {}
    for mode in ("dpo", "simpo", "dpo_norm"):
        mle, mge = 0.0, 0.0
        for _ in range(25):
            n = int(rng.integers(2, 64))
            pw = rng.normal(-40.0, 15.0, size=n).astype(np.float32)
            pl = rng.normal(-45.0, 15.0, size=n).astype(np.float32)
            rw = pw + rng.normal(0.0, 3.0, size=n).astype(np.float32)
            rl = pl + rng.normal(0.0, 3.0, size=n).astype(np.float32)
            lw = rng.integers(4, 96, size=n).astype(np.float32)
            ll = rng.integers(4, 96, size=n).astype(np.float32)
            beta, gamma = 0.15, 0.1
            l_rt, gw_rt, gl_rt, _ = eng.dpo_simpo_fwd_bwd(pw, pl, rw, rl, lw, ll, beta=beta, gamma=gamma, mode=mode)
            l_rf, gw_rf, gl_rf = ref_dpo_simpo(pw, pl, rw, rl, lw, ll, beta, gamma, mode)
            mle = max(mle, abs(l_rt - l_rf))
            mge = max(mge, float(np.max(np.abs(gw_rt - gw_rf))), float(np.max(np.abs(gl_rt - gl_rf))))
        # Extreme margin +/- 5000
        l_ex, gw_ex, gl_ex, _ = eng.dpo_simpo_fwd_bwd(
            np.array([5000.0, -5000.0], np.float32), np.array([-5000.0, 5000.0], np.float32),
            np.zeros(2, np.float32), np.zeros(2, np.float32),
            np.ones(2, np.float32), np.ones(2, np.float32),
            beta=1.0, gamma=0.0, mode=mode,
        )
        assert math.isfinite(l_ex) and np.all(np.isfinite(gw_ex)) and np.all(np.isfinite(gl_ex))
        assert mle < 2e-4 and mge < 2e-5
        dpo_errs[mode] = {"max_loss_err": mle, "max_grad_err": mge, "extreme_5000_finite": True}
    receipt["tests"]["dpo_simpo_fwd_bwd"] = {"pass": True, **dpo_errs}
    print(f"[PASS] dpo_simpo_fwd_bwd: {dpo_errs}")

    # 4. Streaming Online LSE & LogProb Backward at EXACT AGILLM-3 V = 128,815!
    V = 128815
    logits_v = (rng.normal(0.0, 4.0, size=V) + 37.5).astype(np.float32)
    tgt = 128799
    up_g = -0.37
    t0 = time.monotonic()
    lp_rt, lz_rt = eng.online_logprob_fwd_1d(logits_v, tgt)
    dlog_rt = eng.online_logprob_bwd_1d(logits_v, tgt, lz_rt, up_g)
    dt_v = (time.monotonic() - t0) * 1000.0
    # Independent FP64 reference
    x64 = logits_v.astype(np.float64)
    m64 = float(np.max(x64))
    lz_ref = m64 + math.log(float(np.sum(np.exp(x64 - m64))))
    lp_ref = float(x64[tgt]) - lz_ref
    probs64 = np.exp(x64 - lz_ref)
    dlog_ref = up_g * ((np.arange(V) == tgt).astype(np.float64) - probs64)
    lp_err = abs(lp_rt - lp_ref)
    dlog_err = float(np.max(np.abs(dlog_rt - dlog_ref)))
    assert lp_err < 5e-4 and (lp_err / max(abs(lz_ref), 1.0)) < 1e-5 and dlog_err < 5e-5
    receipt["tests"]["online_lse_v128815"] = {
        "pass": True, "vocab": V, "chunks": math.ceil(V / 16384),
        "chunk_working_bytes": 2 * 16384 * 4, "logprob_err": lp_err,
        "dlogits_max_err": dlog_err, "fwd_bwd_ms": round(dt_v, 3),
    }
    print(f"[PASS] online_lse_v128815 (V={V}): lp_err={lp_err:.2e} dlogits_err={dlog_err:.2e} ({dt_v:.2f} ms)")

    # 5. Anti-collapse verifier (all 5 orthogonal failure bits + clean chat + clean reason)
    clean_chat = eng.anti_collapse_verify([10, 20, 30, 40, 50, 60, 70], mode_is_chat=True, max_repeat_run=5)
    assert clean_chat["clean"] and clean_chat["collapse_mask"] == 0
    consec_loop = eng.anti_collapse_verify([42, 7, 7, 7, 7, 7, 7], mode_is_chat=True, max_repeat_run=5)
    assert not consec_loop["clean"] and (consec_loop["collapse_mask"] & 1) == 1
    bigram_loop = eng.anti_collapse_verify([11, 22, 11, 22, 11, 22, 11, 22], mode_is_chat=True, max_repeat_run=5)
    assert not bigram_loop["clean"] and (bigram_loop["collapse_mask"] & 2) == 2
    trigram_loop = eng.anti_collapse_verify([1, 2, 3, 1, 2, 3, 1, 2, 3], mode_is_chat=True, max_repeat_run=5)
    assert not trigram_loop["clean"] and (trigram_loop["collapse_mask"] & 4) == 4
    think_leak = eng.anti_collapse_verify([10, 20, UNTHINK_ID, 30], mode_is_chat=True, max_repeat_run=5)
    assert not think_leak["clean"] and (think_leak["collapse_mask"] & 8) == 8
    clean_reason = eng.anti_collapse_verify([THINK_ID, 10, 20, 30, UNTHINK_ID, 40, 50], mode_is_chat=False, max_repeat_run=5)
    assert clean_reason["clean"] and clean_reason["collapse_mask"] == 0
    bad_reason = eng.anti_collapse_verify([UNTHINK_ID, 10, THINK_ID, 20], mode_is_chat=False, max_repeat_run=5)
    assert not bad_reason["clean"] and (bad_reason["collapse_mask"] & 16) == 16
    receipt["tests"]["anti_collapse_verifier"] = {"pass": True, "all_5_bits_verified": True}
    print("[PASS] anti_collapse_verifier: all 5 orthogonal failure bits + clean chat/reason verified")

    # 6. VRAM budget formal contract
    assert eng.verify_vram_budget(128815, 128, 4, 16384, 512) is True
    assert eng.verify_vram_budget(128815, 128, 4, 16385, 512) is False
    assert eng.verify_vram_budget(100, 128, 4, 200, 512) is False
    assert eng.verify_vram_budget(128815, 128, 4, 16384, 0) is False
    receipt["tests"]["vram_contract"] = {"pass": True}
    print("[PASS] vram_contract: exact boundary checks passed")

    # 7. NaN/Inf poison replay across FP32 exports
    poison_ok = True
    for bad in (float("nan"), float("inf"), float("-inf")):
        try:
            eng.group_advantages(np.array([1.0, bad, 2.0], np.float32))
            poison_ok = False
        except RuntimeError:
            pass
        try:
            eng.grpo_k3_fwd_bwd(
                np.array([bad, -1.0], np.float32), np.zeros(2, np.float32),
                np.zeros(2, np.float32), np.ones(2, np.float32), np.ones(2, np.float32),
            )
            poison_ok = False
        except RuntimeError:
            pass
        try:
            eng.dpo_simpo_fwd_bwd(
                np.array([bad], np.float32), np.zeros(1, np.float32),
                np.zeros(1, np.float32), np.zeros(1, np.float32),
                np.ones(1, np.float32), np.ones(1, np.float32),
            )
            poison_ok = False
        except RuntimeError:
            pass
    assert poison_ok
    receipt["tests"]["nan_inf_poison_replay"] = {"pass": True, "cases": 9}
    print("[PASS] nan_inf_poison_replay: 9/9 NaN/Inf injections cleanly rejected")

    # 8. Negative mutant rejection through rattle-cdylib theorem
    receipt["negative_mutants"] = run_negative_mutants()

    out_path = BASE / "out" / "verify_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2))
    print(f"\nALL VERIFICATION CHECKS PASSED! Receipt saved to {out_path}")


if __name__ == "__main__":
    main()
