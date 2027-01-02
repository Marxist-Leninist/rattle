#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Study A: Independent Rattle-Certified Audit on Real AGILLM-3 700M Step-30,100
719x1024 Activation Replay (read-only on /tmp/scagi-precision-30100-4f2b/replay.npz)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
import numpy as np

BASE = Path("/mnt/geth-vol1/agy-rattle-weight-algebra-20270102")
sys.path.insert(0, str(BASE))
from rattle_weight_algebra import (
    RattleWeightAlgebraLib,
    alphaedit_nullspace_solve,
    canonical_sha256,
    exact_mcnemar_pvalue,
    w8a16_scale_locked_project,
)

REPLAY = Path("/tmp/scagi-precision-30100-4f2b/replay.npz")


def main() -> None:
    lib = RattleWeightAlgebraLib()
    replay_sha = hashlib.sha256(REPLAY.read_bytes()).hexdigest()
    z = np.load(REPLAY)
    X = z["states"].astype(np.float64)      # (719, 1024)
    gap = z["gap"].astype(np.float64)       # (719,) max_competitor - baseline_paris_score
    fit = z["fit"]
    anchors = z["anchors"]
    targets = z["targets"]
    dev = z["dev"]
    control = z["control"]
    blind = z["blind"]
    unrelated = z["unrelated"]
    others = z["others"]
    peer_delta = z["delta"].astype(np.float64)
    peer_qdelta = z["quantized_delta"].astype(np.float64)

    # Note: gap > 0 means baseline WRONG (competitor beat Paris); adding delta increases Paris logit by X @ delta.
    # So post-edit Paris margin vs best competitor is: margin(i) = (X[i] @ delta) - gap[i].
    # Baseline passes iff -gap[i] > 0 (i.e. gap[i] < 0).
    base_margin = -gap

    # 1. Re-solve AlphaEdit nullspace projection independently (matching target gain relu(gap[fit] + 3.5))
    # Here W_rows = 0 (1 x 1024 delta row), V_target = relu(gap[fit] + 3.5)
    desired_shift = np.maximum(0.0, gap[fit] + 3.5)[:, None]
    dW_ae, Q_anc, diag_ae = alphaedit_nullspace_solve(
        W_rows=np.zeros((1, X.shape[1]), dtype=np.float64),
        K_target=X[fit],
        V_target=desired_shift,
        K_preserve=X[anchors],
        ridge=100.0,
        svd_tol=1e-7,
    )
    delta_ae = dW_ae[0]

    # 2. Naive unconstrained ridge (NO nullspace projection!) for controlled ablation
    G_un = X[fit] @ X[fit].T + 100.0 * np.eye(len(fit))
    delta_naive = (np.linalg.solve(G_un, desired_shift).T @ X[fit])[0]

    # 3. Matched-norm random negative control (5 seeds, exact same L2 norm as delta_ae)
    norm_ae = float(np.linalg.norm(delta_ae))
    rng = np.random.default_rng(20270102)
    rand_deltas = []
    for _ in range(5):
        v = rng.normal(0.0, 1.0, size=X.shape[1])
        v = v * (norm_ae / np.linalg.norm(v))
        rand_deltas.append(v)

    # 4. Synthetic realistic Paris row (matching typical lm_head row RMS ~0.04, max ~0.25)
    #    to test W8A16 Scale-Locked INT8 Lattice Projection vs Unlocked W8A16!
    w_row_ref = rng.normal(0.0, 0.04, size=X.shape[1])
    w_row_ref[0] = 0.25  # anchor max_abs
    # Scale-locked INT8 lattice projection of delta_ae
    q_proj = w8a16_scale_locked_project(
        lib, w_row_ref, delta_ae, x_target=X[targets[0]], min_margin=0.25, max_sparse_edits=256
    )
    delta_w8_locked_256 = q_proj["deq_locked_row"] - (
        np.clip(np.rint(w_row_ref / q_proj["scale_before"]), -127, 127) * q_proj["scale_before"]
    )
    q_proj_full = w8a16_scale_locked_project(
        lib, w_row_ref, delta_ae, x_target=X[targets[0]], min_margin=0.25, max_sparse_edits=1024
    )
    delta_w8_locked_full = q_proj_full["deq_locked_row"] - (
        np.clip(np.rint(w_row_ref / q_proj_full["scale_before"]), -127, 127) * q_proj_full["scale_before"]
    )

    def eval_delta(name: str, d: np.ndarray) -> dict:
        shift = X @ d
        post_m = base_margin + shift
        eval_t = np.concatenate([targets, dev, blind])  # 19 held-out target/paraphrase/blind cases
        # Check which ones are held-out targets vs controls
        def stats(idxs):
            bm = base_margin[idxs]
            pm = post_m[idxs]
            s = shift[idxs]
            return {
                "n": int(len(idxs)),
                "base_pass": int(np.sum(bm > 0)),
                "post_pass": int(np.sum(pm > 0)),
                "min_post_margin": float(np.min(pm)),
                "mean_shift": float(np.mean(s)),
                "max_abs_shift": float(np.max(np.abs(s))),
                "regressions": int(np.sum((bm > 0) & (pm <= 0))),
            }
        # Held-out target groups: targets (5) + dev (5) + blind (9)
        t_all = np.concatenate([targets, dev, blind])
        b_disc = int(np.sum((base_margin[t_all] <= 0) & (post_m[t_all] > 0)))
        c_disc = int(np.sum((base_margin[t_all] > 0) & (post_m[t_all] <= 0)))
        k_pass = int(np.sum(post_m[t_all] > 0))
        n_tot = int(len(t_all))
        wil = lib.wilson_lcb_bps(k_pass, n_tot)
        return {
            "arm": name,
            "l2_norm": float(np.linalg.norm(d)),
            "fit": stats(fit),
            "targets": stats(targets),
            "dev": stats(dev),
            "blind": stats(blind),
            "anchors": stats(anchors),
            "control": stats(control),
            "unrelated": stats(unrelated),
            "others": stats(others),
            "heldout_target_19_pass": k_pass,
            "heldout_target_19_wilson95_lcb": wil["lcb"],
            "mcnemar_b_0to1": b_disc,
            "mcnemar_c_1to0": c_disc,
            "mcnemar_exact_p": exact_mcnemar_pvalue(b_disc, c_disc),
        }

    arms = [
        eval_delta("baseline_sham", np.zeros(X.shape[1])),
        eval_delta("naive_unconstrained_ridge", delta_naive),
        eval_delta("alphaedit_nullspace_fp32", delta_ae),
        eval_delta("peer_codex_delta_fp32", peer_delta),
        eval_delta("peer_codex_quantized_delta", peer_qdelta),
        eval_delta("alphaedit_w8a16_scale_locked_full1024", delta_w8_locked_full),
        eval_delta("alphaedit_w8a16_scale_locked_top256", delta_w8_locked_256),
    ]
    rand_evals = [eval_delta(f"matched_norm_random_s{i}", rd) for i, rd in enumerate(rand_deltas)]

    # Exact parity check against peer_delta
    max_diff_peer = float(np.max(np.abs(delta_ae - peer_delta)))
    cos_peer = float(np.dot(delta_ae, peer_delta) / (np.linalg.norm(delta_ae) * np.linalg.norm(peer_delta)))

    # Rattle Nullspace Leak Certificate on first 256 anchor basis vectors
    nb = min(256, Q_anc.shape[0])
    basis_dots = [float(v) for v in (delta_ae @ Q_anc[:nb].T)]
    coeff_l1 = float(np.max(np.sum(np.abs(X[anchors] @ Q_anc[:nb].T), axis=1)))
    nl_cert = lib.nullspace_leak_certificate(basis_dots, coeff_l1=coeff_l1, max_leak=1e-3)

    # Rattle Master 9-axis gate check (note: Study A is single-checkpoint n_ckpts=1, so min_ckpts=2 MUST flag bit 0!)
    ae_arm = arms[2]
    sham_arm = arms[0]
    rand_mean_bps = int(round(10000 * np.mean([r["heldout_target_19_pass"] / 19.0 for r in rand_evals])))
    ae_acc_bps = int(round(10000 * ae_arm["heldout_target_19_pass"] / 19.0))
    sham_acc_bps = int(round(10000 * sham_arm["heldout_target_19_pass"] / 19.0))
    wil_ae = lib.wilson_lcb_bps(ae_arm["heldout_target_19_pass"], 19)
    ctrl_regs = ae_arm["control"]["post_pass"] + ae_arm["anchors"]["post_pass"] + ae_arm["unrelated"]["post_pass"]

    gate_single_ckpt = lib.repro_hard_gate(
        n_checkpoints=1, min_checkpoints=2,
        wilson_lcb_bps=wil_ae["lcb_bps"], min_wilson_lcb_bps=7000,
        control_regressions=ctrl_regs,
        edited_acc_bps=ae_acc_bps, sham_acc_bps=sham_acc_bps, min_sham_sep_bps=2000,
        rand_edit_acc_bps=rand_mean_bps, min_rand_sep_bps=2000,
        w8a16_certified=q_proj["rattle_scale_lock"]["scale_locked"],
        depth_consistent=True,
        rollback_exact=q_proj["rollback_exact"],
        nullspace_certified=nl_cert["nullspace_certified"],
    )

    out = {
        "study": "Study A: Real AGILLM-3 700M Step-30,100 719x1024 Replay Independent Audit",
        "replay_sha256": replay_sha,
        "rattle_so_sha256": lib.so_sha256,
        "independent_recompute_vs_peer_delta": {
            "max_abs_diff": max_diff_peer,
            "cosine_similarity": cos_peer,
        },
        "alphaedit_diagnostics": diag_ae,
        "rattle_nullspace_certificate": nl_cert,
        "rattle_w8a16_scale_lock_demo": {
            "top256_scale_locked": q_proj["rattle_scale_lock"]["scale_locked"],
            "top256_rollback_exact": q_proj["rollback_exact"],
            "top256_n_lattice_edits": q_proj["n_lattice_edits"],
            "top256_locked_untouched_max_drift": q_proj["locked_untouched_max_drift"],
            "top256_unlocked_scale_rc": q_proj["rattle_unlocked_scale_check"]["rc"],
            "top256_unlocked_untouched_max_drift": q_proj["unlocked_untouched_max_drift"],
            "top256_unlocked_untouched_changed_cols": q_proj["unlocked_untouched_changed_cols"],
            "full1024_scale_locked": q_proj_full["rattle_scale_lock"]["scale_locked"],
            "full1024_rollback_exact": q_proj_full["rollback_exact"],
            "full1024_n_lattice_edits": q_proj_full["n_lattice_edits"],
        },
        "arms": arms,
        "matched_norm_random_mean_19_pass": float(np.mean([r["heldout_target_19_pass"] for r in rand_evals])),
        "rattle_gate_single_ckpt_honest_check": gate_single_ckpt,
    }
    (BASE / "out" / "study_a_replay_30100.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
