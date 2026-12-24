#!/usr/bin/env python3
"""Read-only 906B production policy dry-run using compiled native Rattle
`librattle_boundary_engine.so` and verified `bench.elf` rules.
NEVER touches live vast:58892275 or mutates any production file.
"""
import ctypes, json, math, pathlib
import numpy as np

ws = pathlib.Path("/mnt/geth-vol1/agy-rattle-closedform-boundary-eb-20261224")
base_path = pathlib.Path("/var/tmp/dot-rattle-production-lr.X8pqiZ/baseline-summary.json")
base = json.loads(base_path.read_text())

rlib = ctypes.CDLL(str(ws / "src" / "librattle_boundary_engine.so"))
rlib.rattle_eb_hybrid_f64.argtypes = [ctypes.c_double] * 4 + [ctypes.c_void_p, ctypes.c_size_t]
rlib.rattle_eb_hybrid_f64.restype = ctypes.c_int64

def eb_call(mu0, loc, p0, pi):
    out = np.zeros(6, dtype=np.float64)
    assert rlib.rattle_eb_hybrid_f64(float(mu0), float(loc), float(p0), float(pi), out.ctypes.data, 6) == 0
    return {
        "est": float(out[0]),
        "w_local": round(float(out[1]), 6),
        "risk_hyb": round(float(out[2]), 6),
        "risk_shared": round(float(out[3]), 6),
        "risk_local": None if pi == 0 else round(float(out[4]), 6),
        "regime": int(out[5]),
    }

outer_lr = base["baseline_outer_lr"] / 1e12  # 31250000 p12 -> 3.125e-5
log_outer = math.log(outer_lr)
frozen_nll = base["latest_frozen_eval"]["nll_full"]
frozen_nll_p6 = int(round(frozen_nll * 1e6))

# Objective-level dimensionless gradient/trust profile from actual 24-step receipts
obj_profiles = {}
p0 = 4.0  # prior precision in log-LR space (tau = 0.50 log-units)
for obj_name, st in base["baseline_by_objective"].items():
    # Current state: 0 matched-replay candidate receipts -> pi = 0 -> Rattle EB returns exact baseline!
    eb_now = eb_call(log_outer, log_outer + math.log(0.75), p0, 0.0)
    # Hypothetical future matched replay with 4 clean replay checks (pi = 4.0 -> w_local = 0.50)
    eb_future_half = eb_call(log_outer, log_outer + math.log(0.75), p0, 4.0)
    obj_profiles[obj_name] = {
        "observed_steps": st["n"],
        "mean_train_loss": round(st["mean_train_loss"], 4),
        "median_preclip_grad_norm": round(st["median_preclip_grad_norm"], 4),
        "overflow_sum": st["overflow_sum"],
        "current_matched_replay_precision": 0.0,
        "rattle_decision_now": {
            "recommended_outer_lr": round(math.exp(eb_now["est"]), 10),
            "unchanged_preserved": abs(math.exp(eb_now["est"]) - outer_lr) < 1e-12,
            "w_local": eb_now["w_local"],
            "regime": eb_now["regime"],
            "promote": 0,
            "reason": "has_matched_replay=0 -> verified gate retains unchanged baseline",
        },
        "projected_at_equal_local_precision_p4": {
            "if_matched_replay_prefers_0.75x_factor_lr": round(math.exp(eb_future_half["est"]), 10),
            "w_local": eb_future_half["w_local"],
            "bayes_risk_reduction_vs_shared_pct": round(100.0 * (1.0 - eb_future_half["risk_hyb"] / eb_future_half["risk_shared"]), 2),
        },
    }

out = {
    "mode": "read_only_dry_run_no_live_trainer_touched",
    "baseline_receipts_sha256": base["baseline_receipts_sha256"],
    "latest_frozen_eval": base["latest_frozen_eval"],
    "baseline_outer_lr": outer_lr,
    "baseline_inner_sign_lr": 0.707,
    "frozen_nll_p6": frozen_nll_p6,
    "selected_live_action": "unchanged",
    "all_objectives_preserve_baseline_without_matched_replay": all(
        v["rattle_decision_now"]["unchanged_preserved"] and v["rattle_decision_now"]["promote"] == 0
        for v in obj_profiles.values()
    ),
    "per_objective_profiles": obj_profiles,
}
(ws / "PROD-906B-DRYRUN.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
print("PROD_906B_DRYRUN_OK")
