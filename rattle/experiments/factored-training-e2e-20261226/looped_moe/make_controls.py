"""Generate an executable mechanism matrix, not a complete training recipe."""
from itertools import product
import json
from pathlib import Path


def controls():
    common = {
        "window_size": None, "global_period": 4, "global_offset": 3,
        "beta": 0.0, "use_delta": True, "detach_previous": False,
        "delta_reference": "same_block_input_previous_pass", "first_delta": "zero",
        "delta_weight_init": "zero", "mix_placement": "before_each_repeated_core_pass",
        "first_pass_mix": "identity_skipped", "mask_pattern": "reset_per_core_pass",
        "router_bias": False, "topk_weights": "softmax_over_selected_logits",
        "initial_state_weights": "identical_across_matched_arms",
        "norm_placement": "caller_supplied_identical_across_arms",
        "checkpoint_compatibility": "no_live_checkpoint_modified",
    }
    arms = []
    for window, beta, delta in product((False, True), (0.0, 0.25), (False, True)):
        name = f"{'WIN' if window else 'FULL'}_{'DELTA' if delta else 'STATE'}_BETA{int(beta*100)}"
        arms.append({"name": name, "mechanisms": dict(common, window_size=1024 if window else None,
                                                       beta=beta, use_delta=delta)})
    edges = []
    for i, left in enumerate(arms):
        for right in arms[i + 1:]:
            changed = [k for k in common if left["mechanisms"][k] != right["mechanisms"][k]]
            if len(changed) == 1:
                edges.append({"left": left["name"], "right": right["name"], "changed": changed[0]})
    return {
        "schema": "isolated_loop_mechanisms_v1",
        "status": "mechanisms_testable_training_recipe_incomplete",
        "scope": "Original explicit local controls inspired by the reported mechanisms; not exact Hux replication",
        "arms": arms, "one_factor_pairs": edges,
        "profiles": {"F1": [1], "F2": [2], "F4": [4], "D2": [2, 2], "D4": [2, 2, 2, 2]},
        "unknown_profiles": ["M1", "M2", "M3", "M4"],
        "local_test_seeds": [417, 991, 20261226],
        "paired_training_contract": {
            "seeds": "choose and record before any training; use paired seeds across arms",
            "same": ["data revisions", "document order", "tokenizer revision", "context length",
                     "global batch tokens", "optimizer and LR schedule", "precision", "hardware",
                     "non-router parameters", "state router W initialization", "evaluation documents",
                     "evaluation expert schedules", "checkpoint selection rule"],
            "delta_parameter_difference": "D adds hidden_size*routed_experts parameters per shared block",
            "parameter_matched_quality_claim": False,
            "budgets": ["equal training tokens", "equal end-to-end allocated-device time"],
            "budget_results_may_not_be_collapsed": True,
            "speed_clock": "include attention backend, dispatch, data, forward, backward and optimizer costs",
            "quality_metric": "predeclare held-out BPB aggregation; retain per-document and per-seed values",
            "production_adoption": "requires complete recipe, finite-gradient checks and long matched trials",
        },
        "missing_training_fields": ["dataset manifests", "tokenizer revision", "context length",
            "attention heads", "KV heads", "expert width", "shared-expert scaling", "all normalization details",
            "baseline beta", "router auxiliary losses", "optimizer", "learning-rate schedule", "batch size",
            "initialization", "precision", "training hardware", "author seeds", "M1-M4 schedules",
            "per-profile aggregation weights", "raw per-seed curves and checkpoints"],
    }


if __name__ == "__main__":
    Path(__file__).with_name("matched_controls.json").write_text(json.dumps(controls(), indent=2) + "\n")
