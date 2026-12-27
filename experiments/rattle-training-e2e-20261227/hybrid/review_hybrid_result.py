#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only review of the frozen 192/512-step hybrid reports.

Standard library only; never imports the harness, PyTorch, or CUDA. Exit 0 means
the recorded experiment is internally consistent. A valid failed experiment
still exits 0 and retains a null qualified index. Exit 1 means review failure.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import math
import statistics
from pathlib import Path

ARMS = ("pytorch", "hybrid", "shuffled_control")
TRUE_ARMS = ARMS[:2]
ORIGINAL_SOURCE = "316f50afb590641c5090846765573a58d86e7e266eef631cb74bbb965a777da5"
ORIGINAL_REPORT = "df64255c67b8586da50748dc7ccc3c28e0caa65ecdca1c32d4b3ff4def9b43a8"
PARAMETERS = {
    "embed.weight", "embed.bias", "pre_norm.weight", "pre_norm.bias", "qkv.weight",
    "projection.weight", "projection.bias", "ff_norm.weight", "ff_norm.bias",
    "feedforward.0.weight", "feedforward.0.bias", "feedforward.2.weight",
    "feedforward.2.bias", "final_norm.weight", "final_norm.bias", "classifier.weight",
    "classifier.bias",
}
DATA_HASHES = ("train_inputs", "train_labels", "heldout_inputs", "heldout_labels",
               "shuffled_train_labels", "initial_state")
SCOPES = [
    "Recomputes statistics, curves, learning predicates, sample coverage, and the gated index from recorded JSON samples.",
    "Initial tensor comparisons are checked against recorded finite flags, tolerances, and maximum errors. Raw tensors are absent; hashes and summaries are evidence, not independently re-executed arithmetic.",
    "A maximum absolute error within absolute tolerance suffices for allclose regardless of relative tolerance. Otherwise the pointwise allclose flag is explicitly retained as recorded evidence.",
    "Checks frozen source/protocol hashes and the extension's CPU receipt linking its physical 512-step schedule hash to the original 192-step prefix hash. Does not regenerate tensors or schedules.",
    "No GPU execution, checkpoint deserialization, machine-code proof, or independent-run uncertainty estimate. Final parameter/gradient differences remain diagnostics as declared.",
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    def bad_constant(value):
        raise ValueError(f"Nonstandard JSON constant: {value}")
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs, parse_constant=bad_constant)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def json_safe(value):
    """Keep malformed-input failure receipts serializable without hiding values."""
    if isinstance(value, float) and not math.isfinite(value):
        return "nonfinite:" + repr(value)
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


class Audit:
    def __init__(self):
        self.checks, self.failures = 0, []
        self.comparison_evidence = {"absolute_bound_sufficient": 0, "recorded_pointwise_flag_needed": 0}
    def check(self, condition, location, detail=""):
        self.checks += 1
        if not condition:
            self.failures.append({"location": location, "detail": detail or "Mismatch or missing evidence"})
        return bool(condition)
    def equal(self, actual, expected, location):
        return self.check(actual == expected, location, f"recorded={actual!r}; recomputed={expected!r}")
    def number(self, actual, expected, location):
        ok = finite(actual) and finite(expected) and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
        return self.check(ok, location, f"recorded={actual!r}; recomputed={expected!r}")


def timing(values):
    if not values or not all(finite(x) and x > 0 for x in values):
        raise ValueError("Timing samples must be nonempty, positive, finite numbers")
    ordered = sorted(values)
    median = statistics.median(ordered)
    mad = statistics.median(abs(value - median) for value in ordered)
    return {"count": len(ordered), "median_ms": median, "mean_ms": statistics.mean(ordered),
            "mad_ms": mad, "relative_mad": mad / median, "min_ms": ordered[0],
            "max_ms": ordered[-1], "p95_ms_nearest_rank": ordered[math.ceil(.95 * len(ordered)) - 1],
            "max_over_median": ordered[-1] / median}


def compare_numbers(audit, recorded, expected, location):
    audit.equal(set(recorded), set(expected), location + ".keys")
    for key, value in expected.items():
        (audit.equal if key == "count" else audit.number)(recorded.get(key), value, location + "." + key)


def tensor_comparison(audit, record, atol, rtol, location):
    audit.number(record["atol"], atol, location + ".atol")
    audit.number(record["rtol"], rtol, location + ".rtol")
    audit.check(type(record["passed"]) is bool and type(record["finite"]) is bool, location + ".boolean_flags")
    error, norm = record["max_absolute_difference"], record["reference_l2"]
    for key in ("max_absolute_difference", "relative_l2_difference", "reference_l2"):
        audit.check(finite(record[key]) and record[key] >= 0, location + "." + key)
    if record["finite"] and finite(error) and error <= atol:
        audit.comparison_evidence["absolute_bound_sufficient"] += 1
        audit.equal(record["passed"], True, location + ".absolute_error_implies_pass")
        return True
    if not record["finite"] or (finite(error) and finite(norm) and error > atol + rtol * norm):
        audit.equal(record["passed"], False, location + ".bounds_imply_failure")
        return False
    audit.comparison_evidence["recorded_pointwise_flag_needed"] += 1
    return record["passed"] and record["finite"]


def parity(audit, record, t, location):
    results = [tensor_comparison(audit, record["logits"], t["logits_atol"], t["logits_rtol"], location + ".logits"),
               tensor_comparison(audit, record["input_gradient"], t["gradient_atol"], t["gradient_rtol"], location + ".input_gradient")]
    for group, prefix in (("parameter_gradients", "gradient"), ("one_step_parameters", "one_step_parameter")):
        audit.equal(set(record[group]), PARAMETERS, location + "." + group + ".coverage")
        for name, value in record[group].items():
            results.append(tensor_comparison(audit, value, t[prefix + "_atol"], t[prefix + "_rtol"], location + "." + group + "." + name))
    audit.check(finite(record["loss_absolute_difference"]) and record["loss_absolute_difference"] >= 0, location + ".loss_difference_finite")
    results.append(finite(record["loss_absolute_difference"]) and record["loss_absolute_difference"] <= t["loss_abs"])
    for group in ("finite_before_step", "qk_gradient_norms"):
        audit.equal(set(record[group]), set(TRUE_ARMS), location + "." + group + ".coverage")
    for arm in TRUE_ARMS:
        flags = record["finite_before_step"][arm]
        audit.equal(set(flags), {"parameters", "gradients"}, location + ".finite_before_step." + arm)
        audit.check(all(type(v) is bool for v in flags.values()), location + ".finite_flag_types." + arm)
        results.extend(flags.values())
        norms = record["qk_gradient_norms"][arm]
        audit.equal(set(norms), {"q", "k"}, location + ".qk_norm_coverage." + arm)
        results.extend(finite(v) and v > t["q_and_k_gradient_norm_min_exclusive"] for v in norms.values())
    passed = all(results)
    audit.equal(record["passed"], passed, location + ".passed")
    return passed


def stream_gate(audit, record, t):
    cases = record["cases"]
    audit.equal([(x["rows"], x["columns"]) for x in cases], [(17, n) for n in (1, 31, 32, 33, 63, 64, 65, 128)], "stream.coverage")
    results = []
    for row in cases:
        loc = f"stream.N{row['columns']}"
        fwd = tensor_comparison(audit, row["forward"], t["logits_atol"], t["logits_rtol"], loc + ".forward")
        bwd = tensor_comparison(audit, row["backward"], t["gradient_atol"], t["gradient_rtol"], loc + ".backward")
        audit.equal(row["nondefault_stream"], True, loc + ".nondefault_stream")
        result = fwd and bwd and row["nondefault_stream"]
        audit.equal(row["passed"], result, loc + ".passed")
        results.append(result)
    passed = all(results) and len(cases) == 8
    audit.equal(record["passed"], passed, "stream.passed")
    return passed


def key(row):
    return tuple(row["case"][k] for k in ("batch", "sequence", "width", "heads")) + (row["seed"],)


def audit_sources(audit, report, source_dir, report_path):
    extended = report["protocol"]["steps"] == 512
    name = "train_attention_hybrid_extended.py" if extended else "train_attention_hybrid.py"
    protocol_path = source_dir / ("extended_declared_protocol.json" if extended else "declared_protocol.json")
    audit.equal(report["protocol"], load_json(protocol_path), "protocol.frozen_declaration")
    audit.equal(sha256(source_dir / "train_attention_hybrid.py"), ORIGINAL_SOURCE, "source.original_pin")
    audit.equal(set(report["source_sha256"]), {name, "rattle_softmax_autograd.py"}, "source.coverage")
    for name, digest in report["source_sha256"].items():
        if Path(name).name != name:
            raise ValueError("Source filename must not contain a path")
        audit.equal(sha256(source_dir / name), digest, "source." + name)
    frozen = load_json(source_dir / "frozen_source_manifest.json")
    for name in ("train_attention_hybrid.py", "rattle_softmax_autograd.py", "declared_protocol.json"):
        audit.equal(sha256(source_dir / name), frozen["files"][name]["sha256"], "frozen_manifest." + name)
    if extended:
        manifest = load_json(source_dir / "extended_static_receipt.json")
        for name, digest in manifest["source_sha256"].items():
            if Path(name).name != name:
                raise ValueError("Manifest filename must not contain a path")
            audit.equal(sha256(source_dir / name), digest, "extension_manifest." + name)
        functions = {}
        for name in ("train_attention_hybrid.py", "train_attention_hybrid_extended.py"):
            functions[name] = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse((source_dir / name).read_text()).body if isinstance(n, ast.FunctionDef)}
        for name in manifest["unchanged_function_ast"]:
            audit.equal(functions["train_attention_hybrid.py"][name], functions["train_attention_hybrid_extended.py"][name], "extension_function." + name)
    before_path = report_path.with_name("protocol_before_execution.json")
    before = load_json(before_path)
    audit.equal(before["protocol"], report["protocol"], "preregistration.protocol")
    audit.equal(before["source_sha256"], report["source_sha256"], "preregistration.sources")
    return {"report_sha256": sha256(report_path), "protocol_sha256": sha256(protocol_path),
            "preregistration_sha256": sha256(before_path), "source_sha256": report["source_sha256"]}


def review_run(audit, row, protocol, ordinal):
    case, seed = row["case"], row["seed"]
    tag = f"S{case['sequence']}.seed{seed}"
    steps, warmup, block = (protocol[k] for k in ("steps", "timing_warmup_steps", "alternating_arm_block_steps"))
    t = protocol["thresholds"]
    audit.equal(row["dataset_seed"], seed * 1000 + case["sequence"], tag + ".dataset_seed")
    audit.equal(row["parameter_count"], 8996, tag + ".parameter_count")
    audit.equal(set(row["hashes"]), set(DATA_HASHES) | {"batch_indices"}, tag + ".hash_coverage")
    audit.check(all(valid_hash(v) for v in row["hashes"].values()), tag + ".hash_format")
    audit.equal(set(row["arms"]), set(ARMS), tag + ".arms")
    for group, count in (("train_label_counts", protocol["train_examples"]), ("heldout_label_counts", protocol["heldout_examples"])):
        audit.equal(row[group], [count // protocol["classes"]] * protocol["classes"], tag + "." + group)
    orders = []
    for n, first in enumerate(range(1, steps + 1, block)):
        order = list(TRUE_ARMS if (n + ordinal) % 2 == 0 else reversed(TRUE_ARMS)) + ["shuffled_control"]
        orders.append({"first_step": first, "last_step": min(first + block - 1, steps), "order": order})
    audit.equal(row["block_orders"], orders, tag + ".block_orders")
    initial_parity = parity(audit, row["parity"], t, tag + ".parity")
    summaries, learning = {}, {}
    arms = row["arms"]
    for name in ARMS:
        arm, loc = arms[name], tag + "." + name
        raw, held = arm["raw_steps"], arm["heldout"]
        audit.equal([s["step"] for s in raw], list(range(1, steps + 1)), loc + ".steps")
        audit.equal([s["step"] for s in held], protocol["heldout_checkpoints"], loc + ".heldout_steps")
        audit.equal([s["step"] for s in arm["finite_checks"]], list(range(block, steps + 1, block)), loc + ".finite_check_steps")
        for sample in raw:
            audit.equal(sample["timing_warmup"], sample["step"] <= warmup, loc + f".step{sample['step']}.warmup")
            audit.equal(sample["block"], (sample["step"] - 1) // block, loc + f".step{sample['step']}.block")
        for sample in held:
            audit.equal(sample["examples"], protocol["heldout_examples"], loc + f".heldout{sample['step']}.examples")
            audit.check(type(sample["correct"]) is int and 0 <= sample["correct"] <= sample["examples"], loc + ".correct_range")
            audit.number(sample["accuracy"], sample["correct"] / sample["examples"], loc + ".accuracy")
        for check in arm["finite_checks"]:
            audit.check(type(check["parameters"]) is bool and type(check["gradients"]) is bool, loc + ".finite_flag_types")
        audit.equal(arm["initial_state_sha256"], row["hashes"]["initial_state"], loc + ".same_initial_state")
        audit.check(valid_hash(arm["final_state_sha256"]), loc + ".final_state_hash_format")
        audit.check(finite(arm["parameter_update_l2"]) and arm["parameter_update_l2"] >= 0, loc + ".update_norm")
        summaries[name] = {}
        for group, values in (("all_steps_timing", [s["wall_ms"] for s in raw]),
                              ("steady_steps_timing", [s["wall_ms"] for s in raw if s["step"] > warmup])):
            summaries[name][group] = timing(values)
            compare_numbers(audit, arm[group], summaries[name][group], loc + "." + group)
        start, final = held[0], held[-1]
        learning[name] = {"initial_loss": start["loss"], "final_loss": final["loss"], "final_accuracy": final["accuracy"],
                          "final_to_initial_loss_ratio": final["loss"] / start["loss"] if finite(start["loss"]) and start["loss"] > 0 and finite(final["loss"]) else None,
                          "parameter_update_l2": arm["parameter_update_l2"]}
    base, hybrid, control = (arms[a] for a in ARMS)
    curve = {"mean_absolute_train_loss_difference": statistics.mean(abs(a["loss"] - b["loss"]) for a, b in zip(base["raw_steps"], hybrid["raw_steps"])),
             "max_heldout_accuracy_difference": max(abs(a["accuracy"] - b["accuracy"]) for a, b in zip(base["heldout"], hybrid["heldout"])),
             "max_heldout_loss_difference": max(abs(a["loss"] - b["loss"]) for a, b in zip(base["heldout"], hybrid["heldout"]))}
    compare_numbers(audit, row["curve_comparison"], curve, tag + ".curve")
    gates = {
        "initial_parity": initial_parity,
        "all_expected_samples": all(len(a["raw_steps"]) == steps and len(a["heldout"]) == len(protocol["heldout_checkpoints"]) for a in arms.values()),
        "all_optimizer_steps": all(a["optimizer_steps"] == [steps] for a in arms.values()),
        "finite_losses_and_checkpoints": all(finite(s["loss"]) for a in arms.values() for s in a["raw_steps"] + a["heldout"]),
        "finite_parameter_and_gradient_checks": all(c["parameters"] and c["gradients"] for a in arms.values() for c in a["finite_checks"]),
        "nonzero_parameter_updates": all(a["parameter_update_l2"] > t["parameter_update_l2_min_exclusive"] for a in (base, hybrid)),
        "custom_backward_exercised": row["rattle_training_launches"]["bwd"] == steps,
        "true_arms_learn": all(a["heldout"][-1]["accuracy"] >= t["final_heldout_accuracy_min"] and a["heldout"][-1]["loss"] <= t["final_to_initial_heldout_loss_ratio_max"] * a["heldout"][0]["loss"] for a in (base, hybrid)),
        "matched_learning_curves": curve["mean_absolute_train_loss_difference"] <= t["mean_absolute_train_loss_difference_max"] and curve["max_heldout_accuracy_difference"] <= t["heldout_accuracy_difference_max"] and curve["max_heldout_loss_difference"] <= t["heldout_loss_difference_max"],
        "negative_control": control["heldout"][-1]["accuracy"] <= t["shuffled_control_heldout_accuracy_max"] and all(a["heldout"][-1]["accuracy"] - control["heldout"][-1]["accuracy"] >= t["accuracy_advantage_over_shuffled_control_min"] for a in (base, hybrid)),
    }
    audit.equal(row["gates"], gates, tag + ".gates")
    status = "passed" if all(gates.values()) else "failed"
    audit.equal(row["status"], status, tag + ".status")
    ratio = summaries["pytorch"]["steady_steps_timing"]["median_ms"] / summaries["hybrid"]["steady_steps_timing"]["median_ms"]
    audit.number(row["full_step_speed_ratio_diagnostic"], ratio, tag + ".diagnostic_speed_ratio")
    return {"case": case, "seed": seed, "status": status, "gates": gates,
            "failed_gates": [name for name, passed in gates.items() if not passed],
            "learning": learning, "curve_comparison": curve, "recomputed_timings": summaries,
            "diagnostic_speed_ratio_unqualified": ratio}


def review_report(audit, path, source_dir):
    report = load_json(path)
    evidence = audit_sources(audit, report, source_dir, path)
    protocol = report["protocol"]
    audit.check(protocol["steps"] in (192, 512), "protocol.supported_steps")
    audit.equal(report["schema"], protocol["schema"], "report.schema")
    expected = [(case, seed) for case in protocol["cases"] for seed in protocol["seeds"]]
    audit.equal([(r["case"], r["seed"]) for r in report["runs"]], expected, "runs.coverage_and_order")
    stream_passed = stream_gate(audit, report["softmax_stream_gate"], protocol["thresholds"])
    runs = [review_run(audit, row, protocol, ordinal) for ordinal, row in enumerate(report["runs"])]
    eligible = stream_passed and len(runs) == 9 and all(r["status"] == "passed" for r in runs) and not report["errors"] and report["runtime_closed"] is True
    combined = {"eligible": eligible, "pytorch_reference_index": 100.0, "hybrid_index": None,
                "case_ratios": [], "ranking": [], "formula": protocol["index"]}
    if eligible:
        for case in protocol["cases"]:
            ratios = [r["diagnostic_speed_ratio_unqualified"] for r in runs if r["case"] == case]
            ratio = math.exp(statistics.mean(math.log(x) for x in ratios))
            combined["case_ratios"].append({"case": case, "seed_ratios": ratios, "geomean_ratio": ratio})
        combined["hybrid_index"] = 100 * math.exp(statistics.mean(math.log(r["geomean_ratio"]) for r in combined["case_ratios"]))
        combined["ranking"] = sorted([{"arm": "pytorch", "index": 100.0}, {"arm": "hybrid", "index": combined["hybrid_index"]}], key=lambda r: r["index"], reverse=True)
    audit.equal(report["combined_index"], combined, "combined_index")
    status = "passed" if eligible else "failed"
    audit.equal(report["status"], status, "report.qualification_status")
    result = {"path": str(path), **evidence, "steps": protocol["steps"],
              "qualification_status": status, "eligible": eligible,
              "completed_runs": len(runs), "passed_runs": sum(r["status"] == "passed" for r in runs),
              "stream_gate_passed": stream_passed, "combined_index_recomputed": combined, "runs": runs}
    return report, result


def review_extension(audit, current, prior, current_path, prior_path, source_dir, cpu_path):
    new, old = current["protocol"], prior["protocol"]
    audit.equal(old["steps"], 192, "extension.prior_steps")
    audit.equal(new["steps"], 512, "extension.current_steps")
    audit.equal(sha256(prior_path), ORIGINAL_REPORT, "extension.original_receipt_pin")
    registration = new["extension_registration"]
    audit.equal(registration["original_receipt_sha256"], sha256(prior_path), "extension.registration_receipt")
    audit.equal(registration["original_harness_sha256"], ORIGINAL_SOURCE, "extension.registration_source")
    audit.equal(registration["original_steps"], old["steps"], "extension.registration_steps")
    permitted = {"schema", "steps", "heldout_checkpoints", "index", "extension_registration"}
    audit.equal({k: v for k, v in new.items() if k not in permitted}, {k: v for k, v in old.items() if k not in permitted}, "extension.unchanged_protocol")
    audit.equal(new["heldout_checkpoints"], [0, 128, 256, 384, 512], "extension.registered_checkpoints")
    audit.equal(current["input_provenance"], prior["input_provenance"], "extension.same_machine_artifacts")
    audit.equal(current["source_sha256"]["rattle_softmax_autograd.py"], prior["source_sha256"]["rattle_softmax_autograd.py"], "extension.same_adapter")
    cpu = load_json(cpu_path)
    manifest = load_json(source_dir / "extended_static_receipt.json")
    audit.equal(sha256(cpu_path), manifest["cpu_validation"]["receipt_sha256"], "extension.cpu_receipt_pin")
    audit.equal(cpu["original_receipt_sha256"], sha256(prior_path), "extension.cpu_prior_pin")
    audit.equal(cpu["cuda_uninitialized_after"], True, "extension.cpu_cuda_uninitialized")
    checks = (list(cpu["protocol_unchanged_checks"].values())
              + [passed for row in cpu["runs"] for passed in row["checks"].values()]
              + [cpu["cuda_uninitialized_after"]])
    audit.check(all(type(v) is bool for v in checks), "extension.cpu_check_types")
    audit.equal(cpu["total"], len(checks), "extension.cpu_check_total")
    audit.equal(cpu["passed"], sum(checks), "extension.cpu_check_passed")
    audit.equal(cpu["all_passed"], all(checks), "extension.cpu_all_passed")
    audit.check(all(checks), "extension.cpu_validation")
    for row in cpu["runs"]:
        audit.equal(row["passed"], all(row["checks"].values()), "extension.cpu_row_passed")
    for name, digest in cpu["source_sha256"].items():
        if Path(name).name != name:
            raise ValueError("CPU receipt filename must not contain a path")
        audit.equal(sha256(source_dir / name), digest, "extension.cpu_source." + name)
    old_rows, cpu_rows = {key(r): r for r in prior["runs"]}, {key(r): r for r in cpu["runs"]}
    audit.equal(set(old_rows), {key(r) for r in current["runs"]}, "extension.physical_pair_coverage")
    audit.equal(set(cpu_rows), set(old_rows), "extension.cpu_pair_coverage")
    rows = []
    for new_row in current["runs"]:
        old_row, cpu_row = old_rows[key(new_row)], cpu_rows[key(new_row)]
        loc = f"extension.S{new_row['case']['sequence']}.seed{new_row['seed']}"
        matches = {}
        for name in DATA_HASHES:
            matches[name] = new_row["hashes"][name] == old_row["hashes"][name] == cpu_row["hashes"][name]
            audit.check(matches[name], loc + "." + name)
        hashes = cpu_row["hashes"]
        prefix = hashes["batch_indices"] == hashes["extended_first_192_batch_indices"] == old_row["hashes"]["batch_indices"]
        full = hashes["extended_all_512_batch_indices"] == new_row["hashes"]["batch_indices"]
        audit.check(prefix, loc + ".first_192_batch_indices_hash")
        audit.check(full, loc + ".all_512_batch_indices_hash")
        prefix_losses = {}
        for arm in ARMS:
            earlier, later = old_row["arms"][arm], new_row["arms"][arm]
            audit.equal(earlier["initial_state_sha256"], later["initial_state_sha256"], loc + "." + arm + ".initial_state")
            differences = [abs(a["loss"] - b["loss"]) for a, b in zip(earlier["raw_steps"], later["raw_steps"][:192])]
            prefix_losses[arm] = {"count": len(differences), "bitwise_equal": all(v == 0 for v in differences),
                                  "max_absolute_difference": max(differences), "mean_absolute_difference": statistics.mean(differences)}
        rows.append({"case": new_row["case"], "seed": new_row["seed"], "dataset_and_initial_hashes_match": matches,
                     "schedule_prefix_hash_matches": prefix, "full_512_schedule_hash_matches_cpu_bridge": full,
                     "first_192_training_loss_comparison_diagnostic": prefix_losses})
    return {"prior_report_sha256": sha256(prior_path), "current_report_sha256": sha256(current_path),
            "cpu_validation_receipt_sha256": sha256(cpu_path), "cpu_recorded_checks": len(checks),
            "prefix_evidence": "The independently executed CPU receipt links the original physical 192-step schedule hash and new physical 512-step schedule hash. This reviewer checks that link; it does not rerun RNG generation.",
            "prior_qualification_preserved": prior["status"], "prior_index_preserved": prior["combined_index"]["hybrid_index"], "runs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", "--receipt", dest="output", type=Path, required=True, help="Fresh JSON path; existing files are never replaced")
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--prior-report", type=Path, help="Required for 512-step extension: original physical 192-step report")
    parser.add_argument("--extension-cpu-receipt", type=Path, help="Defaults to source-dir/extended_cpu_validation_receipt.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a fresh path to preserve every review receipt")
    audit = Audit()
    result = {"schema": "rattle-hybrid-result-independent-cpu-review-v1", "review_status": "running",
              "reviewer_sha256": sha256(__file__), "cpu_only": True, "scope": SCOPES,
              "statistic_comparison_tolerance": {"relative": 1e-12, "absolute": 1e-12}}
    try:
        report, result["current"] = review_report(audit, args.report, args.source_dir)
        if report["protocol"]["steps"] == 512 and args.prior_report is None:
            raise ValueError("A 512-step report requires --prior-report to verify preserved failure and identical inputs")
        if args.prior_report is not None:
            prior, result["prior"] = review_report(audit, args.prior_report, args.source_dir)
            cpu_path = args.extension_cpu_receipt or args.source_dir / "extended_cpu_validation_receipt.json"
            result["extension_comparison"] = review_extension(audit, report, prior, args.report, args.prior_report, args.source_dir, cpu_path)
    except Exception as exc:
        audit.check(False, "review_exception", f"{type(exc).__name__}: {exc}")
    result.update(review_status="passed" if not audit.failures else "failed", checks=audit.checks,
                  failures=audit.failures, comparison_evidence=audit.comparison_evidence)
    result["ranking_usable"] = not audit.failures and result.get("current", {}).get("eligible", False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(json_safe(result), handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"review_status": result["review_status"], "checks": audit.checks,
                      "failure_count": len(audit.failures), "qualification_status": result.get("current", {}).get("qualification_status"),
                      "ranking_usable": result["ranking_usable"], "receipt": str(args.output), "receipt_sha256": sha256(args.output)}))
    return 0 if not audit.failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
