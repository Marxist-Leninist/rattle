#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bounded, matched FP32 attention learning: PyTorch versus Rattle-softmax hybrid.

No dataset downloads, kernel compilation, service changes, or GPU lease actions.
This script requires an externally authorized idle sm_75 GPU. --describe is CPU-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

from rattle_softmax_autograd import RattleSoftmaxRuntime, make_softmax_function, verify_inputs

THRESHOLDS = {
    "logits_atol": 3e-5, "logits_rtol": 3e-4, "loss_abs": 3e-5,
    "gradient_atol": 5e-6, "gradient_rtol": 3e-3,
    "one_step_parameter_atol": 5e-5, "one_step_parameter_rtol": 5e-4,
    "q_and_k_gradient_norm_min_exclusive": 1e-10,
    "final_heldout_accuracy_min": 0.80,
    "final_to_initial_heldout_loss_ratio_max": 0.50,
    "heldout_accuracy_difference_max": 0.03,
    "heldout_loss_difference_max": 0.08,
    "mean_absolute_train_loss_difference_max": 0.03,
    "shuffled_control_heldout_accuracy_max": 0.40,
    "accuracy_advantage_over_shuffled_control_min": 0.30,
    "parameter_update_l2_min_exclusive": 1e-6,
}
PROTOCOL = {
    "schema": "rattle-softmax-hybrid-training-extended-v1",
    "extension_registration": {
        "original_harness_sha256": "316f50afb590641c5090846765573a58d86e7e266eef631cb74bbb965a777da5",
        "original_receipt_sha256": "df64255c67b8586da50748dc7ccc3c28e0caa65ecdca1c32d4b3ff4def9b43a8",
        "original_steps": 192,
        "reason": "The pinned original 192-step receipt passed all parity, finite, custom-backward, and matched-curve checks, but both true-label arms reached 50% heldout accuracy at sequence128/seed101 while its shuffled control reached25%. Both original learning/control-advantage gates failed; its status remains failed and combined index remains null. This extension tests the shared undertraining explanation.",
        "design": "Increase every declared case/seed/arm to512 updates from the same original initial state. Preserve all architecture, data, seeds, optimizer settings, numerical and learning thresholds, controls, warmup, and16-step arm alternation. Keep the original run and report. No selective seed retry and no threshold relaxation.",
        "new_checkpoints": [0, 128, 256, 384, 512]
    },
    "scope": "Hybrid: exact Rattle-emitted V2 softmax forward/backward; all other operations use PyTorch",
    "cases": [{"batch": 32, "sequence": s, "width": 32, "heads": 4} for s in (32, 64, 128)],
    "seeds": [101, 202, 303], "steps": 512, "timing_warmup_steps": 16,
    "alternating_arm_block_steps": 16, "heldout_checkpoints": [0, 128, 256, 384, 512],
    "train_examples": 2048, "heldout_examples": 512, "classes": 4, "chance_accuracy": 0.25,
    "input_features": 10, "marker_amplitude": 4.0, "noise_std": 0.05,
    "optimizer": {"name": "AdamW", "lr": 0.003, "betas": [0.9, 0.999], "eps": 1e-8,
                  "weight_decay": 0.01, "foreach": True, "fused": False},
    "dropout": 0.0, "dtype": "float32", "tf32": False, "deterministic_algorithms": True,
    "thresholds": THRESHOLDS,
    "timing": "CUDA synchronize before start (excluded); perf_counter through GPU batch selection, zero_grad, forward, cross-entropy, backward, AdamW step, CUDA synchronize (included). Evaluation, diagnostics, serialization, and loss scalar extraction excluded and separately reported.",
    "index": "For each of nine declared case/seed pairs, ratio=median(PyTorch full-step ms, steps17..512)/median(hybrid full-step ms, steps17..512). Equal-case geometric mean of the three seed ratios per case; index=100*geomean(the three case ratios). PyTorch=100. All correctness and learning gates must pass. No speed winner threshold.",
    "limitations": [
        "An eager unfused attention baseline with torch.softmax; no torch.compile, fused SDPA, or CUDA graphs.",
        "Synthetic marked-token retrieval and one small architecture; not an LLM training result.",
        "First-order gradients, noncausal FP32, fixed shapes/seeds on one qualified GPU architecture.",
        "Finite empirical checks; no proof of SFU accuracy, complete driver behavior, or universal convergence.",
        "Timing includes the ctypes adapter, validation, allocations, and AdamW; it is not kernel-only timing.",
        "One session's per-step spread is not independent-run confidence; external GPU contention can affect results.",
    ],
}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    return value


def write_report(path, report):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(clean_json(report), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def tensor_hash(tensor):
    cpu = tensor.detach().cpu().contiguous()
    prefix = json.dumps({"shape": list(cpu.shape), "dtype": str(cpu.dtype)}, sort_keys=True).encode()
    return hashlib.sha256(prefix + cpu.numpy().tobytes()).hexdigest()


def state_hash(state):
    return hashlib.sha256(json.dumps({name: tensor_hash(tensor) for name, tensor in sorted(state.items())}, sort_keys=True).encode()).hexdigest()


def timing_summary(values):
    median = statistics.median(values)
    mad = statistics.median(abs(value - median) for value in values)
    ordered = sorted(values)
    return {"count": len(values), "median_ms": median, "mean_ms": statistics.mean(values),
            "mad_ms": mad, "relative_mad": mad / median, "min_ms": min(values), "max_ms": max(values),
            "p95_ms_nearest_rank": ordered[math.ceil(0.95 * len(ordered)) - 1],
            "max_over_median": max(values) / median}


def compare_tensor(torch, actual, expected, *, atol, rtol):
    a, b = actual.detach().double(), expected.detach().double()
    finite = bool(torch.isfinite(a).all().item() and torch.isfinite(b).all().item())
    difference = a - b
    error = float(difference.abs().max().item()) if difference.numel() else 0.0
    norm = float(torch.linalg.vector_norm(b).item())
    relative = float(torch.linalg.vector_norm(difference).item()) / max(norm, 1e-30)
    return {"passed": finite and bool(torch.allclose(a, b, atol=atol, rtol=rtol)),
            "finite": finite, "max_absolute_difference": error, "relative_l2_difference": relative,
            "reference_l2": norm, "atol": atol, "rtol": rtol}


def build_model_class(torch):
    nn = torch.nn

    class AttentionClassifier(nn.Module):
        def __init__(self, softmax):
            super().__init__()
            self.softmax = softmax
            self.embed = nn.Linear(10, 32)
            self.pre_norm = nn.LayerNorm(32)
            # Key bias cancels mathematically; omit it to avoid meaningless tiny-gradient Adam updates.
            self.qkv = nn.Linear(32, 96, bias=False)
            self.projection = nn.Linear(32, 32)
            self.ff_norm = nn.LayerNorm(32)
            self.feedforward = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
            self.final_norm = nn.LayerNorm(32)
            self.classifier = nn.Linear(32, 4)

        def forward(self, tokens):
            b, s, _ = tokens.shape
            hidden = self.embed(tokens)
            qkv = self.qkv(self.pre_norm(hidden)).reshape(b, s, 3, 4, 8).permute(2, 0, 3, 1, 4)
            query, key, value = qkv.unbind(0)
            scores = (query @ key.transpose(-2, -1)) * (8 ** -0.5)
            probability = self.softmax(scores)
            attended = (probability @ value).transpose(1, 2).reshape(b, s, 32)
            hidden = hidden + self.projection(attended)
            hidden = hidden + self.feedforward(self.ff_norm(hidden))
            return self.classifier(self.final_norm(hidden[:, 0]))

    return AttentionClassifier


def make_dataset(torch, count, sequence, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    labels = (torch.arange(count) % 4)[torch.randperm(count, generator=generator)]
    values = torch.randint(0, 4, (count, sequence), generator=generator)
    marked = torch.randint(1, sequence, (count,), generator=generator)
    values[torch.arange(count), marked] = labels
    tokens = torch.zeros(count, sequence, 10, dtype=torch.float32)
    tokens[:, :, :4] = torch.nn.functional.one_hot(values, 4).float()
    tokens[:, :, 5:9] = torch.randn(count, sequence, 4, generator=generator) * 0.05
    tokens[torch.arange(count), marked, 4] = 4.0
    tokens[:, 0, :] = 0.0
    tokens[:, 0, 9] = 1.0
    return tokens, labels


def optimizer(torch, model):
    c = PROTOCOL["optimizer"]
    return torch.optim.AdamW(model.parameters(), lr=c["lr"], betas=tuple(c["betas"]),
                             eps=c["eps"], weight_decay=c["weight_decay"],
                             foreach=c["foreach"], fused=c["fused"])


def qk_gradient_norms(torch, model):
    gradient = model.qkv.weight.grad
    if gradient is None:
        return {"q": 0.0, "k": 0.0}
    q, k, _ = gradient.detach().split(32, dim=0)
    return {"q": float(torch.linalg.vector_norm(q).item()), "k": float(torch.linalg.vector_norm(k).item())}


def finite_model(torch, model):
    parameters = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    gradients = [p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None]
    return {"parameters": bool(torch.isfinite(parameters).all().item()),
            "gradients": bool(gradients) and bool(torch.isfinite(torch.cat(gradients)).all().item())}


def parity_gate(torch, Model, initial, x, y, hybrid_softmax, device):
    models = {"pytorch": Model(lambda a: torch.softmax(a, dim=-1)).to(device),
              "hybrid": Model(hybrid_softmax).to(device)}
    captured = {}
    for arm, model in models.items():
        model.load_state_dict(initial)
        opt = optimizer(torch, model)
        inputs = x.detach().clone().requires_grad_(True)
        logits = model(inputs)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        torch.cuda.synchronize(device)
        captured[arm] = {"logits": logits.detach(), "loss": float(loss.item()),
                         "input_gradient": inputs.grad.detach(),
                         "gradients": {n: p.grad.detach().clone() for n, p in model.named_parameters()},
                         "qk_gradient_norms": qk_gradient_norms(torch, model),
                         "finite": finite_model(torch, model)}
        opt.step()
        torch.cuda.synchronize(device)
        captured[arm]["parameters"] = {n: p.detach().clone() for n, p in model.named_parameters()}
    base, hybrid = captured["pytorch"], captured["hybrid"]
    result = {"logits": compare_tensor(torch, hybrid["logits"], base["logits"],
                                       atol=THRESHOLDS["logits_atol"], rtol=THRESHOLDS["logits_rtol"]),
              "loss_absolute_difference": abs(hybrid["loss"] - base["loss"]),
              "input_gradient": compare_tensor(torch, hybrid["input_gradient"], base["input_gradient"],
                                               atol=THRESHOLDS["gradient_atol"], rtol=THRESHOLDS["gradient_rtol"]),
              "parameter_gradients": {}, "one_step_parameters": {},
              "qk_gradient_norms": {a: c["qk_gradient_norms"] for a, c in captured.items()},
              "finite_before_step": {a: c["finite"] for a, c in captured.items()}}
    for name in base["gradients"]:
        result["parameter_gradients"][name] = compare_tensor(torch, hybrid["gradients"][name], base["gradients"][name],
                                                            atol=THRESHOLDS["gradient_atol"], rtol=THRESHOLDS["gradient_rtol"])
        result["one_step_parameters"][name] = compare_tensor(torch, hybrid["parameters"][name], base["parameters"][name],
                                                            atol=THRESHOLDS["one_step_parameter_atol"], rtol=THRESHOLDS["one_step_parameter_rtol"])
    result["passed"] = (result["logits"]["passed"] and result["input_gradient"]["passed"]
        and result["loss_absolute_difference"] <= THRESHOLDS["loss_abs"]
        and all(row["passed"] for row in result["parameter_gradients"].values())
        and all(row["passed"] for row in result["one_step_parameters"].values())
        and all(all(flags.values()) for flags in result["finite_before_step"].values())
        and all(value > THRESHOLDS["q_and_k_gradient_norm_min_exclusive"]
                for norms in result["qk_gradient_norms"].values() for value in norms.values()))
    return result


def softmax_stream_gate(torch, hybrid_softmax, device):
    results = []
    default = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(default)
    for n in (1, 31, 32, 33, 63, 64, 65, 128):
        generator = torch.Generator(device="cpu").manual_seed(700000 + n)
        x_cpu = torch.randn(17, n, generator=generator)
        g_cpu = torch.randn(n, 17, generator=generator)
        with torch.cuda.stream(side):
            x_base = x_cpu.to(device).requires_grad_(True)
            x_hybrid = x_cpu.to(device).requires_grad_(True)
            # Transposed upstream deliberately exercises the contiguous-copy path.
            upstream = g_cpu.to(device).transpose(0, 1)
            p_base, p_hybrid = torch.softmax(x_base, dim=-1), hybrid_softmax(x_hybrid)
            p_base.backward(upstream)
            p_hybrid.backward(upstream)
        default.wait_stream(side)
        torch.cuda.synchronize(device)
        forward = compare_tensor(torch, p_hybrid, p_base, atol=THRESHOLDS["logits_atol"], rtol=THRESHOLDS["logits_rtol"])
        backward = compare_tensor(torch, x_hybrid.grad, x_base.grad, atol=THRESHOLDS["gradient_atol"], rtol=THRESHOLDS["gradient_rtol"])
        results.append({"rows": 17, "columns": n, "nondefault_stream": True,
                        "forward": forward, "backward": backward, "passed": forward["passed"] and backward["passed"]})
    return {"cases": results, "passed": all(row["passed"] for row in results)}


def evaluate(torch, model, x, y, device, step):
    model.eval()
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    loss_sum, correct = 0.0, 0
    with torch.no_grad():
        for first in range(0, len(y), 64):
            logits = model(x[first:first + 64])
            labels = y[first:first + 64]
            loss_sum += float(torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item())
            correct += int((logits.argmax(-1) == labels).sum().item())
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    model.train()
    return {"step": step, "loss": loss_sum / len(y), "accuracy": correct / len(y),
            "correct": correct, "examples": len(y), "wall_seconds": elapsed}


def gpu_snapshot():
    try:
        command = ["nvidia-smi", "--query-gpu=name,uuid,driver_version,pstate,temperature.gpu,clocks.current.sm,clocks.current.memory,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"]
        return subprocess.check_output(command, text=True, timeout=10).strip()
    except Exception as error:
        return {"unavailable": str(error)}


def run_case(torch, Model, runtime, hybrid_softmax, case, seed, case_ordinal, report, report_path, output, deadline):
    sequence, batch = case["sequence"], case["batch"]
    device = torch.device("cuda", runtime.device)
    data_seed = seed * 1000 + sequence
    train_x, train_y = make_dataset(torch, PROTOCOL["train_examples"], sequence, data_seed)
    test_x, test_y = make_dataset(torch, PROTOCOL["heldout_examples"], sequence, data_seed + 1000000)
    shuffle_generator = torch.Generator(device="cpu").manual_seed(data_seed + 2000000)
    shuffled = train_y[torch.randperm(len(train_y), generator=shuffle_generator)]
    batch_generator = torch.Generator(device="cpu").manual_seed(data_seed + 3000000)
    indices = torch.randint(0, len(train_y), (PROTOCOL["steps"], batch), generator=batch_generator)
    torch.manual_seed(data_seed + 4000000)
    initial_model = Model(lambda a: torch.softmax(a, dim=-1))
    initial = {name: value.detach().clone() for name, value in initial_model.state_dict().items()}
    row = {"case": case, "seed": seed, "status": "running", "dataset_seed": data_seed,
           "hashes": {"train_inputs": tensor_hash(train_x), "train_labels": tensor_hash(train_y),
                      "heldout_inputs": tensor_hash(test_x), "heldout_labels": tensor_hash(test_y),
                      "shuffled_train_labels": tensor_hash(shuffled), "batch_indices": tensor_hash(indices),
                      "initial_state": state_hash(initial)},
           "shuffled_label_match_fraction": float((shuffled == train_y).float().mean().item()),
           "train_label_counts": torch.bincount(train_y, minlength=4).tolist(),
           "heldout_label_counts": torch.bincount(test_y, minlength=4).tolist(),
           "parameter_count": sum(p.numel() for p in initial_model.parameters()),
           "arms": {}, "block_orders": [], "gpu_before": gpu_snapshot()}
    report["runs"].append(row)
    train_x, train_y, test_x, test_y, shuffled, indices = [a.to(device) for a in (train_x, train_y, test_x, test_y, shuffled, indices)]
    row["parity"] = parity_gate(torch, Model, initial, train_x.index_select(0, indices[0]),
                                 train_y.index_select(0, indices[0]), hybrid_softmax, device)
    if not row["parity"]["passed"]:
        row["status"] = "parity_failed"
        raise RuntimeError(f"Initial model/gradient/optimizer parity failed at S={sequence}, seed={seed}")
    models, optimizers = {}, {}
    for arm in ("pytorch", "hybrid", "shuffled_control"):
        models[arm] = Model(hybrid_softmax if arm == "hybrid" else lambda a: torch.softmax(a, dim=-1)).to(device)
        models[arm].load_state_dict(initial)
        optimizers[arm] = optimizer(torch, models[arm])
        row["arms"][arm] = {"raw_steps": [], "heldout": [], "finite_checks": [],
                            "initial_state_sha256": state_hash(models[arm].state_dict())}
        if row["arms"][arm]["initial_state_sha256"] != row["hashes"]["initial_state"]:
            raise RuntimeError("Arm initialization mismatch")
        row["arms"][arm]["heldout"].append(evaluate(torch, models[arm], test_x, test_y, device, 0))
    counts_before = json.loads(json.dumps(runtime.launch_counts))
    block_size = PROTOCOL["alternating_arm_block_steps"]
    for block, first in enumerate(range(0, PROTOCOL["steps"], block_size)):
        if time.monotonic() > deadline:
            raise TimeoutError("Declared wall-time budget exceeded; retaining partial receipt")
        true_order = ["pytorch", "hybrid"] if (block + case_ordinal) % 2 == 0 else ["hybrid", "pytorch"]
        order = true_order + ["shuffled_control"]
        row["block_orders"].append({"first_step": first + 1, "last_step": first + block_size, "order": order})
        for arm in order:
            model, opt = models[arm], optimizers[arm]
            labels = shuffled if arm == "shuffled_control" else train_y
            for step in range(first, first + block_size):
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                x = train_x.index_select(0, indices[step])
                y = labels.index_select(0, indices[step])
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits, y)
                loss.backward()
                opt.step()
                torch.cuda.synchronize(device)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                loss_value = float(loss.item())
                row["arms"][arm]["raw_steps"].append({"step": step + 1, "wall_ms": elapsed_ms,
                    "loss": loss_value, "timing_warmup": step < PROTOCOL["timing_warmup_steps"], "block": block})
                if not math.isfinite(loss_value) or not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
                    raise RuntimeError("Nonfinite loss or invalid timing sample")
            finite = finite_model(torch, model)
            row["arms"][arm]["finite_checks"].append({"step": first + block_size, **finite,
                                                       "qk_gradient_norms": qk_gradient_norms(torch, model)})
            if not all(finite.values()):
                raise RuntimeError("Nonfinite parameters or gradients")
        completed = first + block_size
        if completed in PROTOCOL["heldout_checkpoints"]:
            for arm in order:
                row["arms"][arm]["heldout"].append(evaluate(torch, models[arm], test_x, test_y, device, completed))
        write_report(report_path, report)
    row["rattle_training_launches"] = {key: runtime.launch_counts[key] - counts_before[key] for key in ("fwd", "bwd")}
    row["rattle_training_launches"]["forward_includes_heldout_checkpoints"] = True
    row["final_parameter_comparison"] = {}
    row["final_gradient_comparison"] = {}
    baseline_parameters = dict(models["pytorch"].named_parameters())
    for name, parameter in models["hybrid"].named_parameters():
        # Final differences are diagnostic; the declared gates concern matched learning and initial one-step parity.
        row["final_parameter_comparison"][name] = compare_tensor(torch, parameter, baseline_parameters[name],
                                                                atol=THRESHOLDS["one_step_parameter_atol"], rtol=THRESHOLDS["one_step_parameter_rtol"])
        row["final_gradient_comparison"][name] = compare_tensor(torch, parameter.grad, baseline_parameters[name].grad,
                                                               atol=THRESHOLDS["gradient_atol"], rtol=THRESHOLDS["gradient_rtol"])
    for arm, model in models.items():
        values = row["arms"][arm]
        values["all_steps_timing"] = timing_summary([s["wall_ms"] for s in values["raw_steps"]])
        values["steady_steps_timing"] = timing_summary([s["wall_ms"] for s in values["raw_steps"] if not s["timing_warmup"]])
        values["final_state_sha256"] = state_hash(model.state_dict())
        updates = [(p.detach().cpu().double() - initial[n].double()).reshape(-1) for n, p in model.named_parameters()]
        values["parameter_update_l2"] = float(torch.linalg.vector_norm(torch.cat(updates)).item())
        values["optimizer_steps"] = sorted(set(int(s["step"].item()) for s in optimizers[arm].state.values()))
    base, hybrid, control = (row["arms"][a] for a in ("pytorch", "hybrid", "shuffled_control"))
    row["curve_comparison"] = {
        "mean_absolute_train_loss_difference": statistics.mean(abs(a["loss"] - b["loss"]) for a, b in zip(base["raw_steps"], hybrid["raw_steps"])),
        "max_heldout_accuracy_difference": max(abs(a["accuracy"] - b["accuracy"]) for a, b in zip(base["heldout"], hybrid["heldout"])),
        "max_heldout_loss_difference": max(abs(a["loss"] - b["loss"]) for a, b in zip(base["heldout"], hybrid["heldout"]))}
    curve = row["curve_comparison"]
    row["gates"] = {
        "initial_parity": row["parity"]["passed"],
        "all_expected_samples": all(len(a["raw_steps"]) == PROTOCOL["steps"] and len(a["heldout"]) == len(PROTOCOL["heldout_checkpoints"]) for a in row["arms"].values()),
        "all_optimizer_steps": all(a["optimizer_steps"] == [PROTOCOL["steps"]] for a in row["arms"].values()),
        "finite_losses_and_checkpoints": all(math.isfinite(sample["loss"]) for a in row["arms"].values()
            for sample in a["raw_steps"] + a["heldout"]),
        "finite_parameter_and_gradient_checks": all(check["parameters"] and check["gradients"]
            for a in row["arms"].values() for check in a["finite_checks"]),
        "nonzero_parameter_updates": all(a["parameter_update_l2"] > THRESHOLDS["parameter_update_l2_min_exclusive"] for a in (base, hybrid)),
        "custom_backward_exercised": row["rattle_training_launches"]["bwd"] == PROTOCOL["steps"],
        "true_arms_learn": all(a["heldout"][-1]["accuracy"] >= THRESHOLDS["final_heldout_accuracy_min"]
                               and a["heldout"][-1]["loss"] <= THRESHOLDS["final_to_initial_heldout_loss_ratio_max"] * a["heldout"][0]["loss"] for a in (base, hybrid)),
        "matched_learning_curves": curve["mean_absolute_train_loss_difference"] <= THRESHOLDS["mean_absolute_train_loss_difference_max"]
            and curve["max_heldout_accuracy_difference"] <= THRESHOLDS["heldout_accuracy_difference_max"]
            and curve["max_heldout_loss_difference"] <= THRESHOLDS["heldout_loss_difference_max"],
        "negative_control": control["heldout"][-1]["accuracy"] <= THRESHOLDS["shuffled_control_heldout_accuracy_max"]
            and all(a["heldout"][-1]["accuracy"] - control["heldout"][-1]["accuracy"] >= THRESHOLDS["accuracy_advantage_over_shuffled_control_min"] for a in (base, hybrid)),
    }
    row["status"] = "passed" if all(row["gates"].values()) else "failed"
    row["full_step_speed_ratio_diagnostic"] = base["steady_steps_timing"]["median_ms"] / hybrid["steady_steps_timing"]["median_ms"]
    checkpoint_path = output / f"trained_S{sequence}_seed{seed}.pt"
    torch.save({"initial": initial,
                "arms": {arm: {name: p.detach().cpu() for name, p in model.state_dict().items()} for arm, model in models.items()},
                "protocol": PROTOCOL, "case": case, "seed": seed}, checkpoint_path)
    row["checkpoint"] = {"file": checkpoint_path.name, "sha256": file_hash(checkpoint_path)}
    row["gpu_after"] = gpu_snapshot()
    print(json.dumps({"sequence": sequence, "seed": seed, "status": row["status"],
                      "heldout": {a: v["heldout"][-1]["accuracy"] for a, v in row["arms"].items()},
                      "diagnostic_full_step_speed_ratio": row["full_step_speed_ratio_diagnostic"]}), flush=True)
    write_report(report_path, report)


def aggregate(report):
    eligible = (report.get("softmax_stream_gate", {}).get("passed", False)
                and len(report["runs"]) == 9 and all(row["status"] == "passed" for row in report["runs"])
                and not report.get("errors") and report.get("runtime_closed", False))
    result = {"eligible": eligible, "pytorch_reference_index": 100.0, "hybrid_index": None,
              "case_ratios": [], "ranking": [], "formula": PROTOCOL["index"]}
    if eligible:
        for case in PROTOCOL["cases"]:
            rows = [row for row in report["runs"] if row["case"] == case]
            ratio = math.exp(statistics.mean(math.log(row["full_step_speed_ratio_diagnostic"]) for row in rows))
            result["case_ratios"].append({"case": case, "seed_ratios": [row["full_step_speed_ratio_diagnostic"] for row in rows], "geomean_ratio": ratio})
        result["hybrid_index"] = 100 * math.exp(statistics.mean(math.log(row["geomean_ratio"]) for row in result["case_ratios"]))
        result["ranking"] = sorted([{"arm": "pytorch", "index": 100.0}, {"arm": "hybrid", "index": result["hybrid_index"]}], key=lambda x: x["index"], reverse=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--deadline-seconds", type=int, default=300)
    parser.add_argument("--describe", action="store_true", help="Print the frozen protocol without importing PyTorch or initializing CUDA")
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(PROTOCOL, indent=2))
        return 0
    if args.input_dir is None or args.output_dir is None or args.deadline_seconds < 30 or args.device < 0:
        parser.error("Provide --input-dir, a fresh --output-dir, and a deadline of at least 30 seconds")
    output, inputs = args.output_dir.resolve(), args.input_dir.resolve()
    if output == inputs or inputs in output.parents or output in inputs.parents:
        parser.error("Input/output directories must be separate, neither nested within the other")
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "hybrid_training_report.json"
    started = time.monotonic()
    report = {"schema": PROTOCOL["schema"], "protocol": PROTOCOL, "status": "running", "runs": [], "errors": [],
              "started_unix": time.time(), "deadline_seconds": args.deadline_seconds, "runtime_closed": False,
              "source_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in (Path(__file__).name, "rattle_softmax_autograd.py")}}
    write_report(report_path, report)
    (output / "protocol_before_execution.json").write_text(json.dumps({"protocol": PROTOCOL, "source_sha256": report["source_sha256"]}, indent=2) + "\n")
    runtime = None
    try:
        _, report["input_provenance"] = verify_inputs(inputs)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.set_device(args.device)
        torch.cuda.init()
        torch.empty(1, device=torch.device("cuda", args.device))
        torch.cuda.synchronize(args.device)
        properties = torch.cuda.get_device_properties(args.device)
        report["environment"] = {"python": sys.version, "torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
            "device_name": properties.name, "compute_capability": [properties.major, properties.minor],
            "device_total_memory": properties.total_memory, "cuda_device_index": args.device,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "gpu_before": gpu_snapshot()}
        runtime = RattleSoftmaxRuntime(inputs, torch, device=args.device)
        report["driver_observations"] = runtime.observations
        hybrid_softmax = make_softmax_function(torch, runtime)
        report["softmax_stream_gate"] = softmax_stream_gate(torch, hybrid_softmax, torch.device("cuda", args.device))
        if not report["softmax_stream_gate"]["passed"]:
            raise RuntimeError("Standalone softmax/nondefault-stream forward/backward parity failed")
        Model = build_model_class(torch)
        ordinal = 0
        for case in PROTOCOL["cases"]:
            for seed in PROTOCOL["seeds"]:
                run_case(torch, Model, runtime, hybrid_softmax, case, seed, ordinal, report, report_path, output,
                         started + args.deadline_seconds)
                ordinal += 1
    except BaseException as error:
        report["errors"].append({"phase": "execution", "type": type(error).__name__, "message": str(error),
                                  "traceback": traceback.format_exc()})
    finally:
        if runtime is not None:
            report["rattle_launch_counts"] = runtime.launch_counts
            try:
                runtime.close()
                report["runtime_closed"] = True
            except BaseException as error:
                report["errors"].append({"phase": "cleanup", "type": type(error).__name__, "message": str(error)})
        report["wall_seconds"] = time.monotonic() - started
        report["finished_unix"] = time.time()
        report["gpu_after"] = gpu_snapshot()
        report["combined_index"] = aggregate(report)
        report["status"] = "passed" if report["combined_index"]["eligible"] else "failed"
        write_report(report_path, report)
    print(json.dumps({"status": report["status"], "completed_runs": len(report["runs"]),
                      "combined_index": report["combined_index"], "errors": report["errors"]}, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
