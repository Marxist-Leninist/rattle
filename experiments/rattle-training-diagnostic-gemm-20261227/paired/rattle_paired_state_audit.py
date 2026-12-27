#!/usr/bin/env python3
"""Isolate local softmax error from accumulated optimizer-trajectory divergence.

Diagnostic only. It never replaces the original failed qualification or assigns
a training-speed score. Frozen original model, batches, seeds and tolerances are
imported from the release whose source hashes are checked before execution.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

ORIGINAL_HASHES = {
    "train_attention_hybrid_extended.py": "82d6e73b02c77570516c3e5bdfa4e41db39dbc9249fbe80f9ab9d75a609c51c7",
    "rattle_softmax_autograd.py": "148bfb2279b3318a32ca9918eef6fdab14aeb6eb30b7375c0d8627bcb014ed0f",
}
PROTOCOL = {
    "schema": "rattle-paired-state-audit-v1",
    "kind": "diagnostic; not a replacement qualification or performance benchmark",
    "original_release": "fdfba11f219d1eb03ea9501851505e044d575d7a",
    "original_failed_case": {"sequence": 128, "seed": 101,
                             "mean_absolute_train_loss_difference": 0.0367486288944292,
                             "threshold": 0.03},
    "cases": [32, 64, 128], "seeds": [101, 202, 303], "steps": 512,
    "probe_steps": list(range(0, 513, 16)),
    "live_trajectories": ["pytorch", "hybrid"],
    "probe": "At each saved step, clone the same live model, gradients and AdamW state; evaluate each softmax backend on the identical next batch and take one cloned optimizer step. Compare logits, loss, input/parameter gradients and next parameters with the unchanged original one-step tolerances.",
    "isolation": "Hash live parameters, buffers, gradients, optimizer state and CPU/CUDA RNG before and after every probe. A mismatch fails the diagnostic.",
    "controls": "Planted wrong-gradient, wrong-update, wrong-logit and nonfinite comparisons must be rejected. Positive identical tensors must pass. These exercise the checker, not GPU source mutation.",
    "ranking": None,
    "ranking_reason": "No matched timing measurement. Original qualified affine ranking and rejected hybrid ranking remain unchanged.",
    "limitations": ["Finite checkpoints and seeds, not a universal proof.",
                    "A pass localizes sampled disagreement but does not prove its causal origin.",
                    "Different GPU or PyTorch version is an independent diagnostic environment, not reproduction of the original timing session.",
                    "Only softmax is Rattle; other attention operations and AdamW remain PyTorch."]
}


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    def finite_json(value):
        if isinstance(value, float) and not math.isfinite(value): return repr(value)
        if isinstance(value, dict): return {k: finite_json(v) for k,v in value.items()}
        if isinstance(value, list): return [finite_json(v) for v in value]
        return value
    temporary.write_text(json.dumps(finite_json(data), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def object_hash(torch, value):
    digest = hashlib.sha256()
    def add(x):
        if isinstance(x, torch.Tensor):
            a = x.detach().contiguous().cpu()
            digest.update(str(a.dtype).encode())
            digest.update(str(tuple(a.shape)).encode())
            digest.update(a.numpy().tobytes())
        elif isinstance(x, dict):
            for key in sorted(x, key=lambda k: (type(k).__name__, str(k))):
                digest.update(repr(key).encode()); add(x[key])
        elif isinstance(x, (tuple, list)):
            digest.update(type(x).__name__.encode())
            for item in x: add(item)
        else:
            digest.update(repr(x).encode())
    add(value)
    return digest.hexdigest()


def live_state(torch, model, opt, device):
    return {
        "model": model.state_dict(), "optimizer": opt.state_dict(),
        "gradients": {n: p.grad for n, p in model.named_parameters()},
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def summarize_comparisons(comparisons):
    return {
        "count": len(comparisons),
        "passed": all(c["passed"] for c in comparisons.values()),
        "max_absolute_difference": max(c["max_absolute_difference"] for c in comparisons.values()),
        "max_relative_l2_difference": max(c["relative_l2_difference"] for c in comparisons.values()),
        "failures": {name: row for name, row in comparisons.items() if not row["passed"]},
    }


def same_state_probe(torch, original, Model, softmax, model, opt, x, y, device):
    before = object_hash(torch, live_state(torch, model, opt, device))
    model_state = copy.deepcopy(model.state_dict())
    optimizer_state = copy.deepcopy(opt.state_dict())
    captured = {}
    # Construction of the cloned models consumes RNG, so restore it explicitly.
    with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
        for arm in ("pytorch", "hybrid"):
            clone = Model(softmax if arm == "hybrid" else lambda a: torch.softmax(a, dim=-1)).to(device)
            clone.load_state_dict(model_state)
            clone_opt = original.optimizer(torch, clone)
            clone_opt.load_state_dict(copy.deepcopy(optimizer_state))
            clone_opt.zero_grad(set_to_none=True)
            inputs = x.detach().clone().requires_grad_(True)
            logits = clone(inputs)
            loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            captured[arm] = {
                "logits": logits.detach().clone(), "loss": float(loss.item()),
                "input_gradient": inputs.grad.detach().clone(),
                "gradients": {n: p.grad.detach().clone() for n, p in clone.named_parameters()},
                "finite": original.finite_model(torch, clone),
            }
            clone_opt.step()
            captured[arm]["parameters"] = {n: p.detach().clone() for n, p in clone.named_parameters()}
            captured[arm]["optimizer_steps"] = sorted(set(float(s["step"].item()) for s in clone_opt.state.values()))
            del clone, clone_opt, inputs, logits, loss
    after = object_hash(torch, live_state(torch, model, opt, device))
    base, hybrid = captured["pytorch"], captured["hybrid"]
    t = original.THRESHOLDS
    def comparison(a, b, group):
        return original.compare_tensor(torch, a, b, atol=t[group + "_atol"], rtol=t[group + "_rtol"])
    result = {
        "logits": comparison(hybrid["logits"], base["logits"], "logits"),
        "loss_absolute_difference": abs(hybrid["loss"] - base["loss"]),
        "input_gradient": comparison(hybrid["input_gradient"], base["input_gradient"], "gradient"),
        "parameter_gradients": summarize_comparisons({n: comparison(hybrid["gradients"][n], b, "gradient") for n, b in base["gradients"].items()}),
        "next_parameters": summarize_comparisons({n: comparison(hybrid["parameters"][n], b, "one_step_parameter") for n, b in base["parameters"].items()}),
        "finite": all(all(c["finite"].values()) for c in captured.values()),
        "optimizer_steps_match": base["optimizer_steps"] == hybrid["optimizer_steps"],
        "live_state_before_sha256": before, "live_state_after_sha256": after,
        "isolation_passed": before == after,
    }
    result["passed"] = (result["isolation_passed"] and result["finite"] and result["optimizer_steps_match"]
        and result["logits"]["passed"] and result["input_gradient"]["passed"]
        and result["parameter_gradients"]["passed"] and result["next_parameters"]["passed"]
        and result["loss_absolute_difference"] <= t["loss_abs"])
    return result


def checker_controls(torch, original, device):
    baseline = torch.tensor([0.25, -0.5, 1.0], device=device)
    controls = {}
    for group, name in [("gradient", "wrong_gradient"), ("one_step_parameter", "wrong_update"), ("logits", "wrong_logit")]:
        t = original.THRESHOLDS
        good = original.compare_tensor(torch, baseline, baseline.clone(), atol=t[group + "_atol"], rtol=t[group + "_rtol"])
        bad = original.compare_tensor(torch, baseline + 0.1, baseline, atol=t[group + "_atol"], rtol=t[group + "_rtol"])
        controls[name] = {"identical_passed": good["passed"], "mutant_rejected": not bad["passed"]}
    nonfinite = baseline.clone(); nonfinite[0] = float("nan")
    check = original.compare_tensor(torch, nonfinite, baseline, atol=5e-6, rtol=3e-3)
    controls["nonfinite"] = {"mutant_rejected": not check["passed"]}
    return {"cases": controls, "passed": all(all(v.values()) for v in controls.values())}


def isolation_selftest(torch, original):
    """Exercise stateful AdamW copies and existing live gradients on the CPU."""
    device = torch.device("cpu")
    Model = original.build_model_class(torch)
    model = Model(lambda a: torch.softmax(a, dim=-1))
    opt = original.optimizer(torch, model)
    x,y = original.make_dataset(torch,4,8,99173)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model(x),y).backward();opt.step()
    result = same_state_probe(torch,original,Model,lambda a:torch.softmax(a,dim=-1),model,opt,x,y,device)
    result["checks_nonempty_momentum"] = bool(opt.state) and all(float(s["step"].item())==3 for s in opt.state.values())
    result["checks_existing_live_gradients"] = all(p.grad is not None for p in model.parameters())
    result["passed"] = result["passed"] and result["checks_nonempty_momentum"] and result["checks_existing_live_gradients"]
    return result


def run_case(torch, original, runtime, Model, softmax, sequence, seed, ordinal, report, report_path, deadline):
    device = torch.device("cuda", runtime.device)
    p = original.PROTOCOL
    data_seed = seed * 1000 + sequence
    x, y = original.make_dataset(torch, p["train_examples"], sequence, data_seed)
    test_x, test_y = original.make_dataset(torch, p["heldout_examples"], sequence, data_seed + 1000000)
    generator = torch.Generator(device="cpu").manual_seed(data_seed + 3000000)
    indices = torch.randint(0, len(y), (PROTOCOL["steps"], 32), generator=generator)
    torch.manual_seed(data_seed + 4000000)
    initial = Model(lambda a: torch.softmax(a, dim=-1))
    state = copy.deepcopy(initial.state_dict())
    row = {"sequence": sequence, "seed": seed, "status": "running", "probes": [],
           "hashes": {"train_inputs": original.tensor_hash(x), "train_labels": original.tensor_hash(y),
                      "batch_indices": original.tensor_hash(indices), "initial_state": original.state_hash(state)},
           "losses": {"pytorch": [], "hybrid": []}, "final_heldout": {}}
    report["runs"].append(row)
    x, y, indices, test_x, test_y = [a.to(device) for a in (x, y, indices, test_x, test_y)]
    models, optimizers = {}, {}
    for arm in PROTOCOL["live_trajectories"]:
        models[arm] = Model(softmax if arm == "hybrid" else lambda a: torch.softmax(a, dim=-1)).to(device)
        models[arm].load_state_dict(state)
        optimizers[arm] = original.optimizer(torch, models[arm])
    del initial, state
    for completed in PROTOCOL["probe_steps"]:
        if time.monotonic() > deadline:
            raise TimeoutError("Declared diagnostic deadline reached; preserve partial receipt")
        next_index = min(completed, PROTOCOL["steps"] - 1)
        batch_x, batch_y = x.index_select(0, indices[next_index]), y.index_select(0, indices[next_index])
        for arm in PROTOCOL["live_trajectories"]:
            probe = same_state_probe(torch, original, Model, softmax, models[arm], optimizers[arm], batch_x, batch_y, device)
            row["probes"].append({"step": completed, "source_trajectory": arm, **probe})
            if not probe["isolation_passed"]:
                raise RuntimeError("Probe perturbed live training state; no further training")
        save_json(report_path, report)
        if completed == PROTOCOL["steps"]:
            break
        arms = ["pytorch", "hybrid"] if (completed // 16 + ordinal) % 2 == 0 else ["hybrid", "pytorch"]
        for arm in arms:
            model, opt = models[arm], optimizers[arm]
            for step in range(completed, completed + 16):
                opt.zero_grad(set_to_none=True)
                logits = model(x.index_select(0, indices[step]))
                loss = torch.nn.functional.cross_entropy(logits, y.index_select(0, indices[step]))
                loss.backward(); opt.step()
                value = float(loss.item())
                if not math.isfinite(value): raise RuntimeError("Nonfinite live loss")
                row["losses"][arm].append(value)
    for arm in PROTOCOL["live_trajectories"]:
        row["final_heldout"][arm] = original.evaluate(torch, models[arm], test_x, test_y, device, PROTOCOL["steps"])
    del models, optimizers, x, y, indices, test_x, test_y
    row["local_parity_passed"] = all(a["passed"] for a in row["probes"])
    row["free_running_mean_absolute_loss_difference"] = statistics.mean(abs(a-b) for a,b in zip(row["losses"]["pytorch"],row["losses"]["hybrid"]))
    row["status"] = "local_parity_passed" if row["local_parity_passed"] else "local_parity_failed"
    save_json(report_path, report)
    print(json.dumps({"sequence": sequence,"seed":seed,"status":row["status"],"probes":len(row["probes"]),"trajectory_mean_loss_difference":row["free_running_mean_absolute_loss_difference"]}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", type=Path, required=True)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--deadline-seconds", type=int, default=600)
    args = ap.parse_args()
    source = args.source_dir.resolve()
    for name, expected in ORIGINAL_HASHES.items():
        if digest_file(source / name) != expected: raise ValueError("Original source hash mismatch: " + name)
    sys.path.insert(0, str(source))
    import train_attention_hybrid_extended as original
    from rattle_softmax_autograd import RattleSoftmaxRuntime, make_softmax_function, verify_inputs
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=False)
    report_path = out / "paired_state_report.json"
    report = {"protocol": PROTOCOL, "status":"running", "runs":[],"errors":[],
              "sources": {"original":ORIGINAL_HASHES, "diagnostic":digest_file(__file__)},
              "original_thresholds":original.THRESHOLDS, "started_unix":time.time(),
              "runtime_closed":False, "original_qualification":"failed; unchanged", "combined_speed_index":None}
    save_json(out / "protocol_before_execution.json",report)
    save_json(report_path,report)
    runtime = None
    began = time.monotonic()
    try:
        _, report["input_provenance"] = verify_inputs(args.input_dir)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        report["isolation_selftest"]=isolation_selftest(torch,original)
        if not report["isolation_selftest"]["passed"]:raise RuntimeError("Stateful CPU isolation self-test failed")
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.cuda.set_device(0); torch.cuda.init(); torch.empty(1,device="cuda"); torch.cuda.synchronize()
        device=torch.device("cuda",0)
        props=torch.cuda.get_device_properties(0)
        report["environment"]={"python":sys.version,"torch":str(torch.__version__),"cuda":torch.version.cuda,
                               "gpu":props.name,"compute_capability":[props.major,props.minor],"gpu_before":original.gpu_snapshot()}
        runtime=RattleSoftmaxRuntime(args.input_dir,torch,device=0)
        softmax=make_softmax_function(torch,runtime)
        report["checker_controls"]=checker_controls(torch,original,device)
        if not report["checker_controls"]["passed"]:raise RuntimeError("Checker controls failed")
        Model=original.build_model_class(torch)
        for ordinal,(sequence,seed) in enumerate((s,d) for s in PROTOCOL["cases"] for d in PROTOCOL["seeds"]):
            run_case(torch,original,runtime,Model,softmax,sequence,seed,ordinal,report,report_path,began+args.deadline_seconds)
        probes=[p for r in report["runs"] for p in r["probes"]]
        report["summary"]={"runs":len(report["runs"]),"probes":len(probes),"local_passed":sum(p["passed"] for p in probes),
                           "isolation_passed":sum(p["isolation_passed"] for p in probes),
                           "maximum_same_state_loss_difference":max(p["loss_absolute_difference"] for p in probes)}
        report["status"]="passed" if all(p["passed"] for p in probes) and len(probes)==594 else "failed"
    except Exception as error:
        report["status"]="error";report["errors"].append({"type":type(error).__name__,"message":str(error),"traceback":traceback.format_exc()})
    finally:
        if runtime is not None:
            report["rattle_launch_counts"]=runtime.launch_counts
            try: runtime.close();report["runtime_closed"]=True
            except Exception as error:report["errors"].append({"close":str(error)})
        report["wall_seconds"]=time.monotonic()-began;report["finished_unix"]=time.time()
        save_json(report_path,report)
    print(json.dumps({"status":report["status"],"summary":report.get("summary"),"errors":report["errors"]}),flush=True)
    return 0 if report["status"]=="passed" else 1


if __name__=="__main__":
    raise SystemExit(main())
