#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only check of the extended experiment's schedule, labels, and initialization."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def validate(expected_runs):
    import torch
    import train_attention_hybrid as original
    import train_attention_hybrid_extended as extended
    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("This validator must not initialize CUDA")
    protocol_equal = {key: original.PROTOCOL[key] == extended.PROTOCOL[key]
                      for key in original.PROTOCOL if key not in ("schema", "steps", "heldout_checkpoints", "index")}
    runs = []
    for case in original.PROTOCOL["cases"]:
        n, b = case["sequence"], case["batch"]
        for seed in original.PROTOCOL["seeds"]:
            data_seed = seed * 1000 + n
            checks, hashes = {}, {}
            for split, count, offset in (("train", 2048, 0), ("heldout", 512, 1000000)):
                old_x, old_y = original.make_dataset(torch, count, n, data_seed + offset)
                new_x, new_y = extended.make_dataset(torch, count, n, data_seed + offset)
                checks[f"{split}_inputs_identical"] = bool(torch.equal(old_x, new_x))
                checks[f"{split}_labels_identical"] = bool(torch.equal(old_y, new_y))
                positions = new_x[:, :, 4].argmax(1)
                derived = new_x[torch.arange(count), positions, :4].argmax(-1)
                checks[f"{split}_labels_derived_from_marked_token"] = bool(torch.equal(derived, new_y))
                checks[f"{split}_exactly_one_nonquery_marker"] = bool(((new_x[:, :, 4] == 4.0).sum(1) == 1).all().item()) and bool((positions > 0).all().item())
                checks[f"{split}_balanced_four_classes"] = torch.bincount(new_y, minlength=4).tolist() == [count // 4] * 4
                hashes[f"{split}_inputs"] = extended.tensor_hash(new_x)
                hashes[f"{split}_labels"] = extended.tensor_hash(new_y)
                if split == "train":
                    train_y, derived_y = new_y, derived
            old_indices = torch.randint(0, 2048, (192, b), generator=torch.Generator(device="cpu").manual_seed(data_seed + 3000000))
            new_indices = torch.randint(0, 2048, (512, b), generator=torch.Generator(device="cpu").manual_seed(data_seed + 3000000))
            checks["first_192_batch_indices_identical"] = bool(torch.equal(old_indices, new_indices[:192]))
            checks["first_192_batch_labels_api_derived"] = bool(torch.equal(train_y[old_indices], derived_y[new_indices[:192]]))
            hashes["batch_indices"] = original.tensor_hash(old_indices)
            hashes["extended_first_192_batch_indices"] = extended.tensor_hash(new_indices[:192])
            hashes["extended_all_512_batch_indices"] = extended.tensor_hash(new_indices)
            shuffled = train_y[torch.randperm(len(train_y), generator=torch.Generator(device="cpu").manual_seed(data_seed + 2000000))]
            checks["shuffled_labels_preserve_distribution"] = torch.equal(torch.sort(train_y).values, torch.sort(shuffled).values)
            checks["shuffled_labels_change_association"] = not torch.equal(train_y, shuffled)
            hashes["shuffled_train_labels"] = extended.tensor_hash(shuffled)
            torch.manual_seed(data_seed + 4000000)
            old_model = original.build_model_class(torch)(lambda a: torch.softmax(a, dim=-1))
            torch.manual_seed(data_seed + 4000000)
            new_model = extended.build_model_class(torch)(lambda a: torch.softmax(a, dim=-1))
            old_state, new_state = old_model.state_dict(), new_model.state_dict()
            checks["same_initial_state"] = original.state_hash(old_state) == extended.state_hash(new_state)
            hashes["initial_state"] = extended.state_hash(new_state)
            expected = next(row for row in expected_runs if row["case"] == case and row["seed"] == seed)
            for name, digest in expected["hashes"].items():
                checks[f"original_physical_receipt_{name}_matches"] = hashes[name] == digest
            runs.append({"case": case, "seed": seed, "checks": checks, "hashes": hashes,
                         "passed": all(checks.values())})
    cuda_uninitialized = not torch.cuda.is_initialized()
    total = len(protocol_equal) + sum(len(row["checks"]) for row in runs) + 1
    passed = sum(protocol_equal.values()) + sum(sum(row["checks"].values()) for row in runs) + int(cuda_uninitialized)
    return {"schema": "rattle-hybrid-extension-cpu-validation-v1", "scope": "CPU PyTorch only; no CUDA initialization or GPU execution",
            "torch_version": str(torch.__version__), "protocol_unchanged_checks": protocol_equal,
            "cuda_uninitialized_after": cuda_uninitialized, "total": total, "passed": passed,
            "all_passed": passed == total, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-receipt", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    raw = args.original_receipt.read_bytes()
    expected = "df64255c67b8586da50748dc7ccc3c28e0caa65ecdca1c32d4b3ff4def9b43a8"
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError("Original physical receipt hash differs")
    result = validate(json.loads(raw)["runs"])
    result["original_receipt_sha256"] = expected
    root = Path(__file__).resolve().parent
    result["source_sha256"] = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                               for name in ("train_attention_hybrid.py", "train_attention_hybrid_extended.py", "validate_extension_cpu.py")}
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("total", "passed", "all_passed", "torch_version", "cuda_uninitialized_after")}, indent=2))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
