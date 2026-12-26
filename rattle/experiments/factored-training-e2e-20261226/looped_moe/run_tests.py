"""CPU-only numerical/gradient/mask suite and machine-readable receipt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import unittest

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emitter", help="optional exact already-qualified host emitter; no CUDA launch")
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(1)
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).parent), pattern="test_mechanisms.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    files = sorted(Path(__file__).parent.glob("*.py")) + [Path(__file__).with_name("matched_controls.json")]
    receipt = {
        "status": "pass" if result.wasSuccessful() else "fail",
        "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "skips": len(result.skipped), "elapsed_seconds": time.perf_counter() - started,
        "python": platform.python_version(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
        "device": "cpu", "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "new_gpu_jobs": 0, "training_runs": 0, "quality_or_throughput_winner_claim": False,
        "scope": "Numerical, gradient, visibility, recurrence and config contracts; not model-quality reproduction",
        "native_backward_test": "reference-forward CPU gradcheck only; no gradient theorem",
    }
    if args.emitter:
        from rattle_beta import verify_emitter
        receipt["native_emitter_preflight"] = verify_emitter(args.emitter)
    Path(__file__).with_name("test_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
