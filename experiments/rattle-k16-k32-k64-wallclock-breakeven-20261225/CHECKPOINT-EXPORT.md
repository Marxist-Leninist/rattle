# Future checkpoint-export protocol (not run)
Use exact original commit ffbd7fcf8fbcc02209b639fb0f4ad8d257c3ed78. Make a separate, explicitly named rerun directory and publication. Do not overwrite the original results or retroactively identify rerun tensors as original. Before launching, verify resource budget, target hardware, frozen split hashes and library/cubin hashes. Keep original seeds, arm build, optimizer, probes, clocks and all negative arms. Record exact actual train steps and wall-clock, including probe/teacher clocks separately. Export only model state; no optimizer or RNG unless separately requested. Add model-only save after test scoring and before the load of best_state; then save best_state immediately after load. Teacher should be saved after evaluation/freeze, before returning. Export files with unique arm/seed/final-or-devbest labels and sidecar SHA256, bytes, model config and selected DEV step. Include teacher actual training step count and evaluation seed in manifest.
 
Illustrative unexecuted helper for a trusted, isolated rerun with safetensors installed:
```python
from safetensors.torch import save_file, load_file
import hashlib, json, pathlib, os
def export_state(model, dest, metadata):
    dest = pathlib.Path(dest)
    assert not dest.exists()
    state = {k: v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()}
    tmp = dest.with_suffix(".tmp.safetensors")
    assert not tmp.exists()
    save_file(state, str(tmp))
    restored = load_file(str(tmp), device="cpu")
    assert set(restored) == set(state)
    assert all(restored[k].dtype == state[k].dtype and restored[k].shape == state[k].shape
               and torch.equal(restored[k], state[k]) for k in state)
    # no overwrite; link requires same filesystem
    os.link(tmp, dest)
    tmp.unlink()
    meta = dict(metadata, status="separate-rerun", bytes=dest.stat().st_size,
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    with dest.with_suffix(".json").open("x") as f:
        json.dump(meta, f, indent=2)
```
For genuine reproducibility, instantiate a fresh identical model via build_arm_model and strict-load the saved state (teacher via exact StandardARLM constructor); independently repeat the held-out test with pinned batches and seed. Compare score and generation under the same configured stochastic policy, report any difference. Preserve verified artifacts off-node before cleanup. This is a preparation recipe, not a claim that rerun weights exist or that the helper has been executed. 
