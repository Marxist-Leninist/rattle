"""Optional bridge to the already-qualified, corrected SM75 Rattle mixer.

No CUDA context, download, build, or launch occurs on import. Supply the qualified
Driver from lastkv_gpu_qualification/verify_gpu_lastkv.py explicitly. This bridge
does not broaden that primitive's device/domain/proof claims.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess

import torch

from mechanisms import _same_state, beta_value

EMITTER_SHA256 = "d201f52784ed815a8c7e6b06ea9ed1fbe2ca0e1b6db97f5d4dd0090e59660992"
CUBIN_SHA256 = "e7bf2d251cf4696a7b612fae096b02d8da005a4a78ef62ac9ca7947328c10150"


def verify_emitter(path: str | Path) -> dict:
    """Read/hash before executing the exact approved host emitter, without CUDA."""
    p = Path(path)
    emitter_hash = hashlib.sha256(p.read_bytes()).hexdigest()
    if emitter_hash != EMITTER_SHA256:
        raise ValueError("unqualified emitter hash")
    result = subprocess.run([str(p)], input=b"\x04", capture_output=True, timeout=10, check=True)
    cubin_hash = hashlib.sha256(result.stdout).hexdigest()
    if cubin_hash != CUBIN_SHA256:
        raise ValueError("corrected mode-4 cubin hash mismatch")
    return {"emitter_sha256": emitter_hash, "cubin_sha256": cubin_hash,
            "cubin_bytes": len(result.stdout), "gpu_launched": False}


class _MixAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, preloop, beta, backend):
        ctx.beta = beta
        return backend.forward_tensor(state, preloop, beta)

    @staticmethod
    def backward(ctx, gradient):
        # Ordinary floating-point autodiff convention for a linear mix. This is
        # analytical Python/Torch backward, not a Rattle theorem of differentiation.
        return gradient * (1.0 - ctx.beta), gradient * ctx.beta, None, None


class QualifiedRattleBeta:
    """Strict opt-in native forward; no fallback or signed-delta native use."""

    @classmethod
    def from_driver_factory(cls, factory, *, device_index=None):
        """Construct and bind the qualified Driver in one explicit CUDA context.

        The factory must load its modules synchronously in the current device.
        Existing drivers with unknown load context are deliberately not adopted.
        """
        target = torch.cuda.current_device() if device_index is None else device_index
        if type(target) is not int or target < 0:
            raise ValueError("a nonnegative CUDA device index is required")
        with torch.cuda.device(target):
            driver = factory()
            driver._rattle_beta_load_device = target
            return cls(driver)

    def __init__(self, qualified_driver):
        if qualified_driver.hashes.get("4") != CUBIN_SHA256:
            raise ValueError("corrected mode-4 qualification required")
        if qualified_driver.receipt.get("emitter_sha256") != EMITTER_SHA256:
            raise ValueError("qualified emitter receipt required")
        load_device = getattr(qualified_driver, "_rattle_beta_load_device", None)
        if type(load_device) is not int or load_device < 0:
            raise ValueError("driver load context unknown; use from_driver_factory")
        self.driver = qualified_driver
        self.device_index = load_device

    def forward_tensor(self, state, preloop, beta):
        _same_state(state, preloop)
        beta = beta_value(beta)
        if state.dtype != torch.float32 or state.device.type != "cuda":
            raise ValueError("native beta mixing requires CUDA FP32")
        if state.device.index != self.device_index:
            raise ValueError("state must use the driver's initialized CUDA device")
        if not state.is_contiguous() or not preloop.is_contiguous() or state.numel() == 0:
            raise ValueError("native beta mixing requires nonempty contiguous states")
        if torch.cuda.get_device_capability(state.device) != (7, 5):
            raise ValueError("only the qualified SM75 device architecture is supported")
        # The qualified driver validates finite data and launch bounds, then runs
        # RN(RN(state*(1-beta)) + RN(preloop*beta)), with separate FP32 operations.
        with torch.cuda.device(state.device):
            output = torch.empty_like(state)
            self.driver.prepare(state, preloop, output, 1.0 - beta, beta, name="4")()
        return output

    def mix(self, state, preloop, beta):
        _same_state(state, preloop)
        return _MixAutograd.apply(state, preloop, beta_value(beta), self)
