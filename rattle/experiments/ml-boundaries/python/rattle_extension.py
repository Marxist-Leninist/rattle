"""Bounded CPU uint8 adapter for the local Rattle scale-byte experiment."""
from pathlib import Path
import subprocess
import sys

MAX_INPUT_BYTES = 65536


def scale_bytes(payload: bytes, executable: str | Path) -> bytes:
    """Return a little-endian u16 for each input byte, equal to four times it."""
    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes")
    if len(payload) > MAX_INPUT_BYTES:
        raise ValueError("input exceeds 65536 bytes")
    worker = Path(executable).resolve(strict=True)
    proc = subprocess.run([str(worker)], input=payload, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, check=False, timeout=5,
                          env={}, close_fds=True)
    if proc.returncode or len(proc.stdout) != 2 * len(payload):
        raise RuntimeError("Rattle worker failed or returned an invalid length")
    return proc.stdout


def scale_tensor(tensor, executable):
    """PyTorch adapter for CPU uint8 tensors; returns int16 and preserves shape."""
    import torch

    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8:
        raise TypeError("expected a PyTorch uint8 tensor")
    if tensor.device.type != "cpu" or tensor.layout != torch.strided:
        raise ValueError("expected a strided CPU tensor")
    if tensor.numel() > MAX_INPUT_BYTES:
        raise ValueError("input exceeds 65536 elements")
    if sys.byteorder != "little":
        raise RuntimeError("the tensor adapter requires a little-endian host")
    if tensor.numel() == 0:
        return torch.empty(tuple(tensor.shape), dtype=torch.int16)
    result = scale_bytes(tensor.contiguous().numpy().tobytes(order="C"), executable)
    # frombuffer keeps the owning buffer alive; no borrowed extension pointer.
    return torch.frombuffer(bytearray(result), dtype=torch.int16).reshape(tensor.shape)
