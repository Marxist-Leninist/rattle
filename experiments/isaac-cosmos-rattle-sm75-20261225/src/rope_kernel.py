# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""3D rotary position embedding with pure-PyTorch fallback when Triton is unavailable."""

from __future__ import annotations

import torch
from torch import Tensor


def apply_rotary_pos_emb(
    x: Tensor,
    freqs: Tensor,
    interleaved: bool = False,
    inplace: bool = True,
    block_s: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> Tensor:
    if x.dim() != 4:
        raise ValueError(f"x must be 4D [B, S, H, D]; got {tuple(x.shape)}.")
    if freqs.dim() != 4:
        raise ValueError(f"freqs must be 4D [S, 1, 1, D]; got {tuple(freqs.shape)}.")
    if x.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise NotImplementedError(f"apply_rotary_pos_emb does not support fp8 inputs (got {x.dtype}).")
    B, S, H, D = x.shape
    if D % 2 != 0:
        raise ValueError(f"head_dim must be even; got {D}.")
    if freqs.shape[0] != S:
        raise ValueError(f"freqs[0]={freqs.shape[0]} must match x.shape[1]={S}.")
    if freqs.shape[-1] != D:
        raise ValueError(f"freqs last-dim must equal head_dim ({D}); got {freqs.shape[-1]}.")

    out = x if inplace else x.clone()
    if B == 0 or S == 0 or H == 0:
        return out

    D_half = D // 2
    f = freqs[:, 0, 0, ::2] if interleaved else freqs[:, 0, 0, :D_half]
    f32 = f.to(dtype=torch.float32)
    cos_t = torch.cos(f32).to(dtype=out.dtype)[None, :, None, :]
    sin_t = torch.sin(f32).to(dtype=out.dtype)[None, :, None, :]
    if interleaved:
        a = out[..., 0::2].clone()
        b = out[..., 1::2].clone()
        out[..., 0::2] = a * cos_t - b * sin_t
        out[..., 1::2] = b * cos_t + a * sin_t
    else:
        a = out[..., :D_half].clone()
        b = out[..., D_half:].clone()
        out[..., :D_half] = a * cos_t - b * sin_t
        out[..., D_half:] = b * cos_t + a * sin_t
    return out


__all__ = ["apply_rotary_pos_emb"]
