"""Isolated looped-model mechanisms, not a reproduction of Hux's training run.

Boolean attention masks use True for an allowed key. Window size includes the
query token. A loop reuses the same block objects; all recurrent state belongs
to one forward call, so separate requests cannot inherit another request's delta.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Optional, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AttentionPattern:
    """Our configurable interpretation of three local layers per global layer.

    Hux reports the ratio and 1024-token window, but not the global-layer phase.
    Layer indices are positions in the shared core, reset for each loop pass.
    """

    window_size: Optional[int] = None
    global_period: int = 4
    global_offset: int = 3

    def __post_init__(self):
        if self.window_size is not None and (
            type(self.window_size) is not int or self.window_size < 1
        ):
            raise ValueError("window_size must be a positive integer or None")
        if type(self.global_period) is not int or self.global_period < 1:
            raise ValueError("global_period must be a positive integer")
        if type(self.global_offset) is not int or not 0 <= self.global_offset < self.global_period:
            raise ValueError("global_offset must lie within the period")

    def layer_window(self, layer_index: int) -> Optional[int]:
        if type(layer_index) is not int or layer_index < 0:
            raise ValueError("layer_index must be a nonnegative integer")
        if layer_index % self.global_period == self.global_offset:
            return None
        return self.window_size


def _positions(values: Tensor, name: str) -> Tensor:
    if values.ndim != 1 or values.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be a one-dimensional integer tensor")
    if values.numel() == 0 or bool((values < 0).any()):
        raise ValueError(f"{name} must be nonempty and nonnegative")
    if bool((values[1:] <= values[:-1]).any()):
        raise ValueError(f"{name} must be strictly increasing")
    return values


def causal_window_mask(
    query_positions: Tensor,
    key_positions: Tensor,
    *,
    window_size: Optional[int] = None,
    query_documents: Optional[Tensor] = None,
    key_documents: Optional[Tensor] = None,
) -> Tensor:
    """Return [queries, keys] visibility for prefill or offset KV decoding.

    Positions must be absolute within the supplied stream. For packed documents,
    pass matching document IDs to exclude keys from other documents. Reused IDs
    deliberately mean the same document; the caller owns ID uniqueness. No dense
    mask allocation here implies a sparse/fused attention speedup.
    """
    q = _positions(query_positions, "query_positions")
    k = _positions(key_positions, "key_positions")
    if q.device != k.device:
        raise ValueError("positions must share a device")
    if window_size is not None and (type(window_size) is not int or window_size < 1):
        raise ValueError("window_size must be a positive integer or None")
    distance = q[:, None] - k[None, :]
    allowed = distance >= 0
    if window_size is not None:
        allowed = allowed & (distance < window_size)
    if (query_documents is None) != (key_documents is None):
        raise ValueError("both document ID tensors are required")
    if query_documents is not None:
        for ids, pos in ((query_documents, q), (key_documents, k)):
            if ids.ndim != 1 or ids.shape != pos.shape or ids.device != pos.device:
                raise ValueError("document IDs must match their positions")
            if ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("document IDs must be integers")
        allowed = allowed & (query_documents[:, None] == key_documents[None, :])
    if not bool(allowed.any(dim=-1).all()):
        raise ValueError("every query requires at least one visible key")
    return allowed


def masked_attention(q: Tensor, k: Tensor, v: Tensor, allowed: Tensor) -> Tensor:
    """Reference-compatible SDPA; explicit mask, no dropout, no implicit causal flag.

    Inputs have shape [..., queries/keys, width]. The mask may be [Q,K] or
    broadcast across their leading dimensions. Backend speed is not guaranteed.
    """
    if q.ndim < 2 or k.ndim < 2 or v.ndim < 2:
        raise ValueError("attention inputs require sequence and feature dimensions")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("attention dimensions do not match")
    if allowed.dtype != torch.bool or allowed.shape[-2:] != (q.shape[-2], k.shape[-2]):
        raise ValueError("boolean mask must cover the query/key dimensions")
    if not bool(allowed.any(dim=-1).all()):
        raise ValueError("all-masked attention row")
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0, is_causal=False)


def beta_value(beta: Real) -> float:
    if isinstance(beta, bool) or not isinstance(beta, Real):
        raise ValueError("beta must be a constant real scalar")
    value = float(beta)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("beta must be finite and in [0,1]")
    return value


def _same_state(state: Tensor, preloop: Tensor):
    if state.shape != preloop.shape or state.dtype != preloop.dtype or state.device != preloop.device:
        raise ValueError("state tensors must have identical shape, dtype and device")
    if not state.is_floating_point():
        raise ValueError("floating-point states required")


def beta_mix(state: Tensor, preloop: Tensor, beta: Real = 0.25, *, backend=None) -> Tensor:
    """Convex reinjection before each pass; the fixed pre-loop tensor stays attached.

    The normalized formula and placement are explicit local choices. They are not
    claimed to recover every detail of the unpublished 404M training recipe.
    An optional backend must implement mix(state, preloop, constant_beta).
    """
    _same_state(state, preloop)
    b = beta_value(beta)
    if backend is not None:
        return backend.mix(state, preloop, b)
    return state * (1.0 - b) + preloop * b


class StateDeltaRouter(nn.Module):
    """Shared bias-free logits W*x + D*(x-previous_same_block_input).

    A missing previous input means zero delta on the first pass. Previous state
    is attached by default. Zero D initialization makes the initial logits match
    a state-only router with the same W; it is a local control choice, not a claim
    about the author's initialization. No loop counter or per-pass parameter exists.
    """

    def __init__(self, hidden_size: int, routed_experts: int, *, use_delta: bool = True,
                 detach_previous: bool = False, device=None, dtype=None):
        super().__init__()
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if type(routed_experts) is not int or routed_experts < 1:
            raise ValueError("routed_experts must be positive")
        self.state = nn.Linear(hidden_size, routed_experts, bias=False, device=device, dtype=dtype)
        self.delta = (nn.Linear(hidden_size, routed_experts, bias=False, device=device, dtype=dtype)
                      if use_delta else None)
        if self.delta is not None:
            nn.init.zeros_(self.delta.weight)
        self.detach_previous = bool(detach_previous)

    def forward(self, state: Tensor, previous_state: Optional[Tensor] = None) -> Tensor:
        if previous_state is not None:
            _same_state(state, previous_state)
        logits = self.state(state)
        if self.delta is not None:
            if previous_state is None:
                delta = torch.zeros_like(state)
            else:
                previous = previous_state.detach() if self.detach_previous else previous_state
                delta = state - previous
            logits = logits + self.delta(delta)
        return logits

    def select(self, state: Tensor, previous_state: Optional[Tensor], top_k: int):
        if type(top_k) is not int or not 1 <= top_k <= self.state.out_features:
            raise ValueError("top_k outside the routed-expert range")
        values, indices = self(state, previous_state).topk(top_k, dim=-1)
        return indices, values.softmax(dim=-1)


class SharedLoopCore(nn.Module):
    """Call-local recurrence over caller-supplied reusable block implementations.

    Each block implements forward(x, *, previous_state, attention_mask, top_k).
    Each previous_state is that same block's input from the immediately preceding
    pass. It includes the current reinjection/earlier-block transformations.
    Pass counts and expert schedules change compute but never construct parameters.
    Differentiable snapshots isolate fixed pre-loop/history values from a block's
    storage mutations. Blocks must still be autograd-safe internally; cloning
    cannot repair an invalid in-place operation on a value saved inside a block.
    """

    def __init__(self, blocks: Sequence[nn.Module], *, pattern: AttentionPattern = AttentionPattern(),
                 beta: Real = 0.0, mix_backend=None):
        super().__init__()
        if not blocks:
            raise ValueError("at least one shared block is required")
        self.blocks = nn.ModuleList(blocks)
        self.pattern = pattern
        self.beta = beta_value(beta)
        self.mix_backend = mix_backend

    def forward(self, state: Tensor, *, passes: int, top_k: int | Sequence[int] = 2,
                positions: Optional[Tensor] = None, documents: Optional[Tensor] = None) -> Tensor:
        if type(passes) is not int or passes < 1:
            raise ValueError("passes must be a positive integer")
        if state.ndim < 2:
            raise ValueError("state must include sequence and feature dimensions")
        schedule = [top_k] * passes if type(top_k) is int else list(top_k)
        if len(schedule) != passes or any(type(k) is not int or k < 1 for k in schedule):
            raise ValueError("one positive integer top_k is required per pass")
        if positions is None:
            positions = torch.arange(state.shape[-2], device=state.device)
        if positions.shape != (state.shape[-2],) or positions.device != state.device:
            raise ValueError("positions must match the state sequence")
        # Same positions across batch entries; differing packed-document layouts
        # should call the primitive with per-example masks in their own block.
        masks = [causal_window_mask(positions, positions,
                                    window_size=self.pattern.layer_window(i),
                                    query_documents=documents, key_documents=documents)
                 for i in range(len(self.blocks))]
        preloop = state.clone()
        state = state.clone()
        previous_inputs = [None] * len(self.blocks)
        for pass_index in range(passes):
            # At pass zero state and preloop are identical: skip the algebraic
            # identity, avoiding an unnecessary launch and FP roundoff drift.
            if pass_index:
                state = beta_mix(state, preloop, self.beta, backend=self.mix_backend)
            for i, block in enumerate(self.blocks):
                # Retain the pre-call value; give the block separate storage so
                # it cannot mutate another block's saved autograd output.
                block_input = state
                previous = previous_inputs[i]
                previous_for_call = None if previous is None else previous.clone()
                state = block(state.clone(), previous_state=previous_for_call,
                              attention_mask=masks[i], top_k=schedule[pass_index])
                previous_inputs[i] = block_input
        return state
