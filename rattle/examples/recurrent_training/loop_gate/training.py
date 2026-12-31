# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional PyTorch reference for a shared recurrent block, trained at multiple exits.

The Rattle contracts describe integer arithmetic and decisions. This module
tests the related floating point operations separately. No GPU is required.
"""
import math
import torch


def channel_logits(scalar_logits, width):
    """Expand one logit per recurrent visit into independent, trainable channels."""
    if (scalar_logits.ndim != 1 or not scalar_logits.numel() or not scalar_logits.is_floating_point()
            or type(width) is not int or width <= 0 or not torch.isfinite(scalar_logits).all()):
        raise ValueError("expected a finite vector of logits and a positive width")
    x = scalar_logits.detach().float().unsqueeze(1).expand(-1, width).clone()
    return torch.nn.Parameter(x)


def mix(previous, proposal, logit):
    """Apply a scalar or channel-wise gate in FP32, with no clamp in the gradient path."""
    if (previous.shape != proposal.shape or not previous.numel()
            or previous.ndim == 0 or previous.dtype != proposal.dtype
            or previous.device != proposal.device or previous.device != logit.device
            or logit.shape not in ((), (previous.shape[-1],))
            or not previous.is_floating_point() or logit.dtype != torch.float32):
        raise ValueError("expected matching states and one FP32 logit per channel or a scalar")
    x = previous.float()
    return torch.addcmul(x, proposal.float() - x, logit.tanh()).to(previous.dtype)


def multi_exit_loss(terms, weights, token_weights):
    """Average exit losses with the same token mask at every exit.

    terms has shape [exits, batch, tokens]. Put finite, nonnegative weights
    on tokens. An ignored token may have nonfinite loss, never a nonfinite weight.
    """
    if (terms.ndim != 3 or not terms.numel() or not terms.is_floating_point()
            or weights.shape != (terms.shape[0],) or token_weights.shape != terms.shape[1:]
            or any(t.device != terms.device or t.requires_grad for t in (weights, token_weights))):
        raise ValueError("expected fixed weights, one per exit and one per token")
    w, t = weights.float(), token_weights.float()
    for v in (w, t):
        if not torch.isfinite(v).all() or (v < 0).any() or not 0 < v.sum() < math.inf:
            raise ValueError("expected finite, nonnegative weights with positive total")
    keep = (t[None] > 0) & (w[:, None, None] > 0)
    active = torch.where(keep, terms.float(), 0.)
    if not torch.isfinite(active).all():
        raise ValueError("nonfinite loss at active exit and token")
    per_exit = (active * (t / t.sum())).sum(dim=(1, 2))
    return torch.dot(w / w.sum(), per_exit)


@torch.no_grad()
def project_after_step_(logits, first_moment, gradient, exposed, *, lower=0.06, upper=0.65):
    """Project the optimiser's FP32 logits and remove only conflicting momentum.

    Call this after the optimiser step. Pass one flag per slot, or one per
    channel. An inactive slot is still projected if its old momentum moves it.
    The caller retains the second moment, step counter and parameter group.
    The return values are the lower hits, upper hits and cleared moment mask.
    """
    if (any(type(x) not in (float, int) for x in (lower, upper)) or not 0 <= lower <= upper < 1
            or logits.ndim not in (1, 2) or not logits.numel()):
        raise ValueError("invalid interval or empty gate tensor")
    tensors = (logits, first_moment, gradient)
    if any(x.shape != logits.shape or x.dtype != torch.float32 or x.device != logits.device
           or not x.is_contiguous() or not torch.isfinite(x).all() for x in tensors):
        raise ValueError("finite contiguous FP32 state required")
    if len({x.untyped_storage().data_ptr() for x in tensors}) != 3:
        raise ValueError("use independent storage for parameters, moments and gradients")
    if (exposed.device != logits.device or exposed.dtype != torch.bool
            or exposed.shape not in (logits.shape, (logits.shape[0],))):
        raise ValueError("exposure flags must match slots or channels")
    if exposed.ndim != logits.ndim:
        exposed = exposed.unsqueeze(1)
    lo, hi = math.atanh(lower), math.atanh(upper)
    low, high = logits < lo, logits > hi
    clear = exposed & ((low & (first_moment > 0) & (gradient < 0)) |
                       (high & (first_moment < 0) & (gradient > 0)))
    logits.clamp_(lo, hi)
    first_moment.masked_fill_(clear, 0.)
    return low, high, clear


def recurrent_exits(first, logits, depth, propose, *, window=0):
    """Yield (depth, state) for a shared block. The first pass uses no gate.

    The callback receives the preceding state and the same zero-based slot
    that selects the gate. A zero window keeps the complete gradient path.
    Compute the initial pass without gradients as well if it precedes the
    backward window and no auxiliary loss needs it.
    """
    if (type(depth) is not int or type(window) is not int or window < 0
            or not 1 <= depth <= 255 or window > 255 or logits.ndim not in (1, 2)
            or logits.shape[0] < depth - 1 or logits.dtype != torch.float32
            or logits.device != first.device or first.ndim == 0 or not first.numel()
            or (logits.ndim == 2 and logits.shape[1] != first.shape[-1])):
        raise ValueError("expected a valid depth, gate layout and backward window")
    first_grad = 1 if not window else max(1, depth - window + 1)
    state = first if first_grad == 1 else first.detach()
    yield 1, state
    for slot in range(depth - 1):
        k = slot + 2
        with torch.set_grad_enabled(torch.is_grad_enabled() and k >= first_grad):
            state = mix(state, propose(state, slot), logits[slot])
        # Yield outside set_grad_enabled so a suspended iterator cannot change
        # the caller's autograd mode.
        yield k, state
