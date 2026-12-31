# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference arithmetic for loop_gate. Inputs are unsigned integers unless noted."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math

SCALE = 1_000_000
U32 = 2**32 - 1
U16 = 2**16 - 1
U8 = 255


def natural(value, limit=U32):
    if type(value) is not int or not 0 <= value <= limit:
        raise ValueError(f"expected integer between 0 and {limit}")
    return value


def flag(value):
    if type(value) is not bool:
        raise ValueError("expected a bool")
    return value


def ppm(value):
    """Quantize a finite number in [0,1] to parts per million, ties upward."""
    if type(value) not in (float, int) or not 0 <= value <= 1 or not math.isfinite(value):
        raise ValueError("invalid gate")
    return int((Decimal(str(value)) * SCALE).to_integral_value(rounding=ROUND_HALF_UP))


def blend(prior, fresh, gate):
    """Exact weighted numerator and nearest u16 value, including the endpoints."""
    natural(prior, U16)
    natural(fresh, U16)
    natural(gate, SCALE)
    n = prior * (SCALE - gate) + fresh * gate
    return n, (n + SCALE // 2) // SCALE


def retain(low, high, gate):
    """Outward rounded interval for the old-state coefficient after another mix."""
    natural(low, natural(high, SCALE))
    natural(gate, SCALE)
    complement = SCALE - gate
    return low * complement // SCALE, (high * complement + SCALE - 1) // SCALE


def carry(gates):
    low = high = SCALE
    for gate in gates:
        low, high = retain(low, high, gate)
    return low, high


def trained(slot, depth, window):
    """Zero-based gate index. A visit can have a training path even with zero gradient."""
    natural(slot, U8)
    natural(depth, U8)
    natural(window, U8)
    return slot + 2 <= depth and (window == 0 or depth - (slot + 2) < window)


def streak(prior, exposed, clipped):
    natural(prior)
    flag(exposed)
    flag(clipped)
    if not exposed:
        return prior
    return min(prior + 1, U32) if clipped else 0


def release(exposed, at_floor, clipped, inward, outward_moment):
    """Whether the first moment opposes a fresh inward descent direction."""
    return all([flag(v) for v in (exposed, at_floor, clipped, inward, outward_moment)])


def project_gate(current, low, high, ticks, increase):
    """Project a step measured in gate units. This is not a logit update."""
    natural(low, natural(current, natural(high, SCALE)))
    natural(ticks)
    return min(current + ticks, high) if flag(increase) else max(current - ticks, low)


def reverses(opening, closing, selected_open, selected_close, extra):
    """Strict sign reversal under an extra selected-token weight in thousandths."""
    natural(selected_open, natural(opening))
    natural(selected_close, natural(closing))
    natural(extra, U16)
    return (opening > closing and
            1000 * opening + extra * selected_open < 1000 * closing + extra * selected_close)


def selected_pressure(gradients, selected, extra):
    """Reconstruct the signed descent pressure in integer units.

    Positive pressure opens the gate. Inputs are per-token derivatives of the
    same scalar parameter, including any base sample weights. The mask and the
    reference are treated as constants in the backward pass.
    """
    gs, flags = list(gradients), list(selected)
    if not gs or len(gs) != len(flags):
        raise ValueError("nonempty aligned gradient and mask vectors required")
    op = cl = sop = scl = 0
    for g, use in zip(gs, flags):
        if type(g) is not int:
            raise ValueError("quantize gradients to a common signed integer unit")
        flag(use)
        op += max(-g, 0)
        cl += max(g, 0)
        if use:
            sop += max(-g, 0)
            scl += max(g, 0)
    changed = reverses(op, cl, sop, scl, extra)
    return dict(opening=op, closing=cl, selected_open=sop, selected_close=scl,
                base=1000 * (op - cl), weighted=1000 * (op - cl) + extra * (sop - scl),
                reversed=changed)


@dataclass
class Counter:
    """Only active samples with *observed* pre-projection values count as clips."""
    observations: int = 0
    at_floor: int = 0
    exposures: int = 0
    measured: int = 0
    lower_clips: int = 0
    conflict: int = 0
    release_candidates: int = 0
    streak: int = 0
    longest: int = 0

    def update(self, *, value, exposed, floor, pre=None, grad=None, first_moment=None, tolerance=1e-7):
        for x in (floor, value, tolerance):
            if type(x) not in (float, int) or not 0 <= x <= 1 or not math.isfinite(x):
                raise ValueError("invalid gate or tolerance")
        for x in (pre, grad, first_moment):
            if x is not None and (type(x) not in (float, int) or not math.isfinite(x)):
                raise ValueError("nonfinite observation")
        if exposed is not None:
            flag(exposed)
        if value + tolerance < floor:
            raise ValueError("observed value below the configured floor")
        pinned = abs(value - floor) <= tolerance
        self.observations += 1
        self.at_floor += int(pinned)
        if exposed is None:
            self.streak = 0
            return
        if not exposed:
            return
        self.exposures += 1
        if pre is None:
            self.streak = 0
            return
        self.measured += 1
        clipped = pre < floor - tolerance
        self.lower_clips += int(clipped)
        self.streak = streak(self.streak, exposed, clipped)
        self.longest = max(self.longest, self.streak)
        inward = grad is not None and grad < 0
        self.conflict += int(clipped and inward)
        self.release_candidates += int(release(exposed, pinned, clipped, inward,
                                               first_moment is not None and first_moment > 0))
