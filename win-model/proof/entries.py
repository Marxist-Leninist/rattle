# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""All-input checks of complete pure functions in the Windows caption worker."""

from __future__ import annotations

from dataclasses import dataclass

import z3 as z
from iced_x86 import Mnemonic as M

from bounded import simplify_checked
from captions import cap, fir, flag, guard, language, maximum, segment, vad, pick
from machine import State, require, resize, paths, symbol, theorem, coverage, uint

RELEASE = "74de8d6bc340944568e805fa2f1ac580553f0eccbd93a57d912e997d9941fb5f"
PARAMS = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
PRESERVE = ("rbx", "rbp", "r12", "r13", "r14", "r15")
MAX = (1 << 64) - 1
BOOL = "bool"


@dataclass(frozen=True)
class Function:
    name: str
    entry: int
    end: int
    limits: tuple
    expected: object
    domain: object = lambda *args: z.BoolVal(True)
    boolean: bool = False
    other: tuple = ()
    stack: int = 0


def manifest():
    """Stack slots above the return address hold the seventh and later inputs.

    These functions use Rattle's internal calling convention. The imported
    Windows API functions use the different, Microsoft x64 convention.
    """
    noise = (60, 4500)
    rms = (0, 65535)
    base = (40, 10000)
    percent = (0, 100)
    full = (0, MAX)
    frames = (0, 2000)
    return [
        Function("clamp_u64", 0x7AB0, 0x7AC2, (full, full, full), cap, lambda x, a, b: z.ULE(a, b)),
        Function("fir21_kaiser_decimate_u16", 0x92F0, 0x95EC, (rms,) * 21, lambda *xs: fir(xs), stack=120),
        Function("fir21_dc_identity", 0x9F60, 0x9FC1, (rms,), lambda c: c),
        Function(
            "vad_update_noise_floor",
            0x9850,
            0x988C,
            (noise, rms, BOOL),
            lambda n, r, s: pick(s != 0, n, cap(z.UDiv(n * 15 + r, 16), 60, 4500)),
            other=((0x7AB0, 0x7AC2),),
        ),
        Function(
            "vad_onset_thresh", 0xA010, 0xA041, (noise, base), lambda n, b: maximum(z.UDiv(n * 22, 10), b)
        ),
        Function(
            "vad_sustain_thresh",
            0xA070,
            0xA0CA,
            (noise, base),
            lambda n, b: maximum(z.UDiv(n * 15, 10), z.UDiv(b * 7, 10)),
        ),
        Function(
            "vad_classify_frame",
            0x9770,
            0x9811,
            (rms, noise, base, BOOL),
            lambda r, n, b, p: flag(vad(n, b, r, p)[0]),
            boolean=True,
        ),
        Function(
            "segment_action",
            0x98C0,
            0x990F,
            (frames, frames, frames, (1, 200), (1, 200), (1, 1000), (1, 1000), (1, 200)),
            segment,
            lambda a, b, c, m, f, s, h, d: z.And(z.ULE(m, s), z.ULE(s, h), z.ULE(d, f)),
        ),
        Function(
            "lang_hysteresis_step", 0x7AD0, 0x7B06, ((0, 4), (1, 4), (0, 9), percent, percent), language
        ),
        Function(
            "caption_guard_verdict",
            0x7B10,
            0x7BDE,
            ((0, 10000), (0, 60000), (0, 10000), percent, (0, 10000), percent, BOOL, BOOL, BOOL),
            guard,
        ),
    ]


class Limits:
    def __init__(self, image, fn):
        self.image = image
        self.ranges = ((fn.entry, fn.end),) + fn.other
        self.exits = set()
        self.returns = set()

    def __contains__(self, address):
        if not any(a <= address < b for a, b in self.ranges):
            self.exits.add(address)
            return True
        op = self.image.instruction(address)
        if op.mnemonic == M.RET:
            require(op.len == 1 and self.image.mapped(address, 1) == b"\xc3", "unsupported return")
            self.returns.add(address)
            return True
        require(any(a <= address and op.next_ip <= b for a, b in self.ranges), "crossed function boundary")
        return False


def prove_function(image, fn, save=None):
    s = State(fn.name, frame=(-fn.stack, 8 * max(1, len(fn.limits) - 5)))
    s.strict_stack = True
    before = s.r.copy()
    inputs = []
    conditions = []
    for i, bounds in enumerate(fn.limits):
        # There is no assumption about bits above an input Boolean's byte.
        x = symbol("arg_%d" % i)
        if i < len(PARAMS):
            s.r[PARAMS[i]] = x
        else:
            s.mem[8 * (i - 5)] = x
        if bounds == BOOL:
            x = resize(resize(x, 8), 64)
            bounds = (0, 1)
        conditions.append(uint(x, *bounds))
        inputs.append(x)
    expected = fn.expected(*inputs)
    pre = z.And(fn.domain(*inputs), *conditions)
    cuts = Limits(image, fn)
    results = paths(image, fn.entry, s, cuts)
    require(cuts.returns, "no return found")
    equations = [eq for pc, out in results for eq in out.equations]
    details = []
    if equations:
        details.append(theorem(fn.name + "_multiplier_domain", pre, [eq[2] for eq in equations], save=save))
    claims = []
    for pc, out in results:
        if pc in cuts.exits:
            claims.append(z.Not(out.pc))
            continue
        require(pc in cuts.returns, "unknown exit")
        require(all(x < 0 for x in out.touched), "overwrote caller or return address")
        out.route += (pc,)
        equal = [out.r[r] == before[r] for r in PRESERVE + ("rsp",)]
        width = 8 if fn.boolean else 64
        equal.append(resize(out.r["rax"], width) == resize(expected, width))
        claims.append(z.Implies(out.pc, z.And(*equal)))
    claims.append(z.Or(*[out.pc for pc, out in results if pc in cuts.returns]))
    claims = [simplify_checked(c, equations) for c in claims]
    proof = theorem(fn.name, pre, claims, save=save)
    return {
        **proof,
        **coverage(image, results),
        "entry": hex(fn.entry),
        "returns": list(map(hex, sorted(cuts.returns))),
        "unreachable_edges": sum(pc in cuts.exits for pc, _ in results),
        "lemmas": details,
    }


def release_proofs(image, save=None):
    require(image.sha256 == RELEASE, "no reviewed entry map for this build")
    return [prove_function(image, f, save) for f in manifest()]
