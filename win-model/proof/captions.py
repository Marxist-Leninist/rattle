# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Arithmetic specifications and cut points for the first caption worker.

Addresses are relative to the image base. A cut starts *after* parsing,
given the documented inputs. The proof includes every branch through the cut.
These are local Hoare triples, not assertions about how a caller reaches them.
"""

import z3 as z
from machine import State, require, word, uint, symbol, paths, coverage, theorem

ORIGINAL = "81e26a4d68f0df93e4a33636a5d41b3db99f034066f8b913e88f5acf1a92660e"
TAPS = (
    25,
    96,
    108,
    -130,
    -641,
    -1008,
    -459,
    1561,
    4713,
    7673,
    8892,
    7673,
    4713,
    1561,
    -459,
    -1008,
    -641,
    -130,
    108,
    96,
    25,
)


def pick(test, a, b):
    return z.If(test, word(a) if type(a) is int else a, word(b) if type(b) is int else b)


def flag(test):
    return pick(test, 1, 0)


def cap(x, lo, hi):
    return pick(z.ULT(x, lo), lo, pick(z.UGT(x, hi), hi, x))


def maximum(a, b):
    return pick(z.UGT(a, b), a, b)


def language(pin, current, detected, probability, streak):
    switch = z.And(
        uint(detected, 1, 4),
        detected != current,
        z.Or(z.UGE(probability, 88), z.And(z.UGE(streak, 2), z.UGE(probability, 72))),
    )
    return pick(pin != 0, pin, pick(switch, detected, current))


def guard(chars, ms, neg, no_speech, compression, script, required, hallucination, repeat):
    verdict = word(0)
    tests = [
        chars == 0,
        hallucination != 0,
        repeat != 0,
        z.UGE(no_speech, 78),
        z.UGE(neg, 1150),
        z.UGE(compression, 240),
        z.And(z.UGE(ms, 500), z.UGT(chars * 1000, ms * 45)),
        z.And(required != 0, z.UGE(chars, 4), z.ULT(script, 25)),
    ]
    for code in range(len(tests), 0, -1):
        verdict = pick(tests[code - 1], code, verdict)
    return verdict


def segment(speech, silent, total, minimum, final, soft, hard, dip):
    return pick(
        z.ULT(speech, minimum),
        pick(z.UGE(silent, final), 4, 0),
        pick(
            z.UGE(silent, final),
            1,
            pick(z.And(z.UGE(total, soft), z.UGE(silent, dip)), 2, pick(z.UGE(total, hard), 3, 0)),
        ),
    )


def fir(samples):
    require(len(samples) == len(TAPS) == 21, "filter width")
    n = sum((t * x for t, x in zip(TAPS, samples)), word(536887296))
    q = z.LShR(n, 15)
    return pick(z.ULE(q, 16384), 0, pick(z.UGE(q, 81919), 65535, q - 16384))


def vad(noise, base, rms, previous):
    onset = maximum(z.UDiv(noise * 22, 10), base)
    sustain = maximum(z.UDiv(noise * 15, 10), z.UDiv(base * 7, 10))
    speech = z.UGE(rms, pick(previous != 0, sustain, onset))
    updated = pick(speech, noise, cap(z.LShR(noise * 15 + rms, 4), 60, 4500))
    return speech, updated


def prove_cut(image, title, initial, pre, start, stops, post, writes, save):
    frozen_sp = initial.r["rsp"]
    results = paths(image, start, initial, stops)
    claims = [z.Or(*[s.pc for _, s in results])]
    for pc, s in results:
        require(s.touched <= writes, title + ": unexpected output slots " + str(s.touched - writes))
        claims.append(z.Implies(s.pc, z.And(s.r["rsp"] == frozen_sp, *post(pc, s))))
    from bounded import simplify_checked

    equations = [eq for pc, s in results for eq in s.equations]
    if equations:
        theorem(title + "_multiply_bounds", pre, [e[2] for e in equations], save=save)
    claims = [simplify_checked(f, equations) for f in claims]
    proof = theorem(title, pre, claims, save=save)
    return {**proof, **coverage(image, results), "start": hex(start)}


def prove_guard(image, save=None):
    s = State("guard")
    pin, cur, det, prob, streak = [
        symbol(n) for n in ("pin", "current", "detected", "probability", "streak")
    ]
    s.mem.update({0x488: pin, 0x408: cur, 0x3E0: det, 0x3E8: prob, 0x430: streak})
    r = s.r
    which = language(pin, cur, det, prob, streak)
    verdict = guard(
        cap(r["rdx"], 0, 10000),
        cap(r["rsi"], 0, 60000),
        cap(r["rcx"], 0, 10000),
        cap(r["rax"], 0, 100),
        cap(r["r12"], 0, 10000),
        cap(r["rbp"], 0, 100),
        r["rbx"],
        r["r9"],
        r["rdi"],
    )
    pre = z.And(uint(pin, 0, 4), uint(cur, 1, 4))
    return prove_cut(
        image,
        "language_and_guard",
        s,
        pre,
        0x5022,
        {0x5CE6},
        lambda pc, out: [out.mem[0x48] == which, out.mem[0x50] == verdict],
        {0x488, 0x3E0, 0x3E8, 0x48, 0x50},
        save,
    )


def prove_segment(image, save=None):
    s = State("segment")
    f = [symbol("seg_" + str(i)) for i in range(8)]
    a, b, t, m, fin, soft, hard, dip = f
    s.r.update(rcx=m, rax=fin, rbx=b)
    s.mem.update({0x3A8: a, 0x380: b, 0x388: t, 0x398: soft, 0x390: hard, 0x418: dip})
    mm = cap(m, 1, 200)
    ff = cap(fin, 1, 200)
    ss = cap(soft, mm, 1000)
    expected = segment(a, b, t, mm, ff, ss, cap(hard, ss, 1000), cap(dip, 1, ff))
    return prove_cut(
        image,
        "segment_action",
        s,
        z.And(*[uint(x, 0, 2000) for x in (a, b, t)]),
        0x7AB1,
        {0x7B16, 0x7D26, 0x7F90},
        lambda pc, o: [o.mem[0x50] == expected],
        {0x50},
        save,
    )


def prove_vad(image, save=None):
    s = State("vad")
    noise, base, prev, root = [symbol("vad_" + x) for x in ("noise", "base", "previous", "root")]
    s.mem.update({8: noise, 0x408: base, 0x3D0: prev})
    s.r.update(r9=root)
    rms = cap(root * 2, 0, 65535)
    speech, updated = vad(noise, base, rms, prev)
    pre = z.And(uint(noise, 60, 4500), uint(base, 40, 10000), uint(prev, 0, 1), uint(root, 0, 32768))
    return prove_cut(
        image,
        "vad_and_noise_floor",
        s,
        pre,
        0x7906,
        {0x7B77, 0x79C4, 0x7A65},
        lambda pc, o: [
            o.r["r11"] == flag(speech),
            o.mem[8] == updated,
            o.mem[0x48] == rms,
            speech == (pc == 0x7B77),
        ],
        {8, 0x48},
        save,
    )


def prove_filter(image, save=None):
    s = State("fir")
    samples = [symbol("sample_" + str(i)) for i in range(21)]
    start = s.r["r8"] + s.r["rdi"] * 8
    s.readonly = {start + 8 * i: t for i, t in enumerate(samples)}
    initial = symbol("sum_sq")
    s.mem[0x360] = initial
    # First prove the linear part. A separate universal claim for every
    # possible quotient avoids a nonlinear search over all 21 input samples.
    pre = z.And(*[uint(x, 0, 65535) for x in samples])
    q = z.LShR(sum((t * x for t, x in zip(TAPS, samples)), word(536887296)), 15)
    linear = prove_cut(
        image,
        "pcm21_linear",
        s,
        pre,
        0x7551,
        {0x7694},
        lambda pc, o: [o.r["rdi"] == q, o.mem[0x360] == initial],
        {0x450, 0x410, 0x430, 0x440, 0x458, 0x460},
        save,
    )
    # At 0x7694 the only two values needed are rdi and the running sum.
    # Every other register and stack cell is arbitrary again.
    tail = State("finish")
    tail.mem[0x360] = initial
    quotient = tail.r["rdi"]
    expected = pick(z.ULE(quotient, 16384), 0, pick(z.UGE(quotient, 81919), 65535, quotient - 16384))

    def equal(pc, o):
        y = o.r["rbx"]
        return [y == expected, o.mem[0x360] == initial + (y - 32768) * (y - 32768)]

    saturated = prove_cut(
        image,
        "pcm21_and_power",
        tail,
        z.ULE(initial, (1 << 64) - 1 - (1 << 30)),
        0x7694,
        {0x76B1, 0x77D0, 0x780A, 0x784F},
        equal,
        {0x360},
        save,
    )
    return {**saturated, "lemmas": [linear]}


def original_proofs(image, save=None):
    require(image.sha256 == ORIGINAL, "no reviewed region map for this build")
    return [fn(image, save) for fn in (prove_guard, prove_segment, prove_vad, prove_filter)]
