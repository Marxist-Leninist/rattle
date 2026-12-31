# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Windows and Linux integration tests. Synthetic text and PCM only."""

import argparse
from collections import Counter
import hashlib
import json
import math
import random
import subprocess
from pathlib import Path

COEFFICIENTS = [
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
]
SELF_TEST = "RATTLE_KERNEL_OK dc=32768 dc_hi=50000 nf=195 sp_on=true sp_off=false seg=1 lang=1 gd_ok=0 gd_ko=8 gd_hal=2"


def cases():
    rand = random.Random(812769)
    for pin in (0, 1, 4):
        for detected in range(7):
            for prob in (0, 71, 72, 87, 88, 100):
                for streak in (0, 1, 2):
                    current = 3
                    target = pin or (
                        detected
                        if 1 <= detected <= 4 and (prob >= 88 or (streak >= 2 and prob >= 72))
                        else current
                    )
                    for i, values in enumerate(
                        [
                            (11, 2000, 40, 3, 110, 80, 1, 0, 0),
                            (0, 2000, 40, 3, 110, 80, 1, 0, 0),
                            (11, 2000, 40, 3, 110, 80, 1, 1, 0),
                            (11, 2000, 40, 3, 110, 80, 1, 0, 1),
                            (11, 2000, 40, 78, 110, 80, 1, 0, 0),
                            (11, 2000, 1150, 3, 110, 80, 1, 0, 0),
                            (11, 2000, 40, 3, 240, 80, 1, 0, 0),
                            (23, 500, 40, 3, 110, 80, 1, 0, 0),
                            (4, 2000, 40, 3, 110, 24, 1, 0, 0),
                        ]
                    ):
                        args = (pin, current, detected, prob, streak) + values
                        yield "GUARD " + " ".join(map(str, args)), f"GOK {target} {i}"
    # Test 20 samples of state across frame boundaries and several segment cuts.
    for pattern in ("silence", "impulse", "noise", "constant", "step", "random", "odd"):
        yield "RESET", "OK_RESET"
        history = [32768] * 20
        speech = inside = False
        spoken = silent = total = 0
        noise = 120
        for j in range(26):
            n = 97 + j % 4 if pattern == "odd" else 240
            samples = {
                "silence": [32768] * n,
                "impulse": [0 if j % 2 else 65535] + [32768] * (n - 1),
                "noise": [32768 + rand.randint(-80, 80) for _ in range(n)],
                "constant": [50000] * n,
                "step": [34800 if j % 9 < 5 else 32768] * n,
                "random": [rand.randrange(65536) for _ in range(n)],
                "odd": [65535 if i % 3 else 0 for i in range(n)],
            }[pattern]
            buf = history + samples
            history = buf[-20:]
            fir = []
            for i in range(0, (n // 3) * 3, 3):
                v = sum(x * w for x, w in zip(buf[i : i + 21], COEFFICIENTS, strict=True))
                fir.append(min(65535, max(0, (v + 16384) // 32768)))
            rms = min(65535, math.isqrt(sum((x - 32768) ** 2 for x in fir) // len(fir)) * 2)
            threshold = max(180 * 7 // 10, noise * 15 // 10) if speech else max(180, noise * 22 // 10)
            speech = rms >= threshold
            if speech:
                inside = True
                spoken += 1
                total += 1
                silent = 0
            else:
                noise = min(4500, max(60, (15 * noise + rms) // 16))
                if inside:
                    silent += 1
                    total += 1
            code = 0
            if inside:
                if spoken < 3:
                    code = 4 if silent >= 4 else 0
                elif silent >= 4:
                    code = 1
                elif total >= 6 and silent >= 2:
                    code = 2
                elif total >= 10:
                    code = 3
            value = f"DOK {rms} {noise} {int(speech)} {code} " + "".join(f"{v:04x}" for v in fir)
            if code:
                inside = speech = False
                spoken = silent = total = 0
            yield "DSP 180 3 4 6 10 2 " + "".join(f"{v:04x}" for v in samples), value
    yield "QUIT", "BYE"


def run(exe):
    no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def call(cmd, inputs):
        r = subprocess.run(
            cmd,
            input=inputs,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="ascii",
            timeout=35,
            creationflags=no_window,
        )
        if r.returncode != 0 or r.stderr:
            raise RuntimeError(f"worker status {r.returncode} " + r.stderr[:100])
        return r.stdout.splitlines()

    image = Path(exe).resolve()
    if call([str(image)], "") != [SELF_TEST]:
        raise ValueError("failed startup test")
    streams = list(cases())
    lines = call([str(image), "--worker"], "".join(k + "\n" for k, _ in streams))
    if not lines or not lines[0].startswith("READY rattle_caption_core v1 "):
        raise ValueError("invalid first line")
    counts = Counter()
    for line, (request, expected) in zip(lines[1:], streams, strict=True):
        if line != expected:
            raise ValueError(
                f"line {sum(counts.values()) + 1} for {request[:40]} got {line[:60]}, expected {expected[:60]}"
            )
        counts[request.split()[0]] += 1
    return {
        "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "case_counts": dict(counts),
        "response_sha256": hashlib.sha256(("\n".join(lines) + "\n").encode("ascii")).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    for name in p.parse_args().images:
        print(json.dumps(run(name), sort_keys=True))
