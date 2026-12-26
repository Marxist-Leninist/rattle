# SPDX-License-Identifier: Apache-2.0
"""Integer reference for the finite-input sm_75 Huber arithmetic slice."""
from hashlib import sha256
from pathlib import Path

SIGN = 1 << 31
INF = 0x7f800000
MAG = SIGN - 1
SMALL = 1 << 23
IMAGE_SHA = "3cdd88b4d1e5d18bc8907fbb28e39e17c565596044e54afdc32b3abb7323158d"
FIXED_SHA = "0063cba0ac7fb8de2d20f56668b2b54270f3d1a160153a4bb404ec068b243350"
SLICE_SHA = "5a15907d1c5ddcc24a2942b1cc7ed19925df1ce4f697c790fd36d2496dff4e5a"


def fixture(image=None):
    """Read the first 17 instructions from the pinned ELF or its text fixture."""
    if image is None:
        code = bytes.fromhex(Path(__file__).with_name("instructions.hex").read_text())
    else:
        blob = Path(image).read_bytes()
        if sha256(blob).hexdigest() != IMAGE_SHA:
            raise ValueError("unrecognised cubin")
        code = blob[0x680:0x790]
    if sha256(code).hexdigest() != SLICE_SHA:
        raise ValueError("inconsistent instruction fixture")
    return code


def units(x):
    """Represent a finite binary32 bit pattern as a signed count of 2**-149."""
    if type(x) is not int or not 0 <= x <= 0xffffffff or (x & MAG) >= INF:
        raise ValueError("expected a finite binary32 word")
    exponent = (x & MAG) >> 23
    value = x & (SMALL - 1)
    if exponent:
        value = (value + SMALL) << (exponent - 1)
    return -value if x & SIGN else value


def pack(n, negative_zero=False):
    """Round signed units once, nearest with even ties, overflow to infinity."""
    sign = SIGN if n < 0 or (not n and negative_zero) else 0
    n = abs(n)
    if n < SMALL:
        return sign | n
    shift = n.bit_length() - 24
    high = n >> shift
    if shift:
        halfway = 1 << (shift - 1)
        low = n - (high << shift)
        high += int(low > halfway or (low == halfway and high & 1))
    # Carry out of high also increments the encoded exponent.
    return sign | min(INF, (shift << 23) + high)


def flush(x, enabled):
    return x & SIGN if enabled and (x & MAG) < SMALL else x


def ordered(x):
    """Increasing order for non-NaN words, with -0 immediately below +0."""
    return -1 - (x & MAG) if x & SIGN else x


def decode(code):
    """Accept a fixed memory/exit envelope and a narrow arithmetic grammar.

    The arithmetic constants include scheduler bits. Only operand negation,
    FTZ and the min/max selection predicate vary in this family.
    """
    if len(code) != 272 or sha256(code[:192]+code[240:]).hexdigest() != FIXED_SHA:
        raise ValueError("unsupported load, store, predicate or exit envelope")
    words = [int.from_bytes(code[i:i+16], "little") for i in (192,208,224)]
    expected = (0x004fca00000000008000000304007221,
                0x000fc8000780000000005e0000007a09,
                0x000fd0000380000000005f0000097a09)
    for word, sample, bit in zip(words,expected,(63,90,90)):
        if (word ^ sample) & ~((1 << 80) | (1 << bit)):
            raise ValueError("unsupported operands, operation or schedule")
    sub = bool(words[0] & (1 << 63))
    ftz = [bool(w & (1 << 80)) for w in words]
    selections = [bool(w & (1 << 90)) for w in words[1:]]
    slots = [((w >> 40) & 255)*4 for w in words[1:]]

    def evaluate(prediction, target, delta):
        if type(delta) is not int or not 0 < delta < INF:
            raise ValueError("delta must be a positive finite binary32 word")
        if any(type(x) is not int or not 0 <= x <= 0xffffffff for x in (prediction, target)):
            raise ValueError("expected binary32 words")
        a = flush(prediction,ftz[0])
        b = flush(target,ftz[0]) ^ (SIGN if sub else 0)
        x = pack(units(a)+units(b), a == SIGN and b == SIGN)
        x = flush(x,ftz[0])
        constants = {0x178:delta | SIGN, 0x17c:delta}
        for i in range(2):
            x = flush(x,ftz[i+1])
            y = flush(constants[slots[i]],ftz[i+1])
            if (ordered(x) < ordered(y)) == selections[i]:
                x = y
        return x
    return evaluate
