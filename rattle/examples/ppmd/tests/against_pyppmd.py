#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests the codec against pyppmd, which wraps 7-Zip's own.

    pip install pyppmd
    against_pyppmd.py PROGRAM [SECONDS [SEED [FILE]...]]

PROGRAM is what `src/main.rs` builds. First, each stream in `expected.txt` has to be one that pyppmd writes. For the
time that is left, it makes data of many shapes, some of it cut from the FILEs, and picks an order and a memory
size. Each time,
 - both have to write the same stream, and to give the data back from the other's;
 - reading in small steps has to give the same, and to find the end mark if there is one;
 - on a stream that is damaged, cut or made up, the program has to read what pyppmd does until it stops, and may
   not panic. Build it with overflow checks, so that an overflow is a panic too.
"""
import os, random, struct, subprocess, sys, time, zlib

import pyppmd

FULL, FINISHED, MARK, TRUNCATED, CORRUPT = 0, 1, 2, 12, 13


class Program:
    def __init__(self, path):
        self.path = path
        self.process = subprocess.Popen([path, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def ask(self, what, order, memory, step, size, data):
        self.process.stdin.write(struct.pack("<6I", what, order, memory, step, size, len(data)) + data)
        self.process.stdin.flush()
        head = self.process.stdout.read(8)
        if len(head) < 8:
            raise AssertionError("the program died with %r" % self.process.wait())
        code, length = struct.unpack("<2I", head)
        return code, self.process.stdout.read(length)

    def pack(self, data, order, memory, step=0, mark=False):
        code, packed = self.ask(0, order, memory, step, mark, data)
        assert code == 0, "packing gave code %d" % code
        return packed

    def read(self, packed, size, order, memory, step):
        return self.ask(1, order, memory, step, size, packed)

    def data(self, kind, size):
        return subprocess.run([self.path, "data", kind, size], check=True, capture_output=True).stdout


def reference_pack(data, order, memory):
    encoder = pyppmd.Ppmd7Encoder(order, memory)
    return encoder.encode(data) + encoder.flush(endmark=False)


def reference_read(packed, size, order, memory):
    decoder = pyppmd.Ppmd7Decoder(order, memory)
    out = decoder.decode(packed, size)
    while len(out) < size:
        more = decoder.decode(b"\0" if decoder.needs_input else b"", size - len(out))
        if not more:
            break
        out += more
    return out


def known_streams(program):
    count = 0
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "expected.txt")) as lines:
        for line in lines:
            if ":" not in line:
                continue
            settings, stream = line.split(": ")
            kind, size, order, memory = settings.split()
            packed = reference_pack(program.data(kind, size), int(order), int(memory))
            assert "%d %08x" % (len(packed), zlib.crc32(packed)) == stream.strip(), "pyppmd differs on " + settings
            count += 1
    print("pyppmd writes the same %d streams" % count, flush=True)


class Maker:
    def __init__(self, seed, sources):
        self.r, self.sources = random.Random(seed), sources

    def piece(self, size):
        source = self.r.choice(self.sources)
        at = self.r.randrange(max(1, len(source) - size))
        return source[at:at + size]

    def data(self):
        r = self.r
        size = int(2 ** r.uniform(0, 17)) - 1 if r.random() < 0.8 else int(2 ** r.uniform(10, 21))
        kind = r.randrange(11)
        if kind == 0:
            return r.randbytes(size)
        if kind == 1:
            return bytes(r.choices(r.randbytes(r.randint(1, 6)), k=size))
        if kind == 2:
            return bytes([r.randrange(256)]) * size
        if kind == 3:
            unit = r.randbytes(r.randint(1, 300))
            return (unit * (size // len(unit) + 1))[:size]
        if kind == 4:
            out = bytearray()
            while len(out) < size:
                out += r.choice((
                    lambda: bytes([r.randrange(256)]) * r.randint(1, 2000),
                    lambda: self.piece(r.randint(1, 3000)),
                    lambda: r.randbytes(r.randint(1, 600)),
                    lambda: bytes(out[-r.randint(1, 500):]),
                ))()
            return bytes(out[:size])
        if kind == 5:
            # Counts that grow far apart, so that they are halved often.
            weights = [2.0 ** -(i * r.uniform(0.05, 1.5)) for i in range(256)]
            return bytes(r.choices(range(256), weights=weights, k=size))
        out = bytearray(self.piece(size))
        if kind == 6:
            for _ in range(len(out) // r.randint(2, 200)):
                out[r.randrange(len(out))] = r.randrange(256)
        return bytes(out)

    def settings(self):
        r = self.r
        order = r.choice((2, 3, 4, 5, 6, 6, 6, 8, 8, 12, 16, 32, 63, 64, r.randint(2, 64)))
        memory = int(2 ** r.uniform(11, 24.5)) if r.random() < 0.85 else r.choice((1 << 11, 1 << 16, 1 << 20, 1 << 24))
        return order, memory

    def damaged(self, packed):
        """Returns a stream and whether zeros follow it, so that both have enough to read."""
        r, bad, how = self.r, bytearray(packed), self.r.randrange(4)
        if how == 0:
            return bytes(bad[:r.randrange(len(bad))]), False
        if how == 1:
            bad[r.randrange(len(bad))] ^= 1 << r.randrange(8)
        elif how == 2:
            for _ in range(r.randint(1, 20)):
                bad[r.randrange(len(bad))] = r.randrange(256)
        else:
            bad = bytearray(r.randbytes(r.randint(5, 3000)))
            if r.random() < 0.9:
                bad[0] = 0
        return bytes(bad), True


def one_case(program, maker, counts):
    r = maker.r
    data, (order, memory) = maker.data(), maker.settings()
    where = "%d bytes, order %d, memory %d" % (len(data), order, memory)
    try:
        packed = program.pack(data, order, memory, r.choice((0, 0, 1, 100, 65536)))
        assert packed == reference_pack(data, order, memory), "the streams differ"
        code, back = program.read(packed, len(data), order, memory, r.choice((1, 7, 4096, 1 << 30)))
        assert code == FINISHED and back == data, "reading gave code %d and %d bytes" % (code, len(back))
        if data:
            assert reference_read(packed, len(data), order, memory) == data, "pyppmd reads it differently"
        if r.random() < 0.3:
            counts["marks"] += 1
            marked = program.pack(data, order, memory, r.choice((1, 100, 65536)), mark=True)
            code, back = program.read(marked, len(data) + 1000, order, memory, r.choice((1, 7, 4096)))
            assert code == MARK and back == data, "with a mark, reading gave code %d and %d bytes" % (code, len(back))

        bad, padded = maker.damaged(packed)
        size = len(data) + r.randint(0, 5000)
        if padded:
            bad += bytes(size * 2 + 100)
        code, back = program.read(bad, size, order, memory, 1)
        counts["damaged"] += 1
        counts["codes"][code] = counts["codes"].get(code, 0) + 1
        if padded and back:
            other = reference_read(bad, len(back), order, memory)
            assert other == back, "a damaged stream is read differently"
            counts["compared"] += 1
    except AssertionError as error:
        raise SystemExit("FAILED on %s: %s" % (where, error))
    counts["bytes"] += len(data)


def main():
    program = Program(sys.argv[1])
    known_streams(program)
    if len(sys.argv) < 3:
        return
    seconds, seed = float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else random.randrange(1 << 30)
    sources = [program.data(kind, "1000000") for kind in ("text", "mixed")]
    for path in sys.argv[4:]:
        with open(path, "rb") as f:
            sources.append(f.read(20_000_000))
    maker, start, cases = Maker(seed, sources), time.time(), 0
    counts = {"bytes": 0, "marks": 0, "damaged": 0, "compared": 0, "codes": {}}
    print("seed %d" % seed, flush=True)
    while time.time() - start < seconds:
        one_case(program, maker, counts)
        cases += 1
    print("%d cases with %.1f MB passed in %d s, %d of them with an end mark too. Of %d damaged streams, %d were compared "
          "until they stopped. The codes for those were %s." % (cases, counts["bytes"] / 1e6, time.time() - start, counts["marks"],
          counts["damaged"], counts["compared"], dict(sorted(counts["codes"].items()))))


main()
