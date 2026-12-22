"""Exhaustive finite arithmetic check and optional native worker comparison."""
from pathlib import Path
import argparse
import random
import struct
import subprocess


def chunk_width(start, end):
    return 2 * (end - start)


def check_plan(width):
    checked = 0
    for count in range(65537):
        cursor = written = 0
        while cursor < count:
            end = min(cursor + 2048, count)
            n = width(cursor, end)
            assert cursor < end <= count
            assert 0 < n <= 4096 and written == 2 * cursor
            assert written + n == 2 * end, (count, cursor, end, n)
            checked += 1
            cursor, written = end, written + n
        assert written == 2 * count
    return checked


def check_native(worker, previous):
    rng = random.Random(7359)
    sizes = sorted({0, 1, 65535, 65536} | {
        value for center in range(2048, 65537, 2048)
        for value in (center - 1, center, center + 1) if value <= 65536
    })
    for length in sizes:
        raw = rng.randbytes(length)
        expected = struct.pack("<" + "H" * length, *(4 * x for x in raw))
        for path in (worker, previous):
            got = subprocess.run([str(path.resolve())], input=raw, capture_output=True, check=True, timeout=5)
            assert got.stdout == expected and not got.stderr, (path, length)
    for size in (65537, 131072):
        for path in (worker, previous):
            got = subprocess.run([str(path.resolve())], input=b'a' * size, capture_output=True, timeout=5)
            assert got.returncode == 2 and not got.stdout
    print(f"exact native/prior/Python wire parity: {len(sizes)} lengths, all chunk seams; oversized silent rejection")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=Path)
    p.add_argument("--previous", type=Path)
    a = p.parse_args()
    print(f"all 65537 lengths, {check_plan(chunk_width)} chunk transitions checked")
    assert {index for lane in range(2048) for index in (2 * lane, 2 * lane + 1)} == set(range(4096))
    for x in range(256):
        low, high = (4 * x) % 256, x // 64
        assert bytes((low, high)) == struct.pack("<H", 4 * x)
    print("all 2048 lanes, all 256 wire words checked")
    try:
        check_plan(lambda start, end: chunk_width(start, end) - 2)
    except AssertionError:
        print("negative control rejected: truncated width leaves a hole")
    else:
        raise AssertionError("negative control passed")
    if a.worker and a.previous:
        check_native(a.worker, a.previous)
