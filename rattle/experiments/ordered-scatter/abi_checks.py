"""Exercise the Rattle kernel's own pre-write rejection paths without the wrapper."""
import ctypes as ct
from pathlib import Path
import sys
import numpy as np

from ordered_scatter import F32, U32


def verify_native(directory):
    lib = ct.CDLL(str(Path(directory).resolve() / "librattle_scatter.so"))
    kernel = lib.scatter_add_rows
    kernel.argtypes = [F32, F32, U32] + [ct.c_uint64] * 3
    kernel.restype = ct.c_uint64
    dst = np.ones((8, 4), np.float32)
    src = np.ones((5, 4), np.float32)
    ids = np.arange(5, dtype=np.uint32)
    d, s, i = dst.ctypes.data_as(F32), src.ctypes.data_as(F32), ids.ctypes.data_as(U32)
    misaligned = ct.cast(dst.ctypes.data + 1, F32)
    malformed = [
        (None, s, i, 5, 8, 4), (d, None, i, 5, 8, 4), (d, s, None, 5, 8, 4),
        (misaligned, s, i, 5, 8, 4), (d, d, i, 5, 8, 4),
        (d, s, ct.cast(d, U32), 5, 8, 4), (d, s, ct.cast(s, U32), 5, 8, 4),
        (d, s, i, 0, 8, 4), (d, s, i, 5, 0, 4), (d, s, i, 5, 8, 0),
        (d, s, i, 5, 65536, 4), (d, s, i, 5, 8, 65536),
        (d, s, i, 2**24 + 1, 8, 4), (d, s, i, 5, 65535, 65535),
    ]
    for args in malformed:
        if kernel(*args) or not (np.all(dst == 1) and np.all(src == 1)):
            raise AssertionError("native buffer validation failed")
    for bad in (8, 9, 2**32 - 1):
        ids[-1] = bad
        if kernel(d, s, i, 5, 8, 4) or not np.all(dst == 1):
            raise AssertionError("partial write on invalid final index")
    return len(malformed) + 3


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "build"
    print(f"{verify_native(path)} malformed native calls rejected")
