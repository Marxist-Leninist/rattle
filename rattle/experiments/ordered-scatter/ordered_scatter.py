"""Ordered, in-place embedding gradient accumulation on x86-64 Linux."""
import ctypes as ct
from pathlib import Path

import numpy as np

F32 = ct.POINTER(ct.c_float)
U32 = ct.POINTER(ct.c_uint32)


def load(directory, arm="rattle"):
    """Return a function with the calling convention add(dst, indices, src)."""
    if arm not in ("rattle", "c"):
        raise ValueError("arm must be rattle or c")
    lib = ct.CDLL(str(Path(directory).resolve() / f"lib{arm}_scatter.so"))
    kernel = lib.scatter_add_rows
    kernel.argtypes = [F32, F32, U32] + [ct.c_uint64] * 3
    kernel.restype = ct.c_uint64

    def add(dst, indices, src):
        # Inputs must describe valid allocated memory and remain stable during the call.
        for buf in (dst, src):
            if type(buf) is not np.ndarray or buf.dtype != np.float32 or buf.ndim != 2:
                raise TypeError("dst and src must be native float32 matrices")
            if not (buf.flags.c_contiguous and buf.flags.aligned):
                raise ValueError("expected contiguous, aligned rows")
            if buf.nbytes > 2**32:
                raise ValueError("matrix exceeds kernel size bound")
        if not dst.flags.writeable:
            raise ValueError("dst is read-only")
        if (type(indices) is not np.ndarray or indices.ndim != 1
                or indices.dtype.kind not in "iu"):
            raise TypeError("expected an integer vector")
        rows, cols = dst.shape
        n = indices.size
        if not (0 < rows <= 65535 and 0 < cols <= 65535 and 0 < n <= 2**24):
            raise ValueError("dimensions outside the scatter kernel bounds")
        if src.shape != (n, cols):
            raise ValueError("expected one source row per index")
        if (np.shares_memory(dst, src) or np.shares_memory(dst, indices)
                or np.shares_memory(src, indices)):
            raise ValueError("scatter buffers must be disjoint")
        # Check wider and signed inputs before narrowing, including 2**32 + row.
        # The native kernel checks every uint32 index before the first write.
        if indices.dtype != np.uint32:
            if int(indices.min()) < 0 or int(indices.max()) >= rows:
                raise IndexError("invalid row index")
        ids = np.require(indices, dtype=np.uint32, requirements=("C", "A"))
        changed = kernel(dst.ctypes.data_as(F32), src.ctypes.data_as(F32),
                         ids.ctypes.data_as(U32), n, rows, cols)
        if changed != src.size:
            if int(ids.max()) >= rows:
                raise IndexError("invalid row index")
            raise RuntimeError("native scatter rejected the buffers")
        return dst

    return add
