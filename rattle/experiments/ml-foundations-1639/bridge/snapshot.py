# SPDX-License-Identifier: Apache-2.0
"""Read a bounded binary32 region and return little-endian BF16 bits."""
import ctypes as C
import os
from pathlib import Path
from array import array

class Reader:
    MAX_WORDS = 4_194_304

    def __init__(self, library):
        self._lib = C.CDLL(str(Path(library).resolve(strict=True)))
        self._read = self._lib.rt_bf16_read_v1
        self._read.argtypes = (C.c_char_p, C.c_size_t, C.c_uint64,
                               C.POINTER(C.c_uint16), C.c_size_t)
        self._read.restype = C.c_int32

    def read(self, path, byte_offset, elements):
        """Read exactly elements float32 words. Caller supplies a stable trusted path."""
        if type(byte_offset) is not int or type(elements) is not int:
            raise TypeError("offset and elements must be integers")
        if not 0 <= elements <= self.MAX_WORDS:
            raise ValueError("window must be between 0 and 16 MiB")
        if not 0 <= byte_offset <= (1 << 63) - 1 - 4 * elements:
            raise ValueError("region exceeds signed file offsets")
        raw = os.fsencode(path)
        if not raw.startswith(b"/") or b"\x00" in raw or len(raw) >= 4096:
            raise ValueError("expected an absolute path shorter than 4096 bytes without NULs")
        bits = array("H", [0]) * elements
        if bits.itemsize != 2:
            raise RuntimeError("16-bit unsigned short required")
        view = (C.c_uint16 * elements).from_buffer(bits)
        err = self._read(raw, len(raw)+1, byte_offset, view, elements)
        if err:
            raise OSError(err, os.strerror(err), os.fsdecode(raw))
        return bits
