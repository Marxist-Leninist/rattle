# SPDX-License-Identifier: Apache-2.0
"""Match the linked x86-64 trampolines and adapter templates before extracting leaves."""
import struct
import subprocess
from contracts import specs


def inspect(path, data):
    if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<HH", data, 16) != (3, 62):
        raise ValueError("requires ELF64 little-endian x86-64 shared image")
    off = struct.unpack_from("<Q", data, 32)[0]
    stride, count = struct.unpack_from("<HH", data, 54)
    loads = []
    for i in range(count):
        kind, perm, filepos, va, _, length = struct.unpack_from("<IIQQQQ", data, off + stride * i)
        if kind == 1 and perm == 5:
            loads.append((va, va + length, filepos))

    def read(addr, size):
        pos, = [p + addr - a for a, b, p in loads if a <= addr and addr + size <= b]
        if pos + size > len(data):
            raise ValueError("truncated executable segment")
        return data[pos:pos + size]

    def symbols(*options):
        return subprocess.check_output(["nm", *options, "--defined-only", path], text=True).splitlines()

    exports = {name: int(a, 16) for a, kind, name in map(str.split, symbols("-D")) if kind == "T"}
    if set(exports) != {"ffi_" + name for name in specs}:
        raise ValueError("unexpected dynamic exports")
    table = {}
    for row in symbols("-S"):
        parts = row.split()
        if len(parts) == 4 and parts[2] == "T":
            table[parts[3]] = (int(parts[0], 16), int(parts[1], 16))

    result = {}
    for name, (arity, _) in specs.items():
        symbol = "ffi_" + name
        start = exports[symbol]
        # lea rax,[rip+5] ; add rax,[rax] ; jmp rax
        stub = read(start, 20)
        if stub[:12] != bytes.fromhex("488d0505000000480300ffe0"):
            raise ValueError("stub mismatch")
        target = start + 12 + struct.unpack_from("<q", stub, 12)[0]
        jump = read(target, 5)
        adapter, size = table["moments::" + symbol + "::adapter"]
        if jump[0] != 0xe9 or target + 5 + struct.unpack_from("<i", jump, 1)[0] != adapter:
            raise ValueError("adapter mismatch")
        body, length = table["moments::" + symbol]
        encoded = bytearray()

        def emit(op):
            encoded.extend(bytes.fromhex(op))

        def rel32(op, dest):
            emit(op)
            encoded.extend(struct.pack("<i", dest - adapter - len(encoded) - 4))

        # Save SysV inputs in order, install continuation, branch into runtime.
        slots = ("7ae0", "72d8", "52d0", "4ac8")[:arity]
        emit("4c8d542408 49897ae0")
        for slot in slots:
            emit("4989" + slot)
        emit("4c8d1d05000000")
        rel32("e9", table["_enter"][0])
        # Stack probe and overflow branch. Reload inputs and call the named arithmetic leaf.
        emit("48896c24f8 488d6c24f8 48c7c070ffffff 4803c4 4883e0f0 493bc7")
        rel32("0f8c", table["_overflow"][0])
        emit("488be0")
        for slot in slots:
            emit("498b" + slot)
        rel32("e8", body)
        emit("4c8d5510 498942e0 498b42e0 488d6508 488b6d00 c3")
        if read(adapter, size) != encoded:
            raise ValueError("adapter bytes mismatch: " + symbol)
        result[name] = {"stub": hex(start), "thunk": hex(target), "adapter": hex(adapter),
                        "leaf": hex(body), "bytes": read(body, length).hex()}
    return result
