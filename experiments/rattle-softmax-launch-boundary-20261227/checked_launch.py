#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Checked host-side launch planning for the pinned Rattle softmax kernels.

Native Rattle contracts check integer arithmetic. This Python composition and
CUDA binding are tested software, not a formal proof of CUDA or GPU execution.
No CUDA library is imported and no GPU work is submitted by this module.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

I64_MAX = (1 << 63) - 1
U32_MAX = (1 << 32) - 1


class LaunchRejected(ValueError):
    """An artifact, shape or memory declaration violates the checked contract."""


def integer(value: int, name: str, low: int = 0, high: int = I64_MAX) -> int:
    if type(value) is not int or not low <= value <= high:
        raise LaunchRejected(f"{name}: expected integer in [{low}, {high}]")
    return value


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class NativeContracts:
    """Require the qualified library and its successful build receipt.

    The receipt/hash pins the selected local artifact. Its authenticity is an
    installation assumption; this is not a cryptographic signature verifier.
    """
    def __init__(self, library: str | Path, receipt: str | Path):
        self.path = Path(library)
        self.receipt = json.loads(Path(receipt).read_text())
        if (self.receipt.get("schema") != "rattle.softmax.launch.build.v1"
                or self.receipt.get("status") != "passed"
                or self.receipt.get("unproved_option_used") is not False
                or self.receipt.get("no_fallback_requested_for_object_and_verdict") is not True):
            raise LaunchRejected("Native library requires a successful build without proof fallback")
        expected = self.receipt.get("library_sha256")
        if expected is None:
            expected = self.receipt.get("output_sha256")
        if not expected or digest(self.path.read_bytes()) != expected:
            raise LaunchRejected("Native library does not match its build receipt")
        steps = self.receipt.get("steps", [])
        by_stage = {s.get("stage", s.get("label")): s for s in steps}
        for stage in ("bodies", "object", "imports", "shared-image", "theorem", "typing", "verdict"):
            step = by_stage.get(stage)
            if step is None or step.get("returncode") != 0:
                raise LaunchRejected(f"Native {stage} qualification is missing")
        self.lib = C.CDLL(str(self.path.resolve()))
        self.functions = {}
        for name, symbol, arity in (
            ("checked_elements", "elements", 2), ("checked_grid", "grid", 2),
            ("checked_span_end", "span_end", 4), ("disjoint_spans", "disjoint", 4),
            ("vector4_eligible", "vector4", 2), ("small_row", "small_row", 3),
        ):
            fn = getattr(self.lib, "rattle_launch_" + symbol)
            fn.argtypes = [C.c_int64] * arity
            fn.restype = C.c_int64
            self.functions[name] = fn

    def call(self, name: str, *values: int) -> int:
        for i, v in enumerate(values):
            integer(v, f"{name}[{i}]", -(1 << 63), I64_MAX)
        return int(self.functions[name](*values))


@dataclass(frozen=True)
class Buffer:
    """A contiguous device span, with a strong reference to its owning allocation.

    The caller supplies the accessible extent starting at address. The CUDA
    adapter additionally checks the driver allocation and current context.
    """
    address: int
    capacity_bytes: int
    owner: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class KernelSpec:
    kernel_id: str
    entry: str
    direction: str
    cubin_sha256: str
    scaffold_sha256: str
    text_sha256: str
    cubin_bytes: int
    text_offset: int
    text_bytes: int
    rows_per_cta: int
    min_n: int
    max_n: int
    alignment: int
    vector_width: int
    static_shared_bytes: int
    registers: int
    sm: int = 75
    block_x: int = 256

    def __post_init__(self):
        for name in ("rows_per_cta", "min_n", "max_n", "alignment", "vector_width", "sm", "block_x"):
            integer(getattr(self, name), name)
        if not isinstance(self.entry, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.entry):
            raise LaunchRejected("Invalid CUDA entry symbol")
        if not isinstance(self.kernel_id, str) or not self.kernel_id:
            raise LaunchRejected("Invalid kernel identity")
        if self.direction not in ("forward", "backward"):
            raise LaunchRejected("Unknown kernel direction")
        if self.rows_per_cta not in (1, 8) or self.block_x != 256 or self.sm != 75:
            raise LaunchRejected("Unsupported kernel launch geometry or architecture")
        if self.vector_width not in (1, 4) or self.alignment != 4 * self.vector_width:
            raise LaunchRejected("Vector width and alignment disagree")
        if not (1 <= self.min_n <= self.max_n <= 4096):
            raise LaunchRejected("Unsupported row-width range")
        if self.rows_per_cta == 8 and self.max_n > 64:
            raise LaunchRejected("Eight-row path is limited to N <= 64")
        for name in ("cubin_bytes", "text_offset", "text_bytes", "static_shared_bytes", "registers"):
            integer(getattr(self, name), name)
        if self.text_bytes == 0 or self.text_bytes % 16 or self.text_offset % 16:
            raise LaunchRejected("Invalid SASS text range")
        if self.text_offset > self.cubin_bytes or self.text_bytes > self.cubin_bytes - self.text_offset:
            raise LaunchRejected("SASS text range exceeds the image")
        for name in ("cubin_sha256", "scaffold_sha256", "text_sha256"):
            v = getattr(self, name)
            if not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
                raise LaunchRejected(f"Invalid {name}")

    @property
    def parameter_sizes(self) -> tuple[int, ...]:
        return (8, 8, 4, 4, 4) if self.direction == "forward" else (8, 8, 8, 4, 4)

    @property
    def parameter_offsets(self) -> tuple[int, ...]:
        return (0, 8, 16, 20, 24) if self.direction == "forward" else (0, 8, 16, 24, 28)


@dataclass(frozen=True)
class BoundImage:
    spec: KernelSpec
    data: bytes = field(repr=False)

    def __post_init__(self):
        if type(self.spec) is not KernelSpec or type(self.data) is not bytes:
            raise LaunchRejected("Expected immutable kernel specification and image bytes")
        raw, spec = self.data, self.spec
        if len(raw) != spec.cubin_bytes or digest(raw) != spec.cubin_sha256:
            raise LaunchRejected("Cubin length or digest mismatch")
        text = raw[spec.text_offset:spec.text_offset + spec.text_bytes]
        scaffold = raw[:spec.text_offset] + bytes(spec.text_bytes) + raw[spec.text_offset + spec.text_bytes:]
        if digest(text) != spec.text_sha256 or digest(scaffold) != spec.scaffold_sha256:
            raise LaunchRejected("Text/scaffold binding mismatch")

    @classmethod
    def verify(cls, spec: KernelSpec, raw: bytes) -> "BoundImage":
        return cls(spec, raw)


def load_registry(path: str | Path, expected_sha256: str) -> dict[str, KernelSpec]:
    """The approved registry digest must come from the installing code/release."""
    raw = Path(path).read_bytes()
    if digest(raw) != expected_sha256:
        raise LaunchRejected("Kernel registry differs from the approved release")
    try:
        doc = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise LaunchRejected("Invalid registry JSON") from exc
    if type(doc) is not dict:
        raise LaunchRejected("Registry must be an object")
    if doc.get("schema") != "rattle-softmax-launch-v1":
        raise LaunchRejected("Unsupported registry schema")
    if type(doc.get("kernels")) is not list:
        raise LaunchRejected("Registry kernels must be a list")
    try:
        specs = [KernelSpec(**s) for s in doc["kernels"]]
    except (TypeError, KeyError) as exc:
        raise LaunchRejected("Malformed kernel specification") from exc
    if len({s.kernel_id for s in specs}) != len(specs):
        raise LaunchRejected("Duplicate kernel identity")
    return {s.kernel_id: s for s in specs}


@dataclass(frozen=True)
class LaunchPlan:
    image: BoundImage
    rows: int
    columns: int
    causal: int
    grid_x: int
    elements: int
    buffers: tuple[Buffer, ...]

    @property
    def noop(self) -> bool:
        return self.rows == 0

    def c_parameters(self) -> tuple[Any, ...]:
        ptrs = tuple(C.c_uint64(b.address) for b in self.buffers)
        if self.image.spec.direction == "forward":
            return ptrs + (C.c_uint32(self.rows), C.c_uint32(self.columns), C.c_uint32(self.causal))
        return ptrs + (C.c_uint32(self.rows), C.c_uint32(self.columns))


def prepare_launch(native: NativeContracts, image: BoundImage, rows: int, columns: int,
                   buffers: tuple[Buffer, ...], *, causal: int = 0,
                   grid_x: int | None = None, block: tuple[int, int, int] = (256, 1, 1)) -> LaunchPlan:
    """Validate once before repeated launches with unchanged storage/shape.

    Numeric contents (NaN, infinity, SFU input domain) are kernel preconditions,
    not established by these address/geometry checks. No input values are read.
    """
    integer(rows, "rows")
    integer(columns, "columns")
    integer(causal, "causal", 0, U32_MAX)
    spec = image.spec
    if block != (spec.block_x, 1, 1) or any(type(v) is not int for v in block):
        raise LaunchRejected("Block dimensions do not match the pinned kernel")
    if not spec.min_n <= columns <= spec.max_n:
        raise LaunchRejected("Row width is outside the selected kernel's range")
    elements = native.call("checked_elements", rows, columns)
    if elements < 0:
        raise LaunchRejected("Shape exceeds the kernel's u32 element-index domain")
    wanted_grid = native.call("checked_grid", rows, spec.rows_per_cta)
    if wanted_grid < 0:
        raise LaunchRejected("Invalid row-to-CTA coverage")
    if grid_x is None:
        grid_x = wanted_grid
    integer(grid_x, "grid_x", 0, (1 << 31) - 1)
    if grid_x != wanted_grid:
        raise LaunchRejected("Grid omits rows or differs from the canonical launch")
    if spec.direction == "backward" and causal != 0:
        raise LaunchRejected("Backward takes its mask from the probabilities")
    buffers = tuple(buffers)
    expected_count = 2 if spec.direction == "forward" else 3
    if rows == 0:
        if buffers:
            raise LaunchRejected("Empty batches use an empty buffer tuple and perform no CUDA call")
        return LaunchPlan(image, rows, columns, causal, 0, 0, ())
    if len(buffers) != expected_count or any(type(b) is not Buffer for b in buffers):
        raise LaunchRejected("Wrong number or type of kernel buffers")
    needed = elements * 4
    for i, buf in enumerate(buffers):
        integer(buf.address, f"buffer[{i}].address", 1)
        integer(buf.capacity_bytes, f"buffer[{i}].capacity_bytes")
        end = native.call("checked_span_end", buf.address, buf.capacity_bytes, needed, spec.alignment)
        if end < 0:
            raise LaunchRejected(f"Buffer {i} is misaligned, too short or overflows")
        if spec.vector_width == 4 and native.call("vector4_eligible", columns, buf.address) != 1:
            raise LaunchRejected("Vector4 requires aligned bases and a four-element row stride")
    out = buffers[-1]
    for inp in buffers[:-1]:
        if native.call("disjoint_spans", inp.address, needed, out.address, needed) != 1:
            raise LaunchRejected("Output must not overlap an input span")
    return LaunchPlan(image, rows, columns, causal, grid_x, elements, buffers)


def small_row_addresses(rows: int, columns: int):
    """Independent integer model of eight warp-per-row CTAs; not GPU execution."""
    integer(rows, "rows", 0, (1 << 31) - 1)
    integer(columns, "columns", 1, 64)
    for block in range((rows + 7) // 8):
        for warp in range(8):
            row = block * 8 + warp
            if row >= rows:
                continue
            for lane in range(32):
                for part in range(2):
                    col = lane + part * 32
                    if col < columns:
                        yield row, col, row * columns + col
