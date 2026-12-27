#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent host-composition tests using the actual qualified native library.

No CUDA API is imported or called. Device addresses are declared integer spans,
not allocated GPU buffers. Eight-row/vector4 specs are hypothetical host-plan
fixtures made with dataclasses.replace; they are NOT qualified v2 GPU binaries.

Usage:
  python test_launch_plans.py --library /path/to/proved.so \
    --receipt /path/to/build_receipt.json --fixtures-dir /path/to/cubins \
    --output /path/to/composition_receipt.json

The fixtures directory must contain the pinned v1 fwd.cubin and bwd.cubin.
There is deliberately no Python native-contract fallback or reference shim.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import time

import checked_launch as cl


BASE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CountedNative:
    """Count real NativeContracts.call invocations without changing results."""
    def __init__(self, native):
        self.native = native
        self.calls = Counter()

    def call(self, name, *args):
        self.calls[name] += 1
        return self.native.call(name, *args)


class Suite:
    def __init__(self):
        self.cases = []

    def case(self, name, kind, category, operation):
        require(not any(c["name"] == name for c in self.cases), "duplicate case name")
        row = {"name": name, "kind": kind, "category": category}
        try:
            operation()
        except Exception as exc:
            row.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        else:
            row["status"] = "passed"
        self.cases.append(row)

    def reject(self, name, category, operation):
        def run():
            try:
                operation()
            except cl.LaunchRejected:
                return
            raise AssertionError("invalid input was accepted instead of LaunchRejected")
        self.case(name, "rejection", category, run)


def buffers_for(rows, columns, direction, *, base=0x100000):
    needed = rows * columns * 4
    spacing = (needed + 4095) // 4096 * 4096 + 4096
    count = 2 if direction == "forward" else 3
    owner = object()
    return tuple(cl.Buffer(base + i * spacing, needed, owner) for i in range(count))


def exercise(suite, native, specs, images, registry_raw, temp):
    fwd, bwd = images["v1-fwd"], images["v1-bwd"]
    fwd_raw, bwd_raw = fwd.data, bwd.data

    def accepted(image, rows, columns, *, declared=None, **kwargs):
        buffers = declared if declared is not None else buffers_for(rows, columns, image.spec.direction)
        if rows == 0 and declared is None:
            buffers = ()
        plan = cl.prepare_launch(native, image, rows, columns, buffers, **kwargs)
        require(plan.elements == rows * columns, "wrong element count")
        require(plan.grid_x == (rows + image.spec.rows_per_cta - 1) // image.spec.rows_per_cta,
                "wrong canonical grid")
        require(plan.noop == (rows == 0), "wrong empty-batch classification")
        require(plan.buffers == buffers, "buffer identity/descriptor changed")
        if rows:
            values = [p.value for p in plan.c_parameters()]
            expected = [b.address for b in buffers] + [rows, columns]
            if image.spec.direction == "forward":
                expected.append(kwargs.get("causal", 0))
            require(values == expected, "C parameter order or width mismatch")
        return plan

    # The released registry has only actual v1 kernels. Replaced geometry below
    # checks planning arithmetic only; no claim is made about its cubin behavior.
    suite.case("registry_only_pinned_v1", "acceptance", "registry",
               lambda: require(set(specs) == {"v1-fwd", "v1-bwd"}, "unexpected published kernel"))
    for label, image in (("forward", fwd), ("backward", bwd)):
        for rows, cols in ((1, 1), (7, 31), (8, 32), (9, 33), (17, 63),
                           (17, 64), (17, 65), (9, 129), (1, 4096)):
            suite.case(f"{label}_accepted_B{rows}_N{cols}", "acceptance", "real_v1_plan",
                       lambda image=image, rows=rows, cols=cols: accepted(image, rows, cols))
        suite.case(f"{label}_zero_batch", "acceptance", "zero_batch",
                   lambda image=image: accepted(image, 0, 33))
        suite.reject(f"{label}_zero_batch_buffers", "zero_batch",
                     lambda image=image: cl.prepare_launch(native, image, 0, 32,
                         buffers_for(1, 32, image.spec.direction)))
        suite.reject(f"{label}_zero_batch_grid", "zero_batch",
                     lambda image=image: cl.prepare_launch(native, image, 0, 32, (), grid_x=1))

    for rows, cols in (((1 << 31) - 1, 1), ((1 << 31) - 1, 2), (1 << 20, 4095)):
        suite.case(f"descriptor_boundary_B{rows}_N{cols}", "acceptance", "integer_bounds",
                   lambda rows=rows, cols=cols: accepted(fwd, rows, cols))
    suite.case("forward_causal_enabled", "acceptance", "parameters",
               lambda: accepted(fwd, 9, 65, causal=1))
    suite.case("scalar_4byte_not_16byte_aligned", "acceptance", "alignment",
               lambda: accepted(fwd, 9, 33, declared=buffers_for(9, 33, "forward", base=0x100004)))
    needed = 8 * 64 * 4
    adjacent = (cl.Buffer(0x100000, needed), cl.Buffer(0x100000 + needed, needed))
    suite.case("adjacent_half_open_spans", "acceptance", "aliasing",
               lambda: accepted(fwd, 8, 64, declared=adjacent))
    inp_alias = (cl.Buffer(0x100000, needed), cl.Buffer(0x100000, needed), cl.Buffer(0x200000, needed))
    suite.case("backward_readonly_inputs_alias", "acceptance", "aliasing",
               lambda: accepted(bwd, 8, 64, declared=inp_alias))
    # Capacity can describe a larger allocation. Only touched spans must be
    # disjoint, so unused capacity overlap is not an input/output data race.
    unused_overlap = (cl.Buffer(0x100000, 2 * needed), cl.Buffer(0x100000 + needed, needed))
    suite.case("unused_capacity_overlap", "acceptance", "aliasing",
               lambda: accepted(fwd, 8, 64, declared=unused_overlap))

    good = buffers_for(8, 64, "forward")
    bad_values = (-1, True, 1.5, "1", None, 1 << 63)
    for field in ("rows", "columns", "causal", "grid_x"):
        for index, value in enumerate(bad_values):
            if field == "grid_x" and value is None:
                suite.case("grid_x_none_computes_canonical_grid", "acceptance", "geometry",
                           lambda: accepted(fwd, 8, 64, grid_x=None))
                continue
            def invalid(field=field, value=value):
                args = {"rows": 8, "columns": 64, "causal": 0, "grid_x": 8}
                args[field] = value
                return cl.prepare_launch(native, fwd, buffers=good, **args)
            suite.reject(f"invalid_{field}_{index}", "integer_bounds", invalid)
    for rows, cols in (((1 << 31), 1), (1 << 20, 4096), (1, 0), (1, 4097)):
        suite.reject(f"shape_domain_B{rows}_N{cols}", "integer_bounds",
                     lambda rows=rows, cols=cols: cl.prepare_launch(native, fwd, rows, cols, good))
    suite.reject("causal_u32_overflow", "integer_bounds",
                 lambda: cl.prepare_launch(native, fwd, 8, 64, good, causal=1 << 32))
    suite.reject("backward_causal_argument", "parameters",
                 lambda: cl.prepare_launch(native, bwd, 8, 64, buffers_for(8, 64, "backward"), causal=1))
    for grid in (0, 7, 9, (1 << 31)):
        suite.reject(f"wrong_grid_{grid}", "geometry",
                     lambda grid=grid: cl.prepare_launch(native, fwd, 8, 64, good, grid_x=grid))
    for index, block in enumerate(((128, 1, 1), (256, 2, 1), (256, 1, 2),
                                   (256, 1), (256.0, 1, 1), (256, True, 1))):
        suite.reject(f"wrong_block_{index}", "geometry",
                     lambda block=block: cl.prepare_launch(native, fwd, 8, 64, good, block=block))
    for index, declared in enumerate(((), good[:1], good + good[:1], (object(), good[1]))):
        suite.reject(f"wrong_buffers_{index}", "buffers",
                     lambda declared=declared: cl.prepare_launch(native, fwd, 8, 64, declared))
    for slot in range(2):
        for label, bad in (("short", cl.Buffer(good[slot].address, needed - 1)),
                           ("negative_capacity", cl.Buffer(good[slot].address, -1)),
                           ("null", cl.Buffer(0, needed)),
                           ("negative_address", cl.Buffer(-4, needed)),
                           ("signed64_address", cl.Buffer(1 << 63, needed)),
                           ("unsigned64_address", cl.Buffer((1 << 64) - 16, needed)),
                           ("capacity_overflow", cl.Buffer(good[slot].address, cl.I64_MAX)),
                           ("address_end_overflow", cl.Buffer(cl.I64_MAX - 3, 8)),
                           ("bool_address", cl.Buffer(True, needed)),
                           ("float_capacity", cl.Buffer(good[slot].address, float(needed)))):
            changed = list(good)
            changed[slot] = bad
            suite.reject(f"buffer{slot}_{label}", "buffers",
                         lambda changed=tuple(changed): cl.prepare_launch(native, fwd, 8, 64, changed))
        for offset in (1, 2, 3):
            changed = list(good)
            changed[slot] = replace(good[slot], address=good[slot].address + offset)
            suite.reject(f"buffer{slot}_misaligned_{offset}", "alignment",
                         lambda changed=tuple(changed): cl.prepare_launch(native, fwd, 8, 64, changed))
    for offset in (0, 4, needed - 4, -4):
        overlaps = (good[0], cl.Buffer(good[0].address + offset, needed))
        suite.reject(f"output_overlap_{offset}", "aliasing",
                     lambda overlaps=overlaps: cl.prepare_launch(native, fwd, 8, 64, overlaps))
    for input_slot in (0, 1):
        declared = list(buffers_for(8, 64, "backward"))
        declared[-1] = replace(declared[-1], address=declared[input_slot].address)
        suite.reject(f"backward_overlap_input{input_slot}", "aliasing",
                     lambda declared=tuple(declared): cl.prepare_launch(native, bwd, 8, 64, declared))

    small_spec = replace(fwd.spec, kernel_id="HOST_PLAN_FIXTURE_eight_rows", rows_per_cta=8, max_n=64)
    small = cl.BoundImage.verify(small_spec, fwd_raw)
    vector_spec = replace(fwd.spec, kernel_id="HOST_PLAN_FIXTURE_vector4", vector_width=4, alignment=16)
    vector = cl.BoundImage.verify(vector_spec, fwd_raw)
    for rows in (0, 1, 7, 8, 9, 17):
        for cols in (1, 31, 32, 33, 63, 64):
            suite.case(f"HOST_FIXTURE_small_plan_B{rows}_N{cols}", "acceptance", "hypothetical_geometry",
                       lambda rows=rows, cols=cols: accepted(small, rows, cols))
            def mapping(rows=rows, cols=cols):
                got = list(cl.small_row_addresses(rows, cols))
                expected = {(row, col, row * cols + col) for row in range(rows) for col in range(cols)}
                require(len(got) == len(expected), "duplicate or omitted mapped element")
                require(set(got) == expected, "mapping differs from Cartesian-product oracle")
                # Include an extra block: every out-of-range row must be rejected.
                for block in range((rows + 7) // 8 + 1):
                    for warp in range(8):
                        value = native.call("small_row", block, warp, rows)
                        row = block * 8 + warp
                        require(value == (row if row < rows else -1), "native partial-block row mismatch")
            suite.case(f"mapping_B{rows}_N{cols}", "coverage", "small_row_mapping", mapping)
    suite.reject("HOST_FIXTURE_small_N65", "hypothetical_geometry",
                 lambda: accepted(small, 9, 65))
    suite.reject("HOST_FIXTURE_small_wrong_grid", "hypothetical_geometry",
                 lambda: cl.prepare_launch(native, small, 9, 64, buffers_for(9, 64, "forward"), grid_x=9))
    for cols in (33, 63, 64, 65, 128, 129, 4096):
        if cols % 4 == 0:
            suite.case(f"HOST_FIXTURE_vector_N{cols}", "acceptance", "hypothetical_vector",
                       lambda cols=cols: accepted(vector, 9, cols))
        else:
            suite.reject(f"HOST_FIXTURE_vector_stride_N{cols}", "hypothetical_vector",
                         lambda cols=cols: accepted(vector, 9, cols))
    for offset in (4, 8, 12):
        suite.reject(f"HOST_FIXTURE_vector_alignment_{offset}", "hypothetical_vector",
                     lambda offset=offset: accepted(vector, 9, 64,
                         declared=buffers_for(9, 64, "forward", base=0x100000 + offset)))

    for label, image in (("fwd", fwd), ("bwd", bwd)):
        raw, spec = image.data, image.spec
        suite.case(f"{label}_artifact_binding", "acceptance", "artifact",
                   lambda raw=raw, spec=spec: cl.BoundImage.verify(spec, raw))
        for location, offset in (("scaffold", 0), ("text", spec.text_offset)):
            altered = raw[:offset] + bytes([raw[offset] ^ 1]) + raw[offset + 1:]
            suite.reject(f"{label}_{location}_mutation", "artifact",
                         lambda altered=altered, spec=spec: cl.BoundImage.verify(spec, altered))
            # Updating the whole-image hash alone must not bypass the independent
            # text/scaffold hash binding.
            updated = replace(spec, cubin_sha256=cl.digest(altered))
            suite.reject(f"{label}_{location}_partial_rebind", "artifact",
                         lambda altered=altered, updated=updated: cl.BoundImage.verify(updated, altered))
            suite.reject(f"{label}_{location}_constructor_bypass", "artifact",
                         lambda altered=altered, spec=spec: accepted(cl.BoundImage(spec, altered), 1, 32))
        for description, wrong in (("truncated", raw[:-1]), ("extended", raw + b"\0"),
                                   ("mutable", bytearray(raw))):
            suite.reject(f"{label}_artifact_{description}", "artifact",
                         lambda wrong=wrong, spec=spec: cl.BoundImage.verify(spec, wrong))

    for name, changes in (
        ("rows_per_cta_bool", {"rows_per_cta": True}),
        ("rows_per_cta_float", {"rows_per_cta": 1.0}),
        ("vector_width_bool", {"vector_width": True}),
        ("min_n_float", {"min_n": 1.0}),
        ("max_n_float", {"max_n": 4096.0}),
        ("sm_float", {"sm": 75.0}),
        ("block_x_float", {"block_x": 256.0}),
        ("unsupported_rows", {"rows_per_cta": 4}),
        ("small_width_too_large", {"rows_per_cta": 8, "max_n": 65}),
        ("alignment_mismatch", {"vector_width": 4, "alignment": 4}),
        ("unsupported_sm", {"sm": 80}),
        ("text_misaligned", {"text_offset": fwd.spec.text_offset + 1}),
        ("text_empty", {"text_bytes": 0}),
        ("text_exceeds_blob", {"text_bytes": fwd.spec.cubin_bytes + 16}),
        ("hash_invalid", {"cubin_sha256": "x" * 64}),
        ("direction_invalid", {"direction": "sideways"}),
    ):
        suite.reject(f"spec_{name}", "registry",
                     lambda changes=changes: replace(fwd.spec, **changes))

    original = json.loads(registry_raw)
    semantic_docs = [
        ("wrong_schema", {**original, "schema": "unsupported"}),
        ("missing_schema", {"kernels": original["kernels"]}),
        ("duplicate_id", {**original, "kernels": [original["kernels"][0]] * 2}),
        ("non_object", []),
        ("missing_kernels", {"schema": original["schema"]}),
        ("kernels_non_list", {**original, "kernels": {}}),
        ("kernel_non_object", {**original, "kernels": [None]}),
        ("missing_kernel_field", {**original, "kernels": [{k: v for k, v in original["kernels"][0].items() if k != "entry"}]}),
        ("extra_kernel_field", {**original, "kernels": [{**original["kernels"][0], "surprise": 1}]}),
    ]
    for name, doc in semantic_docs:
        path = temp / f"registry_{name}.json"
        raw = json.dumps(doc).encode()
        path.write_bytes(raw)
        suite.reject(f"manifest_{name}", "registry",
                     lambda path=path, raw=raw: cl.load_registry(path, cl.digest(raw)))
    altered_path = temp / "registry_changed_bytes.json"
    altered_path.write_bytes(registry_raw + b"\n")
    suite.reject("manifest_digest_mutation", "registry",
                 lambda: cl.load_registry(altered_path, cl.digest(registry_raw)))
    invalid_json = temp / "registry_invalid_json.json"
    invalid_json.write_bytes(b"{broken")
    suite.reject("manifest_invalid_json", "registry",
                 lambda: cl.load_registry(invalid_json, sha_file(invalid_json)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--fixtures-dir", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=BASE / "kernel_registry.json")
    parser.add_argument("--registry-sha256", help="Optional independently pinned registry digest")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    report = {
        "schema": "rattle.softmax.launch.composition-tests.v1",
        "started_at_unix": started,
        "status": "running",
        "actual_native_library_loaded": False,
        "cuda_calls": 0,
        "gpu_execution": False,
        "boundaries": [
            "Python composition tests are not a formal proof of the wrapper, CUDA driver, or GPU.",
            "Address spans are declared host integers; allocation provenance is not tested here.",
            "Eight-row and vector4 specs are hypothetical host-plan fixtures, not real v2 binaries.",
            "No native-contract reference shim or fallback is used.",
        ],
    }
    suite = Suite()
    native = None
    try:
        report["inputs"] = {"library_sha256": sha_file(args.library),
                            "build_receipt_sha256": sha_file(args.receipt),
                            "registry_sha256": sha_file(args.registry),
                            "wrapper_sha256": sha_file(Path(cl.__file__)),
                            "test_sha256": sha_file(__file__)}
        native = CountedNative(cl.NativeContracts(args.library, args.receipt))
        report["actual_native_library_loaded"] = True
        registry_raw = args.registry.read_bytes()
        expected = args.registry_sha256 or cl.digest(registry_raw)
        specs = cl.load_registry(args.registry, expected)
        images = {key: cl.BoundImage.verify(specs[key], (args.fixtures_dir / name).read_bytes())
                  for key, name in (("v1-fwd", "fwd.cubin"), ("v1-bwd", "bwd.cubin"))}
        report["fixture_hashes"] = {key: cl.digest(image.data) for key, image in images.items()}
        with tempfile.TemporaryDirectory(prefix="rattle-launch-composition-") as tmp:
            exercise(suite, native, specs, images, registry_raw, Path(tmp))
    except Exception as exc:
        report["setup_or_runner_error"] = {"type": type(exc).__name__, "message": str(exc)}
    report["cases"] = suite.cases
    report["total"] = len(suite.cases)
    report["passed"] = sum(c["status"] == "passed" for c in suite.cases)
    report["failed"] = sum(c["status"] == "failed" for c in suite.cases)
    report["by_category"] = {
        category: {status: sum(c["category"] == category and c["status"] == status for c in suite.cases)
                   for status in ("passed", "failed")}
        for category in sorted({c["category"] for c in suite.cases})
    }
    report["passed_by_kind"] = dict(Counter(c["kind"] for c in suite.cases if c["status"] == "passed"))
    report["native_calls_by_export"] = dict(native.calls) if native is not None else {}
    report["native_calls_total"] = sum(report["native_calls_by_export"].values())
    report["finished_at_unix"] = time.time()
    report["elapsed_s"] = round(time.time() - started, 6)
    report["status"] = "passed" if suite.cases and not report["failed"] and "setup_or_runner_error" not in report else "failed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("status", "total", "passed", "failed", "native_calls_total")}))
    for case in suite.cases:
        if case["status"] == "failed":
            print(json.dumps(case))
    if "setup_or_runner_error" in report:
        print(json.dumps(report["setup_or_runner_error"]))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
