#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the frozen 20 December 2026 coverage manifest from exact evidence.

This imports previous checker verdicts; it does not rerun or authenticate them.
The executable, evidence records and reviewed ELF reader are hash-pinned before
they are used. No paths or runtime addresses from receipts enter public output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from ledger import LedgerError, build_report, union_intervals, validate_manifest

PINNED = {
    "monitor": "8c9105dd283c8dbe5e58f7ec78d5c9696b89cd08a24d06ada9e5333978f95131",
    "native-c.json": "991081df9dbcef2fec70c838da6e1ffdce9574fb277a111a5651c58c08aa587c",
    "native-antt.json": "5088049ca206fe675ff4723c53516a599557deb673bf95d92f8321ba5801dd17",
    "native-antt-proof.json": "f0f99720a18e5d9ddfe011057951f98878e8ed425f28b4b7cc2ea7fbe7cc0001",
    "kernel-disk.json": "4de456030527e8492d8c0fcc6883ddac2217df4370558342963a9bcaa8b2cae8",
    "kernel-live.json": "9d7470fcc0de9904eefaac5378cd677fd3dafbe9d97dfb2ce1bbfc90ccadc958",
    "kernel-source.json": "e7b4ff2c050ca3008d01de522a60228f26c4f13e758d895771097e198efd7b27",
    "kernel-capture.json": "9b628676d079979aafbd2ae8a772587404542971600d089bd241823b9fba5830",
    "artifact-index.json": "43b446d484e6246be10916401ea40e96a6268fe577445546c53edf1fedccc234",
}
ELF_READER_SHA256 = "93e51c783fd0f213b8e692e49773c7d34e4666e7cc096a6f19a66f8b614cb097"
MAX_INPUT_BYTES = 2 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise LedgerError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def checked_read(path, expected):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    require(len(raw) <= MAX_INPUT_BYTES, "oversized pinned input: " + Path(path).name)
    require(digest(raw) == expected, "pinned input mismatch: " + Path(path).name)
    return raw


def load_pinned(directory):
    raw = {name: checked_read(Path(directory) / name, sha) for name, sha in PINNED.items()}
    parsed = {name: json.loads(data) for name, data in raw.items() if name.endswith(".json")}
    return raw, parsed


def artifact(key, sha, representation, instance, coordinate, unit, extent):
    return {"id": key, "sha256": sha, "representation": representation,
            "object_instance": instance, "coordinate_space": coordinate,
            "unit": unit, "extent": extent}


def node(key, dependencies=(), evidence=None, status="open", kind="unresolved"):
    return {"id": key, "kind": kind, "status": status,
            "dependencies": list(dependencies), "evidence_sha256": evidence}


def claim(key, artifact_id, node_id, prop, mode, ranges):
    return {"id": key, "artifact_id": artifact_id, "node_id": node_id,
            "property": prop, "mode": mode, "ranges": ranges}


def measurement(key, label, artifact_id, denominator, claims, reference=None):
    value = {"id": key, "label": label, "artifact_id": artifact_id,
             "denominator": denominator, "claim_ids": claims,
             "kind": "selection_ratio" if reference is None else "reference_normalized"}
    if reference is not None:
        value["reference_artifact_id"] = reference
    return value


def make_snapshot(directory, elf_reader):
    raw, data = load_pinned(directory)
    # Execute only the exact previously reviewed reader, from the verified bytes.
    # This avoids importing changed bytes between a path check and module loading.
    reader = checked_read(elf_reader, ELF_READER_SHA256)
    namespace = {"__name__": "pinned_coverage_elf_reader"}
    exec(compile(reader, "<pinned ELF reader>", "exec"), namespace)
    image = namespace["Image"](raw["monitor"])
    c = data["native-c.json"]
    a = data["native-antt.json"]
    proof = data["native-antt-proof.json"]
    disk, live, source = (data[x] for x in ("kernel-disk.json", "kernel-live.json", "kernel-source.json"))
    capture, index = data["kernel-capture.json"], data["artifact-index.json"]
    require(c["status"] == a["status"] == proof["status"] == "passed", "incomplete native evidence")
    require(c["elf_sha256"] == a["elf_sha256"] == PINNED["monitor"], "wrong executable binding")
    require(a["proof_receipt_sha256"] == PINNED["native-antt-proof.json"], "wrong AnTT proof binding")
    require(proof["returncode"] == 0 and proof["input_observations_unchanged"] is True,
            "AnTT source check was not accepted")
    require(c["inputs_unchanged_at_finish"] is True and a["input_observations_unchanged"] is True,
            "changed native evidence inputs")

    exports = []
    symbol_mapping = []
    for name in ("rt_child_spawn", "rt_child_wait", "rt_child_stop", "rt_child_release"):
        address, code, offset = image.function(name, ".text")
        require(len(code) == c["coverage_counts"]["symbol_sizes"][name], "C symbol size mismatch")
        exports.append([offset, offset + len(code)])
        symbol_mapping.append({"section": ".text", "symbol": name, "file_offset": offset,
                               "size": len(code), "sha256": digest(code)})
    nodes = []
    claims = []
    c_claims = []
    for item in c["proofs"]:
        require(item["accepted"] is True and item["answers"] == ["sat", "unsat"], "unaccepted C query")
        function = "rt_child_release" if item["name"].startswith("rt_child_release") else "rt_child_wait"
        address, code, offset = image.function(function, ".text")
        require(item["function_entry_address"] == address and item["symbol_sha256"] == digest(code),
                "C receipt does not describe the exact symbol")
        ranges = []
        for r in item["reachable_instruction_ranges"]:
            lo, hi = r["start_address"] - address, r["end_address_exclusive"] - address
            require(0 <= lo < hi <= len(code) and hi - lo == r["length"], "invalid C instruction range")
            ranges.append([offset + lo, offset + hi])
        key = item["name"]
        c_claims.append(key)
        deps = ["restricted_x86_model", "solver_trust", "loader_and_stack", "libc_implementations"]
        nodes.append(node(key, deps, PINNED["native-c.json"], "accepted", "theorem"))
        claims.append(claim(key, "monitor", key, "c_bridge_partial_contract", "conditional_contract", ranges))

    ant_ranges = []
    envelopes = []
    seen_symbols = set()
    for site in a["sites"]:
        address, code, offset = image.function(site["symbol"], ".rattle.text")
        lo = site["relative_offset"]
        selected = bytes.fromhex(site["bytes"])
        require(type(lo) is int and 0 <= lo and lo + len(selected) <= len(code),
                "AnTT site outside symbol")
        require(code[lo:lo + len(selected)] == selected and len(selected) == 3, "AnTT site byte mismatch")
        require(site["symbol_address"] == address and site["symbol_size"] == len(code), "AnTT symbol mismatch")
        require(site["file_offset"] == offset + lo, "AnTT file coordinate mismatch")
        ant_ranges.append([offset + lo, offset + lo + len(selected)])
        if site["symbol"] not in seen_symbols:
            seen_symbols.add(site["symbol"])
            envelopes.append([offset, offset + len(code)])
            symbol_mapping.append({"section": ".rattle.text", "symbol": site["symbol"],
                                   "file_offset": offset, "size": len(code), "sha256": digest(code)})
    require(len(ant_ranges) == 6 and sum(b-a for a,b in union_intervals(ant_ranges)) == 18,
            "unexpected AnTT site count")
    nodes.append(node("antt_instruction_facts", ["antt_checker_trust", "x86_definition_model"],
                      PINNED["native-antt-proof.json"], "accepted", "theorem"))
    claims.append(claim("antt_sites", "monitor", "antt_instruction_facts", "instruction_body_and_decode",
                        "instruction_semantics", ant_ranges))

    require(disk["complete"] is True and live["complete"] is True, "incomplete kernel receipts")
    require(disk["status"] == live["status"] == "proved_under_stated_model", "unaccepted kernel model check")
    require(disk["image_sha256"] == live["image_sha256"] == index["kernel_image_sha256"], "kernel identity mismatch")
    require(disk["text_bytes"] == live["text_bytes"] == index["kernel_text_size"], "kernel denominator mismatch")
    require(live["snapshot_receipt_sha256"] == PINNED["kernel-capture.json"], "runtime capture identity mismatch")
    for record in (disk, live):
        require(record["queries"][0]["result"] == "unsat" and
                all(x["result"] == "sat" for x in record["queries"][1:]), "kernel query not accepted")
    require(capture["status"] == "captured" and capture["continuous_runtime_stability_proved"] is False,
            "capture scope mismatch")
    live_bytes = bytearray()
    capture_mapping = []
    live_ranges = []
    for item in capture["selected_ranges"]:
        code = bytes.fromhex(item["bytes_hex"])
        require(len(code) == item["size"] and digest(code) == item["sha256"], "capture bytes mismatch")
        base = int(item["address"], 16)
        local = len(live_bytes)
        capture_mapping.append({"symbol": item["name"], "capture_offset": local,
                                "size": len(code), "sha256": digest(code)})
        for r in live["covered_ranges"]:
            lo, hi = int(r["start"],16), int(r["end_exclusive"],16)
            if base <= lo < hi <= base + len(code):
                require(hi-lo == r["bytes"], "runtime range size mismatch")
                live_ranges.append([local + lo-base, local + hi-base])
        live_bytes.extend(code)
    require(sum(b-a for a,b in union_intervals(live_ranges)) == live["covered_instruction_bytes"] == 44,
            "runtime range mapping incomplete")
    kernel_deps = ["restricted_x86_model", "solver_trust", "kernel_memory_and_stability"]
    nodes.extend([
        node("kernel_disk_contract", kernel_deps, PINNED["kernel-disk.json"], "accepted", "theorem"),
        node("kernel_capture_contract", kernel_deps, PINNED["kernel-live.json"], "accepted", "theorem"),
    ])
    claims.extend([
        claim("kernel_disk_ranges", "kernel_text", "kernel_disk_contract", "pidfd_pid_partial_contract",
              "conditional_contract", index["kernel_selected_text_offsets"]),
        claim("kernel_capture_ranges", "kernel_capture", "kernel_capture_contract", "pidfd_pid_partial_contract",
              "conditional_contract", live_ranges),
    ])

    require(source["linux_commit"] == index["source_commit"], "Linux source version mismatch")
    require(all(q["failed"] == 0 and q["coverage_reached"] == q["coverage_goals"] for q in source["queries"]),
            "unaccepted source query")
    # A canonical disjoint sum of source-file line spaces, described by a manifest.
    source_mapping = []
    source_ranges = []
    cursor = 0
    for item in index["source_files"]:
        require(source["source_files"][item["path"]] == item["sha256"], "source file identity mismatch")
        source_mapping.append({"path": item["path"], "sha256": item["sha256"],
                               "line_offset": cursor, "line_count": item["lines"]})
        for r in item["selected_ranges"]:
            require(1 <= r["start_line"] <= r["end_line"] <= item["lines"], "source range outside file")
            require(r["lines"] == r["end_line"]-r["start_line"]+1, "source range size mismatch")
            source_ranges.append([cursor+r["start_line"]-1, cursor+r["end_line"]])
        cursor += item["lines"]
    require(cursor == source["pinned_input_file_lines"] == 11084, "source denominator mismatch")
    require(sum(b-a for a,b in union_intervals(source_ranges)) == source["selected_source_range_lines"] == 223,
            "source selection mismatch")
    nodes.append(node("kernel_source_contracts", ["cbmc_trust", "linux_dependency_contracts"],
                      PINNED["kernel-source.json"], "accepted", "theorem"))
    claims.append(claim("kernel_source_ranges", "linux_source_bundle", "kernel_source_contracts",
                        "selected_linux_source_contracts", "source_contract", source_ranges))
    for key in ["restricted_x86_model", "solver_trust", "loader_and_stack", "libc_implementations",
                "antt_checker_trust", "x86_definition_model", "kernel_memory_and_stability",
                "cbmc_trust", "linux_dependency_contracts"]:
        nodes.append(node(key, status="assumed", kind="assumption"))
    nodes.extend([
        node("full_core_theorem"), node("effect_aware_foreign_link"), node("adapter_control_flow"),
        node("stack_ownership"), node("scheduler_concurrency_signals"), node("continuous_runtime_stability"),
        node("source_runtime_refinement"),
        node("complete_adapter", ["antt_instruction_facts", "adapter_control_flow", "stack_ownership",
                                  "effect_aware_foreign_link"]),
        node("whole_native", ["full_core_theorem", "complete_adapter", "libc_implementations",
                              "scheduler_concurrency_signals", "source_runtime_refinement", *c_claims]),
    ])
    artifacts = [
        artifact("monitor", PINNED["monitor"], "linked_elf", "rattle-monitor-20261220-0247",
                 "artifact_byte_offset", "byte", [[0,len(raw["monitor"])]]),
        artifact("kernel_text", index["kernel_text_sha256"], "disk_kernel",
                 "ubuntu-6.8.0-107-generic-text-section", "artifact_byte_offset", "byte",
                 [[0,index["kernel_text_size"]]]),
        artifact("kernel_capture", digest(live_bytes), "runtime_capture",
                 "capture-receipt-"+PINNED["kernel-capture.json"], "capture_byte_offset", "byte",
                 [[0,len(live_bytes)]]),
        artifact("linux_source_bundle", digest(canonical(source_mapping)), "source_text",
                 "linux-v6.8-four-file-line-space-manifest", "line_index", "line", [[0,cursor]]),
    ]
    measurements = [
        measurement("c_bridge", "C contracts: unique selected instruction bytes / four C export envelopes",
                    "monitor", exports, c_claims),
        measurement("antt_sites", "AnTT instruction facts: selected bytes / two wrapper and adapter envelopes",
                    "monitor", envelopes, ["antt_sites"]),
        measurement("native_location_union", "Heterogeneous C and AnTT location union / six named symbol envelopes",
                    "monitor", exports+envelopes, c_claims+["antt_sites"]),
        measurement("kernel_disk", "Disk kernel selected instruction bytes / pinned text section",
                    "kernel_text", [[0,index["kernel_text_size"]]], ["kernel_disk_ranges"]),
        measurement("kernel_capture", "Captured selected instruction bytes / this 68-byte capture bundle",
                    "kernel_capture", [[0,len(live_bytes)]], ["kernel_capture_ranges"]),
        measurement("kernel_capture_reference", "Captured selection normalized to the distinct disk text size",
                    "kernel_capture", [[0,index["kernel_text_size"]]], ["kernel_capture_ranges"], "kernel_text"),
        measurement("linux_source", "Selected source lines / four pinned Linux input files",
                    "linux_source_bundle", [[0,cursor]], ["kernel_source_ranges"]),
    ]
    manifest = {"schema_version":1,"artifacts":artifacts,"nodes":nodes,"claims":claims,
                "measurements":measurements,
                "goals":["whole_native","complete_adapter","continuous_runtime_stability"]}
    validate_manifest(manifest)
    provenance = {
        "schema_version":1,"evidence_inputs":PINNED,"elf_reader_sha256":ELF_READER_SHA256,
        "monitor_symbols":symbol_mapping,"source_bundle_manifest":source_mapping,
        "capture_bundle_manifest":capture_mapping,"kernel_parent_image_sha256":index["kernel_image_sha256"],
        "scope":"Imported pinned accepted records; identity and accounting checked here; prior behavioral proofs not rerun.",
        "source_bundle_digest_rule":"SHA256 of UTF-8 sorted-key compact JSON of source_bundle_manifest plus newline.",
        "runtime_coordinates":"Offsets in selected_ranges order; no live addresses, boot IDs or relocation slide are published.",
        "whole_native_proved":False,"compiler_or_kernel_correctness_percentage":None,
    }
    return manifest, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--elf-reader", type=Path, default=Path(__file__).resolve().parents[1]/"abi/image.py")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; never replaces existing results")
    args = parser.parse_args()
    try:
        manifest, provenance = make_snapshot(args.inputs, args.elf_reader)
        report = build_report(manifest)
        args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, value in [("manifest.json",manifest),("provenance.json",provenance),("report.json",report)]:
            (args.output/name).write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")
        print(json.dumps({"status":"accounted","whole_native_proved":False,
                          "measurements":len(manifest["measurements"]),"output":str(args.output)}))
    except (LedgerError, OSError, KeyError, ValueError) as error:
        print("snapshot rejected: "+str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
