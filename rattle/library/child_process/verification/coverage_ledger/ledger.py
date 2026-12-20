#!/usr/bin/env python3
"""Strict, representation-scoped accounting of declared proof evidence.

This ledger validates declarations and counts selections. It neither authenticates
receipts nor checks the mathematical claims to which their hashes refer.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
import json
from math import gcd
from pathlib import Path
import re
import sys
import unicodedata

MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_RECORDS = 4096
MAX_INTERVALS = 50000
MAX_EDGES = 32768
MAX_CLAIM_REFERENCES = 32768
MAX_GRAPH_STEPS = 262144
MAX_REPORT_ITEMS = 262144
MAX_ENDPOINT = (1 << 64) - 1
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")
REPRESENTATIONS = {"source_text", "linked_elf", "disk_kernel", "runtime_capture"}
COORDINATES = {"artifact_byte_offset", "elf_virtual_address", "line_index", "capture_byte_offset"}
NODE_KINDS = {"theorem", "assumption", "test", "identity", "unresolved"}
STATUSES = {"accepted", "assumed", "open", "rejected"}
CLAIM_MODES = {"conditional_contract", "instruction_semantics", "source_contract", "selection"}


class LedgerError(ValueError):
    """The input is malformed or asks for an invalid measurement."""


def _check(condition, message):
    if not condition:
        raise LedgerError(message)


def _keys(value, required, optional=(), where="object"):
    _check(type(value) is dict, f"{where}: expected an object")
    actual = set(value)
    _check(all(type(k) is str for k in actual), f"{where}: keys must be strings")
    _check(set(required) <= actual, f"{where}: missing fields {sorted(set(required) - actual)}")
    _check(actual <= set(required) | set(optional),
           f"{where}: unknown fields {sorted(actual - set(required) - set(optional))}")


def _identifier(value, where):
    _check(type(value) is str and _ID.fullmatch(value) is not None,
           f"{where}: expected an ASCII identifier of 1..128 characters")
    return value


def _text(value, where, maximum=512):
    _check(type(value) is str and 0 < len(value) <= maximum,
           f"{where}: expected text of 1..{maximum} characters")
    _check(unicodedata.normalize("NFC", value) == value,
           f"{where}: text must use NFC normalization")
    _check(not any(unicodedata.category(c).startswith("C") for c in value),
           f"{where}: control, surrogate, private-use and unassigned characters are forbidden")
    return value


def _sha(value, where, nullable=False):
    if nullable and value is None:
        return
    _check(type(value) is str and _SHA.fullmatch(value) is not None,
           f"{where}: expected a lowercase SHA-256 hex digest")


def _enum(value, allowed, where):
    _check(type(value) is str and value in allowed, f"{where}: invalid value {value!r}")


def _array(value, where, maximum=MAX_RECORDS):
    _check(type(value) is list and len(value) <= maximum,
           f"{where}: expected an array of at most {maximum} elements")
    return value


def _ids(value, where):
    values = _array(value, where)
    for item in values:
        _identifier(item, where)
    _check(len(set(values)) == len(values), f"{where}: duplicate identifiers")
    return values


def union_intervals(intervals):
    """Return the sorted disjoint union of nonempty half-open u64 intervals.

    Adjacent intervals coalesce. Endpoints are mathematical integers, not Python
    booleans. No per-byte allocation or enumeration occurs.
    """
    _check(type(intervals) in (list, tuple) and len(intervals) <= MAX_INTERVALS,
           f"intervals: expected at most {MAX_INTERVALS} intervals")
    rows = []
    for pair in intervals:
        _check(type(pair) in (list, tuple) and len(pair) == 2,
               "interval: expected a pair")
        lo, hi = pair
        _check(type(lo) is int and type(hi) is int,
               "interval endpoints must be integers, not booleans")
        _check(0 <= lo < hi <= MAX_ENDPOINT,
               "interval must be nonempty, ordered, and within u64 endpoints")
        rows.append((lo, hi))
    result = []
    for lo, hi in sorted(rows):
        if result and lo <= result[-1][1]:
            result[-1][1] = max(result[-1][1], hi)
        else:
            result.append([lo, hi])
    return result


def _size(intervals):
    return sum(hi - lo for lo, hi in intervals)


def _within(inner, outer):
    j = 0
    for lo, hi in inner:
        while j < len(outer) and outer[j][1] <= lo:
            j += 1
        if j == len(outer) or outer[j][0] > lo or outer[j][1] < hi:
            return False
    return True


def _indexed(rows, where):
    result = {}
    for row in _array(rows, where):
        _check(type(row) is dict, f"{where}: expected objects")
        key = _identifier(row.get("id"), where + ".id")
        _check(key not in result, f"{where}: duplicate id {key}")
        result[key] = row
    return result


def validate_manifest(manifest):
    """Validate without trusting hash labels or touching any referenced files."""
    _keys(manifest, ("schema_version", "artifacts", "nodes", "claims", "measurements"),
          ("goals",))
    _check(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1,
           "unsupported schema_version")
    artifacts = _indexed(manifest["artifacts"], "artifacts")
    nodes = _indexed(manifest["nodes"], "nodes")
    claims = _indexed(manifest["claims"], "claims")
    measurements = _indexed(manifest["measurements"], "measurements")
    _ids(manifest.get("goals", []), "goals")
    identities = set()
    extents = {}
    interval_count = 0
    for key, row in artifacts.items():
        _keys(row, ("id", "sha256", "representation", "object_instance",
                    "coordinate_space", "unit", "extent"), where="artifact " + key)
        _sha(row["sha256"], key + ".sha256")
        _enum(row["representation"], REPRESENTATIONS, key + ".representation")
        _text(row["object_instance"], key + ".object_instance")
        _enum(row["coordinate_space"], COORDINATES, key + ".coordinate_space")
        _enum(row["unit"], {"byte", "line"}, key + ".unit")
        _check((row["unit"] == "line") == (row["coordinate_space"] == "line_index"),
               key + ": line units require line_index coordinates and vice versa")
        _check(row["unit"] != "line" or row["representation"] == "source_text",
               key + ": line coordinates require source_text")
        _check(row["coordinate_space"] != "capture_byte_offset"
               or row["representation"] == "runtime_capture",
               key + ": capture coordinates require runtime_capture")
        identity = tuple(row[x] for x in ("sha256", "representation", "object_instance",
                                         "coordinate_space", "unit"))
        _check(identity not in identities, "duplicate artifact identity: " + key)
        identities.add(identity)
        _array(row["extent"], key + ".extent", MAX_INTERVALS)
        interval_count += len(row["extent"])
        _check(interval_count <= MAX_INTERVALS, "too many total intervals")
        extents[key] = union_intervals(row["extent"])
        _check(bool(extents[key]), key + ": artifact extent must be nonempty")
    edge_count = 0
    for key, row in nodes.items():
        _keys(row, ("id", "kind", "status", "dependencies", "evidence_sha256"),
              where="node " + key)
        _enum(row["kind"], NODE_KINDS, key + ".kind")
        _enum(row["status"], STATUSES, key + ".status")
        _ids(row["dependencies"], key + ".dependencies")
        _sha(row["evidence_sha256"], key + ".evidence_sha256", row["status"] != "accepted")
        edge_count += len(row["dependencies"])
        _check(edge_count <= MAX_EDGES, "too many dependency edges")
    for key, row in claims.items():
        _keys(row, ("id", "artifact_id", "node_id", "property", "mode", "ranges"),
              where="claim " + key)
        for name in ("artifact_id", "node_id", "property"):
            _identifier(row[name], key + "." + name)
        _check(row["artifact_id"] in artifacts, key + ": unknown artifact")
        _enum(row["mode"], CLAIM_MODES, key + ".mode")
        node = nodes.get(row["node_id"])
        _check(row["mode"] == "selection" or node is None or node["kind"] == "theorem",
               key + ": semantic claim modes require a theorem node")
        _array(row["ranges"], key + ".ranges", MAX_INTERVALS)
        interval_count += len(row["ranges"])
        _check(interval_count <= MAX_INTERVALS, "too many total intervals")
        ranges = union_intervals(row["ranges"])
        _check(bool(ranges), key + ": claim ranges must be nonempty")
        _check(_within(ranges, extents[row["artifact_id"]]), key + ": claim outside artifact extent")
    reference_count = 0
    for key, row in measurements.items():
        _keys(row, ("id", "label", "kind", "artifact_id", "denominator", "claim_ids"),
              ("reference_artifact_id",), "measurement " + key)
        _text(row["label"], key + ".label")
        _enum(row["kind"], {"selection_ratio", "reference_normalized"}, key + ".kind")
        _identifier(row["artifact_id"], key + ".artifact_id")
        _check(row["artifact_id"] in artifacts, key + ": unknown artifact")
        _ids(row["claim_ids"], key + ".claim_ids")
        reference_count += len(row["claim_ids"])
        _check(reference_count <= MAX_CLAIM_REFERENCES,
               "too many total measurement claim references")
        _check(bool(row["claim_ids"]), key + ": at least one selected claim is required")
        denominator_id = row["artifact_id"]
        if row["kind"] == "reference_normalized":
            _identifier(row.get("reference_artifact_id"), key + ".reference_artifact_id")
            denominator_id = row["reference_artifact_id"]
            _check(denominator_id in artifacts, key + ": unknown reference artifact")
            _check(denominator_id != row["artifact_id"], key + ": reference artifact must be distinct")
            _check(artifacts[denominator_id]["unit"] == artifacts[row["artifact_id"]]["unit"],
                   key + ": reference numerator and denominator units differ")
        else:
            _check("reference_artifact_id" not in row,
                   key + ": selection_ratio cannot use a reference artifact")
        _array(row["denominator"], key + ".denominator", MAX_INTERVALS)
        interval_count += len(row["denominator"])
        _check(interval_count <= MAX_INTERVALS, "too many total intervals")
        denominator = union_intervals(row["denominator"])
        _check(bool(denominator), key + ": zero or empty denominator")
        _check(_within(denominator, extents[denominator_id]),
               key + ": denominator outside artifact extent")
        for claim_id in row["claim_ids"]:
            _check(claim_id in claims, key + ": unknown claim " + claim_id)
            claim = claims[claim_id]
            _check(claim["artifact_id"] == row["artifact_id"],
                   key + ": cannot combine claims from different artifact identities")
            if row["kind"] == "selection_ratio":
                _check(_within(union_intervals(claim["ranges"]), denominator),
                       key + ": selected claim outside denominator")
    return manifest


def load_manifest(text):
    """Parse bounded strict JSON, rejecting duplicate keys and nonfinite values."""
    _check(type(text) is str, "JSON input must be text")
    try:
        _check(len(text.encode("utf-8")) <= MAX_JSON_BYTES, "JSON input exceeds 8 MiB")
    except UnicodeError as error:
        raise LedgerError("JSON input is not valid Unicode") from error

    def pairs(items):
        result = {}
        for key, value in items:
            _check(key not in result, "duplicate JSON key: " + key)
            result[key] = value
        return result

    def constant(value):
        raise LedgerError("nonfinite JSON constant: " + value)

    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
        return validate_manifest(value)
    except LedgerError:
        raise
    except (ValueError, RecursionError, UnicodeError) as error:
        raise LedgerError("invalid JSON: " + str(error)) from error


def _dependency_state(root, nodes, budget):
    """Iterative DFS; non-theorems, missing nodes and cycles never close proofs."""
    colors = {}
    blockers = set()
    stack = [(root, False)]
    while stack:
        budget["steps"] += 1
        _check(budget["steps"] <= MAX_GRAPH_STEPS,
               "dependency analysis exceeds graph traversal budget")
        key, leaving = stack.pop()
        if leaving:
            colors[key] = 2
            continue
        color = colors.get(key, 0)
        if color == 1:
            blockers.add("cycle:" + key)
            continue
        if color == 2:
            continue
        row = nodes.get(key)
        if row is None:
            colors[key] = 2
            blockers.add("missing:" + key)
            continue
        colors[key] = 1
        if row["kind"] != "theorem":
            blockers.add("non_theorem:" + key + ":" + row["kind"])
        if row["status"] != "accepted":
            blockers.add("status:" + key + ":" + row["status"])
        stack.append((key, True))
        stack.extend((dep, False) for dep in reversed(sorted(row["dependencies"])))
    budget["items"] += len(blockers) + len(colors)
    _check(budget["items"] <= MAX_REPORT_ITEMS, "dependency report exceeds item budget")
    return {"root": root, "dependencies_closed": not blockers,
            "blockers": sorted(blockers), "reachable_node_ids": sorted(colors)}


def build_report(manifest):
    """Return accounting results. All evidence acceptance remains a declaration."""
    validate_manifest(manifest)
    artifacts = {x["id"]: x for x in manifest["artifacts"]}
    nodes = {x["id"]: x for x in manifest["nodes"]}
    claims = {x["id"]: x for x in manifest["claims"]}
    closure = {}
    rows = []
    budget = {"steps": 0, "items": 0}
    for measurement in sorted(manifest["measurements"], key=lambda x: x["id"]):
        accepted, excluded, intervals, blockers = [], [], [], set()
        properties, modes, node_kinds = set(), set(), set()
        roots = set()
        for claim_id in sorted(measurement["claim_ids"]):
            claim = claims[claim_id]
            node_id = claim["node_id"]
            node = nodes.get(node_id)
            if node_id not in closure:
                closure[node_id] = _dependency_state(node_id, nodes, budget)
            blockers.update(closure[node_id]["blockers"])
            roots.add(node_id)
            if node is None or node["status"] != "accepted":
                excluded.append({"id": claim_id, "reason": "missing_node" if node is None else node["status"]})
                continue
            accepted.append(claim_id)
            intervals.extend(claim["ranges"])
            properties.add(claim["property"])
            modes.add(claim["mode"])
            node_kinds.add(node["kind"])
        numerator_intervals = union_intervals(intervals)
        raw_length = sum(hi - lo for lo, hi in intervals)
        denominator_intervals = union_intervals(measurement["denominator"])
        budget["items"] += (len(numerator_intervals) + len(denominator_intervals)
                            + len(blockers) + len(roots) + len(accepted) + len(excluded))
        _check(budget["items"] <= MAX_REPORT_ITEMS, "measurement report exceeds item budget")
        numerator, denominator = _size(numerator_intervals), _size(denominator_intervals)
        divisor = gcd(numerator, denominator)
        with localcontext() as context:
            context.prec = 64
            percent = f"{Decimal(numerator) * 100 / Decimal(denominator):.12f}"
        artifact = artifacts[measurement["artifact_id"]]
        row = {"id": measurement["id"], "label": measurement["label"],
               "kind": measurement["kind"], "artifact_id": artifact["id"],
               "representation": artifact["representation"], "unit": artifact["unit"],
               "coordinate_space": artifact["coordinate_space"],
               "denominator_artifact_id": measurement.get("reference_artifact_id", artifact["id"]),
               "numerator_intervals": numerator_intervals,
               "denominator_intervals": denominator_intervals,
               "numerator": numerator, "denominator": denominator,
               "selected_raw_length": raw_length,
               "duplicate_selected_length": raw_length - numerator,
               "exact_fraction": {"numerator": numerator // divisor, "denominator": denominator // divisor},
               "percent_display": percent,
               "accepted_claim_ids": accepted, "excluded_claims": excluded,
               "properties": sorted(properties), "claim_modes": sorted(modes),
               "root_node_kinds": sorted(node_kinds),
               "heterogeneous_claim_selection": len(properties) > 1 or len(modes) > 1 or len(node_kinds) > 1,
               "dependency_roots": sorted(roots), "dependencies_closed": not blockers,
               "dependency_blockers": sorted(blockers),
               "semantic_correctness_percent": None}
        rows.append(row)
    claim_root_ids = set(closure)
    requested_goals = []
    for goal in sorted(manifest.get("goals", [])):
        if goal not in closure:
            closure[goal] = _dependency_state(goal, nodes, budget)
        else:
            budget["items"] += len(closure[goal]["blockers"]) + len(closure[goal]["reachable_node_ids"])
            _check(budget["items"] <= MAX_REPORT_ITEMS, "requested goal report exceeds item budget")
        requested_goals.append(closure[goal])
    artifact_rows = [{**artifacts[key], "extent": union_intervals(artifacts[key]["extent"])}
                     for key in sorted(artifacts)]
    node_rows = [{**nodes[key], "dependencies": sorted(nodes[key]["dependencies"])}
                for key in sorted(nodes)]
    return {"schema_version": 1, "status": "valid_accounting",
            "acceptance_scope": "manifest_declarations_only",
            "scope": "representation_scoped_selection_accounting",
            "whole_native_proved": False, "semantic_correctness_percent": None,
            "evidence_authentication_performed": False,
            "theorem_receipts_rechecked": False,
            "dependency_closure_scope": "declared_accepted_theorem_nodes_only",
            "artifacts": artifact_rows, "evidence_nodes": node_rows,
            "requested_goal_analysis": requested_goals,
            "measurements": rows, "dependency_analysis": [closure[k] for k in sorted(claim_root_ids)]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.manifest.open("rb") as stream:
            raw = stream.read(MAX_JSON_BYTES + 1)
        _check(len(raw) <= MAX_JSON_BYTES, "JSON input exceeds 8 MiB")
        result = build_report(load_manifest(raw.decode("utf-8")))
        output = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
        else:
            print(output, end="")
        return 0
    except (LedgerError, OSError, UnicodeError) as error:
        print("coverage ledger: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
