"""Independent bounded checks of the frozen evidence-to-ledger adapter.

Set RATTLE_COVERAGE_INPUTS and RATTLE_COVERAGE_ELF_READER when the private pinned
evidence and reviewed ELF reader are outside their default adjacent locations.
Inputs are read-only. Mutation tests copy less than one MiB into temporary dirs.
These checks import prior results; they do not rerun their behavioral proofs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

import ledger
import snapshot


HERE = Path(__file__).resolve().parent
INPUTS = Path(os.environ.get("RATTLE_COVERAGE_INPUTS", str(HERE.parent / "coverage-inputs")))
ELF_READER = Path(os.environ.get("RATTLE_COVERAGE_ELF_READER", str(HERE.parent / "abi" / "image.py")))


def all_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from all_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from all_strings(child)


def tiny_union_points(intervals):
    """Independent oracle for the small selected native ranges only."""
    return {p for a, b in intervals for p in range(a, b)}


class SnapshotEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.provenance = snapshot.make_snapshot(INPUTS, ELF_READER)
        cls.report = ledger.build_report(cls.manifest)
        cls.rows = {row["id"]: row for row in cls.report["measurements"]}
        cls.input_json = {
            name: json.loads((INPUTS / name).read_bytes())
            for name in snapshot.PINNED if name.endswith(".json")
        }

    def copy_inputs(self, directory):
        target = Path(directory) / "inputs"
        target.mkdir()
        total = 0
        for name in snapshot.PINNED:
            total += (INPUTS / name).stat().st_size
            shutil.copyfile(INPUTS / name, target / name)
        self.assertLess(total, 1024 * 1024)
        return target

    def test_pinned_native_counts_and_independent_union(self):
        expected = {"c_bridge": (161, 1076), "antt_sites": (18, 177),
                    "native_location_union": (179, 1253)}
        for key, pair in expected.items():
            with self.subTest(measurement=key):
                row = self.rows[key]
                self.assertEqual((row["numerator"], row["denominator"]), pair)
                selected = tiny_union_points(row["numerator_intervals"])
                extent = tiny_union_points(row["denominator_intervals"])
                self.assertEqual(len(selected), pair[0])
                self.assertEqual(len(extent), pair[1])
                self.assertTrue(selected.issubset(extent))

    def test_c_raw_multiplicity_is_186_with_25_repeated_bytes(self):
        claims = {c["id"]: c for c in self.manifest["claims"]}
        measure = next(m for m in self.manifest["measurements"] if m["id"] == "c_bridge")
        original_ranges = [r for ident in measure["claim_ids"] for r in claims[ident]["ranges"]]
        raw_length = sum(hi - lo for lo, hi in original_ranges)
        unique_length = len(tiny_union_points(original_ranges))
        self.assertEqual((raw_length, unique_length, raw_length - unique_length), (186, 161, 25))
        self.assertEqual(self.rows["c_bridge"]["selected_raw_length"], raw_length)
        self.assertEqual(self.rows["c_bridge"]["duplicate_selected_length"], raw_length - unique_length)

    def test_c_and_antt_are_disjoint_in_this_exact_executable(self):
        c = tiny_union_points(self.rows["c_bridge"]["numerator_intervals"])
        ant = tiny_union_points(self.rows["antt_sites"]["numerator_intervals"])
        self.assertFalse(c.intersection(ant))
        self.assertEqual(len(c.union(ant)), 179)
        self.assertIs(self.rows["native_location_union"]["heterogeneous_claim_selection"], True)
        self.assertEqual(set(self.rows["native_location_union"]["claim_modes"]),
                         {"conditional_contract", "instruction_semantics"})

    def test_pinned_kernel_and_source_counts(self):
        expected = {
            "kernel_disk": (68, 23068672),
            "kernel_capture": (44, 68),
            "kernel_capture_reference": (44, 23068672),
            "linux_source": (223, 11084),
        }
        for key, pair in expected.items():
            with self.subTest(measurement=key):
                self.assertEqual((self.rows[key]["numerator"], self.rows[key]["denominator"]), pair)

    def test_kernel_capture_and_disk_remain_distinct_artifacts(self):
        disk = self.rows["kernel_disk"]
        captured = self.rows["kernel_capture"]
        reference = self.rows["kernel_capture_reference"]
        self.assertNotEqual(disk["artifact_id"], captured["artifact_id"])
        self.assertEqual(reference["artifact_id"], captured["artifact_id"])
        self.assertEqual(reference["denominator_artifact_id"], disk["artifact_id"])
        self.assertEqual(reference["kind"], "reference_normalized")
        self.assertEqual(captured["kind"], "selection_ratio")
        self.assertEqual(captured["denominator_artifact_id"], captured["artifact_id"])

    def test_source_line_spaces_are_disjoint_and_digest_bound(self):
        mapping = self.provenance["source_bundle_manifest"]
        self.assertEqual(len(mapping), 4)
        cursor = 0
        for source in mapping:
            self.assertEqual(source["line_offset"], cursor)
            cursor += source["line_count"]
        self.assertEqual(cursor, 11084)
        raw = (json.dumps(mapping, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        artifact = next(a for a in self.manifest["artifacts"] if a["id"] == "linux_source_bundle")
        self.assertEqual(artifact["sha256"], hashlib.sha256(raw).hexdigest())

    def test_runtime_bundle_is_reconstructed_from_exact_capture_bytes(self):
        capture = self.input_json["kernel-capture.json"]
        reconstructed = b"".join(bytes.fromhex(r["bytes_hex"]) for r in capture["selected_ranges"])
        artifact = next(a for a in self.manifest["artifacts"] if a["id"] == "kernel_capture")
        self.assertEqual(len(reconstructed), 68)
        self.assertEqual(artifact["extent"], [[0, 68]])
        self.assertEqual(artifact["sha256"], hashlib.sha256(reconstructed).hexdigest())

    def test_disk_offsets_match_one_consistent_translation_of_receipt_ranges(self):
        original = sorted((int(r["start"], 16), int(r["end_exclusive"], 16), r["bytes"])
                          for r in self.input_json["kernel-disk.json"]["covered_ranges"])
        offsets = sorted(self.input_json["artifact-index.json"]["kernel_selected_text_offsets"])
        self.assertEqual(len(original), len(offsets))
        translations = set()
        for (start, end, length), (lo, hi) in zip(original, offsets):
            self.assertEqual(end - start, length)
            self.assertEqual(hi - lo, length)
            translations.add(start - lo)
        self.assertEqual(len(translations), 1)

    def test_cross_identity_native_and_kernel_claims_are_rejected(self):
        changed = copy.deepcopy(self.manifest)
        row = next(m for m in changed["measurements"] if m["id"] == "native_location_union")
        row["claim_ids"].append("kernel_disk_ranges")
        with self.assertRaises(ledger.LedgerError):
            ledger.build_report(changed)

    def test_frozen_snapshot_output_is_deterministic(self):
        again, provenance_again = snapshot.make_snapshot(INPUTS, ELF_READER)
        self.assertEqual(again, self.manifest)
        self.assertEqual(provenance_again, self.provenance)
        self.assertEqual(ledger.build_report(again), self.report)

    def test_public_output_contains_no_receipt_paths_or_runtime_addresses(self):
        published = json.dumps({"manifest": self.manifest, "provenance": self.provenance,
                                "report": self.report}, sort_keys=True)
        raw_values = list(all_strings(self.input_json))
        private_paths = {s for s in raw_values if s.startswith(("/opt/", "/run/", "/root/", "/tmp/", "/var/"))}
        self.assertTrue(private_paths, "fixture must contain private paths to exercise redaction")
        for private in private_paths:
            self.assertNotIn(private, published)
        capture = self.input_json["kernel-capture.json"]
        self.assertNotIn(capture["boot_id"], published)
        for item in capture["selected_ranges"]:
            self.assertNotIn(item["address"], published)
        self.assertIsNone(re.search(r"0x[fF]{4}[0-9a-fA-F]+", published))
        self.assertNotIn('"relocation_delta"', published)
        self.assertNotIn('"boot_id"', published)

    def test_no_whole_native_or_continuous_runtime_escalation(self):
        self.assertIs(self.report["whole_native_proved"], False)
        self.assertIs(self.provenance["whole_native_proved"], False)
        self.assertIsNone(self.report["semantic_correctness_percent"])
        self.assertIsNone(self.provenance["compiler_or_kernel_correctness_percentage"])
        self.assertIs(self.report["theorem_receipts_rechecked"], False)
        self.assertEqual(self.report["acceptance_scope"], "manifest_declarations_only")
        self.assertTrue(all(row["dependencies_closed"] is False for row in self.rows.values()))
        nodes = {n["id"]: n for n in self.manifest["nodes"]}
        self.assertEqual(nodes["continuous_runtime_stability"]["status"], "open")
        self.assertEqual(nodes["whole_native"]["status"], "open")

    def test_each_changed_pinned_input_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="rattle-snapshot-tests-") as temporary:
            copied = self.copy_inputs(temporary)
            for name in snapshot.PINNED:
                original = (copied / name).read_bytes()
                changed = bytearray(original)
                changed[len(changed) // 2] ^= 1
                (copied / name).write_bytes(changed)
                try:
                    with self.subTest(name=name), self.assertRaisesRegex(ledger.LedgerError, "pinned input mismatch"):
                        snapshot.make_snapshot(copied, ELF_READER)
                finally:
                    (copied / name).write_bytes(original)

    def test_changed_lemma_source_hash_with_same_names_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="rattle-snapshot-tests-") as temporary:
            copied = self.copy_inputs(temporary)
            proof = json.loads((copied / "native-antt-proof.json").read_bytes())
            original_names = set(proof["lemma_files"])
            name = sorted(original_names)[0]
            proof["lemma_files"][name] = "0" * 64
            self.assertEqual(set(proof["lemma_files"]), original_names)
            (copied / "native-antt-proof.json").write_text(json.dumps(proof), encoding="utf-8")
            with self.assertRaisesRegex(ledger.LedgerError, "pinned input mismatch"):
                snapshot.make_snapshot(copied, ELF_READER)

    def test_changed_elf_reader_is_rejected_before_execution(self):
        with tempfile.TemporaryDirectory(prefix="rattle-snapshot-tests-") as temporary:
            changed_reader = Path(temporary) / "image.py"
            changed_reader.write_bytes(ELF_READER.read_bytes() + b"\n# changed reader\n")
            with patch("builtins.exec", side_effect=AssertionError("unverified code executed")) as execute:
                with self.assertRaisesRegex(ledger.LedgerError, "pinned input mismatch"):
                    snapshot.make_snapshot(INPUTS, changed_reader)
                execute.assert_not_called()

    def test_input_size_limit_is_enforced_before_hashing(self):
        with patch.object(snapshot, "MAX_INPUT_BYTES", 16):
            with self.assertRaisesRegex(ledger.LedgerError, "oversized pinned input"):
                snapshot.make_snapshot(INPUTS, ELF_READER)

    def test_requested_program_goals_are_present_and_remain_open(self):
        goals = {g["root"]: g for g in self.report["requested_goal_analysis"]}
        self.assertEqual(set(goals), {"whole_native", "complete_adapter", "continuous_runtime_stability"})
        for name, goal in goals.items():
            with self.subTest(goal=name):
                self.assertIs(goal["dependencies_closed"], False)
                self.assertTrue(goal["blockers"])

    def test_antt_offset_bounds_reject_invalid_parsed_evidence(self):
        # Pin failures are already tested above. Inject at this internal boundary
        # solely to exercise the independently checked offset precondition.
        raw, original = snapshot.load_pinned(INPUTS)
        for offset in (-1, True, 1.0, 1 << 64):
            changed = copy.deepcopy(original)
            changed["native-antt.json"]["sites"][0]["relative_offset"] = offset
            with self.subTest(offset=offset), patch.object(snapshot, "load_pinned", return_value=(raw, changed)):
                with self.assertRaises(ledger.LedgerError):
                    snapshot.make_snapshot(INPUTS, ELF_READER)


if __name__ == "__main__":
    unittest.main(verbosity=2)
