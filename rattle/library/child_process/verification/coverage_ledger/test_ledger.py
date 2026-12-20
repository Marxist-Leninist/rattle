"""Independent black-box checks for proof coverage accounting.

The reference oracle expands only tiny finite coordinate spaces into Python sets.
It intentionally does not repeat the production interval-merging algorithm.
"""
from __future__ import annotations

import copy
import itertools
import json
import random
import unittest
from unittest.mock import patch

import ledger


def fixture():
    """One declared theorem and one exact artifact; no implementation internals."""
    return {
        "schema_version": 1,
        "artifacts": [{
            "id": "a", "sha256": "0" * 64,
            "representation": "linked_elf", "object_instance": "monitor",
            "coordinate_space": "artifact_byte_offset", "unit": "byte",
            "extent": [[0, 20]],
        }],
        "nodes": [{
            "id": "n", "kind": "theorem", "status": "accepted",
            "dependencies": [], "evidence_sha256": "1" * 64,
        }],
        "claims": [{
            "id": "c", "artifact_id": "a", "node_id": "n",
            "property": "memory", "mode": "conditional_contract",
            "ranges": [[2, 5]],
        }],
        "measurements": [{
            "id": "m", "label": "Example selection",
            "kind": "selection_ratio", "artifact_id": "a",
            "denominator": [[0, 20]], "claim_ids": ["c"],
        }],
    }


def report(manifest):
    return ledger.build_report(ledger.load_manifest(json.dumps(manifest)))


def measurement(manifest):
    return report(manifest)["measurements"][0]


def add_claim(manifest, claim_id, ranges, node_id="n", artifact_id="a"):
    manifest["claims"].append({
        "id": claim_id, "artifact_id": artifact_id, "node_id": node_id,
        "property": "memory", "mode": "conditional_contract",
        "ranges": ranges,
    })
    manifest["measurements"][0]["claim_ids"].append(claim_id)


def finite_oracle(intervals):
    return {point for start, end in intervals for point in range(start, end)}


def normalized_points(intervals):
    return finite_oracle(intervals)


class UnionOracleTests(unittest.TestCase):
    def assert_matches_oracle(self, intervals):
        result = ledger.union_intervals(intervals)
        self.assertEqual(normalized_points(result), finite_oracle(intervals))
        self.assertEqual(sum(b - a for a, b in result), len(finite_oracle(intervals)))
        self.assertEqual(result, sorted(result))
        for left, right in zip(result, result[1:]):
            self.assertLess(left[1], right[0], "adjacent ranges should normalize together")
        return result

    def test_empty_selection(self):
        self.assertEqual(ledger.union_intervals([]), [])

    def test_tiny_universe_exhaustive_multisets(self):
        intervals = [(a, b) for a in range(6) for b in range(a + 1, 7)]
        for size in range(4):
            for case in itertools.combinations_with_replacement(intervals, size):
                with self.subTest(case=case):
                    self.assert_matches_oracle(case)

    def test_fixed_seed_permutation_and_idempotence(self):
        rng = random.Random(20261220)
        for _ in range(300):
            case = [sorted(rng.sample(range(31), 2)) for _ in range(rng.randrange(1, 20))]
            expected = self.assert_matches_oracle(case)
            shuffled = copy.deepcopy(case)
            rng.shuffle(shuffled)
            self.assertEqual(ledger.union_intervals(shuffled), expected)
            self.assertEqual(ledger.union_intervals(expected), expected)

    def test_duplicate_and_nested_intervals_have_no_gain(self):
        self.assertEqual(ledger.union_intervals([[1, 9], [2, 4], [1, 9], [3, 8]]), [[1, 9]])

    def test_triple_overlap_uses_union_not_pairwise_subtraction(self):
        self.assertEqual(ledger.union_intervals([[0, 6], [2, 8], [4, 10]]), [[0, 10]])

    def test_adjacency_merges_without_extra_point(self):
        self.assertEqual(ledger.union_intervals([[5, 8], [0, 2], [2, 5]]), [[0, 8]])

    def test_sparse_ranges_keep_gaps(self):
        self.assertEqual(ledger.union_intervals([[9, 10], [1, 3], [5, 7]]), [[1, 3], [5, 7], [9, 10]])

    def test_monotonicity_against_finite_set_oracle(self):
        rng = random.Random(19)
        for _ in range(200):
            case = [sorted(rng.sample(range(12), 2)) for _ in range(5)]
            extra = sorted(rng.sample(range(12), 2))
            before = ledger.union_intervals(case)
            after = ledger.union_intervals(case + [extra])
            self.assertTrue(finite_oracle(before).issubset(finite_oracle(after)))
            self.assertEqual(finite_oracle(after), finite_oracle(case + [extra]))

    def test_large_coordinates_do_not_expand_or_round(self):
        maximum = (1 << 64) - 1
        self.assertEqual(ledger.union_intervals([[maximum - 7, maximum - 3], [maximum - 5, maximum]]), [[maximum - 7, maximum]])

    def test_bounded_list_tuple_api_rejects_unbounded_iterators(self):
        self.assertEqual(ledger.union_intervals(((3, 5), (0, 4))), [[0, 5]])
        with self.assertRaises(ledger.LedgerError):
            ledger.union_intervals(iter([[3, 5], [0, 4]]))


class StrictInputTests(unittest.TestCase):
    def rejected(self, manifest):
        with self.assertRaises(ledger.LedgerError):
            report(manifest)

    def test_truncated_json_rejected(self):
        with self.assertRaises(ledger.LedgerError):
            ledger.load_manifest('{"schema_version":')

    def test_oversized_integer_token_is_a_normal_validation_error(self):
        raw = json.dumps(fixture()).replace('"schema_version": 1', '"schema_version": ' + "9" * 5000, 1)
        with self.assertRaises(ledger.LedgerError):
            ledger.load_manifest(raw)

    def test_duplicate_top_level_key_rejected(self):
        raw = json.dumps(fixture())
        raw = raw.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1', 1)
        with self.assertRaises(ledger.LedgerError):
            ledger.load_manifest(raw)

    def test_duplicate_nested_key_rejected(self):
        raw = json.dumps(fixture()).replace('"id": "a"', '"id": "a", "id": "a"', 1)
        with self.assertRaises(ledger.LedgerError):
            ledger.load_manifest(raw)

    def test_nonfinite_json_numbers_rejected(self):
        for value in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(value=value), self.assertRaises(ledger.LedgerError):
                ledger.load_manifest(json.dumps(fixture()).replace('"schema_version": 1', '"schema_version": ' + value, 1))

    def test_root_must_be_object(self):
        for value in ("[]", "null", "true", '"hello"', "123"):
            with self.subTest(value=value), self.assertRaises(ledger.LedgerError):
                ledger.load_manifest(value)

    def test_unknown_fields_rejected_at_each_object_level(self):
        for container in (None, "artifacts", "nodes", "claims", "measurements"):
            f = fixture()
            (f if container is None else f[container][0])["unexpected"] = 1
            with self.subTest(container=container):
                self.rejected(f)

    def test_missing_required_fields_rejected(self):
        for container, key in ((None, "schema_version"), ("artifacts", "sha256"), ("nodes", "status"), ("claims", "ranges"), ("measurements", "denominator")):
            f = fixture()
            del (f if container is None else f[container][0])[key]
            with self.subTest(container=container, key=key):
                self.rejected(f)

    def test_boolean_schema_version_is_not_integer_one(self):
        f = fixture(); f["schema_version"] = True
        self.rejected(f)

    def test_invalid_interval_values_rejected(self):
        invalid = ([[True, 3]], [[0, False]], [[1.0, 3]], [[0, 3.0]], [[-1, 3]], [[4, 3]], [[3, 3]], [[0, 1 << 64]], [["0", 3]], [[0]], [[0, 2, 3]])
        for ranges in invalid:
            f = fixture(); f["claims"][0]["ranges"] = ranges
            with self.subTest(ranges=ranges):
                self.rejected(f)

    def test_invalid_digest_rejected(self):
        for digest in ("0" * 63, "0" * 65, "G" * 64, "A" * 64, None, True):
            f = fixture(); f["artifacts"][0]["sha256"] = digest
            with self.subTest(digest=digest):
                self.rejected(f)

    def test_accepted_node_requires_evidence_digest(self):
        f = fixture(); f["nodes"][0]["evidence_sha256"] = None
        self.rejected(f)

    def test_invalid_ids_rejected(self):
        for ident in ("", "a/b", " a", "a b", "a\n", "é", "x" * 129, True):
            f = fixture(); f["claims"][0]["id"] = ident
            with self.subTest(ident=ident):
                self.rejected(f)

    def test_duplicate_entity_ids_rejected(self):
        for container in ("artifacts", "nodes", "claims", "measurements"):
            f = fixture(); f[container].append(copy.deepcopy(f[container][0]))
            with self.subTest(container=container):
                self.rejected(f)

    def test_missing_artifact_reference_rejected(self):
        f = fixture(); f["claims"][0]["artifact_id"] = "missing"
        self.rejected(f)

    def test_missing_claim_reference_rejected(self):
        f = fixture(); f["measurements"][0]["claim_ids"] = ["missing"]
        self.rejected(f)

    def test_invalid_enums_rejected(self):
        cases = (("artifacts", "representation"), ("artifacts", "unit"), ("artifacts", "coordinate_space"), ("nodes", "kind"), ("nodes", "status"), ("claims", "mode"), ("measurements", "kind"))
        for container, key in cases:
            f = fixture(); f[container][0][key] = "invented"
            with self.subTest(container=container, key=key):
                self.rejected(f)

    def test_no_declared_whole_program_override(self):
        f = fixture(); f["whole_native_proved"] = True
        self.rejected(f)


class CoverageAccountingTests(unittest.TestCase):
    def test_baseline_exact_intervals_and_counts(self):
        m = measurement(fixture())
        self.assertEqual(m["numerator"], 3)
        self.assertEqual(m["denominator"], 20)
        self.assertEqual(m["numerator_intervals"], [[2, 5]])
        self.assertEqual(m["denominator_intervals"], [[0, 20]])
        self.assertEqual(m["accepted_claim_ids"], ["c"])
        self.assertEqual(m["exact_fraction"], {"numerator": 3, "denominator": 20})
        self.assertEqual(m["percent_display"], "15.000000000000")

    def test_multiple_claims_overlap_once(self):
        f = fixture(); add_claim(f, "d", [[4, 8]])
        m = measurement(f)
        self.assertEqual(m["numerator"], 6)
        self.assertEqual(m["numerator_intervals"], [[2, 8]])

    def test_repeated_evidence_does_not_increase_selection(self):
        f = fixture(); add_claim(f, "same_span", [[2, 5]])
        self.assertEqual(measurement(f)["numerator"], 3)

    def test_denominator_is_also_union_not_raw_sum(self):
        f = fixture(); f["measurements"][0]["denominator"] = [[0, 12], [8, 20], [2, 4]]
        self.assertEqual(measurement(f)["denominator"], 20)

    def test_disjoint_denominator_accepts_only_its_actual_members(self):
        f = fixture()
        f["artifacts"][0]["extent"] = [[0, 5], [10, 20]]
        f["measurements"][0]["denominator"] = [[0, 5], [10, 20]]
        f["claims"][0]["ranges"] = [[2, 5], [10, 12]]
        m = measurement(f)
        self.assertEqual((m["numerator"], m["denominator"]), (5, 15))

    def test_numerator_crossing_denominator_gap_is_rejected(self):
        f = fixture(); f["measurements"][0]["denominator"] = [[0, 4], [8, 20]]
        with self.assertRaises(ledger.LedgerError):
            report(f)

    def test_numerator_outside_extent_is_rejected(self):
        f = fixture(); f["claims"][0]["ranges"] = [[19, 21]]
        with self.assertRaises(ledger.LedgerError):
            report(f)

    def test_denominator_outside_extent_is_rejected(self):
        f = fixture(); f["measurements"][0]["denominator"] = [[0, 21]]
        with self.assertRaises(ledger.LedgerError):
            report(f)

    def test_aliases_of_same_full_identity_are_rejected(self):
        f = fixture(); alias = copy.deepcopy(f["artifacts"][0]); alias["id"] = "alias"
        f["artifacts"].append(alias)
        with self.assertRaises(ledger.LedgerError):
            report(f)

    def test_alias_cannot_evade_identity_check_by_changing_extent(self):
        f = fixture(); alias = copy.deepcopy(f["artifacts"][0]); alias.update(id="alias", extent=[[0, 19]])
        f["artifacts"].append(alias)
        with self.assertRaises(ledger.LedgerError):
            report(f)

    def test_identical_bytes_in_different_instances_remain_separate(self):
        f = fixture(); second = copy.deepcopy(f["artifacts"][0]); second.update(id="b", object_instance="other_monitor")
        f["artifacts"].append(second)
        add_claim(f, "d", [[4, 8]], artifact_id="b")
        with self.assertRaises(ledger.LedgerError):
            report(f)

    def test_changed_artifact_revision_cannot_be_combined(self):
        f = fixture(); second = copy.deepcopy(f["artifacts"][0]); second.update(id="b", sha256="2" * 64)
        f["artifacts"].append(second)
        add_claim(f, "d", [[4, 8]], artifact_id="b")
        with self.assertRaises(ledger.LedgerError):
            report(f)

    def test_one_hundred_percent_selection_never_proves_native_program(self):
        f = fixture(); f["claims"][0]["ranges"] = [[0, 20]]
        result = report(f)
        self.assertEqual(result["measurements"][0]["numerator"], 20)
        self.assertIs(result["whole_native_proved"], False)
        self.assertIsNone(result["semantic_correctness_percent"])
        self.assertEqual(result["acceptance_scope"], "manifest_declarations_only")

    def test_zero_denominator_cannot_produce_numeric_percentage(self):
        f = fixture(); f["measurements"][0]["denominator"] = []; f["measurements"][0]["claim_ids"] = []
        try:
            m = measurement(f)
        except ledger.LedgerError:
            return
        self.assertIsNone(m["percent_display"])
        self.assertIsNone(m["exact_fraction"])

    def test_build_report_does_not_mutate_validated_input(self):
        valid = ledger.load_manifest(json.dumps(fixture()))
        saved = copy.deepcopy(valid)
        ledger.build_report(valid)
        self.assertEqual(valid, saved)

    def test_identical_input_has_deterministic_output(self):
        f = fixture(); add_claim(f, "d", [[4, 8]])
        self.assertEqual(report(f), report(f))


class DependencyBoundaryTests(unittest.TestCase):
    def test_simple_declared_theorem_closes_local_dependencies_only(self):
        result = report(fixture())
        self.assertIs(result["measurements"][0]["dependencies_closed"], True)
        self.assertIs(result["whole_native_proved"], False)

    def test_missing_dependency_remains_blocked(self):
        f = fixture(); f["nodes"][0]["dependencies"] = ["missing"]
        m = measurement(f)
        self.assertIs(m["dependencies_closed"], False)
        self.assertIn("missing", json.dumps(m["dependency_blockers"]))

    def test_missing_claim_node_remains_blocked(self):
        f = fixture(); f["claims"][0]["node_id"] = "missing"
        m = measurement(f)
        self.assertIs(m["dependencies_closed"], False)
        self.assertEqual(m["numerator"], 0)
        self.assertTrue(m["excluded_claims"])

    def test_self_cycle_remains_blocked(self):
        f = fixture(); f["nodes"][0]["dependencies"] = ["n"]
        self.assertIs(measurement(f)["dependencies_closed"], False)

    def test_mutual_cycle_remains_blocked(self):
        f = fixture(); f["nodes"][0]["dependencies"] = ["n2"]
        f["nodes"].append({"id": "n2", "kind": "theorem", "status": "accepted", "dependencies": ["n"], "evidence_sha256": "2" * 64})
        self.assertIs(measurement(f)["dependencies_closed"], False)

    def test_accepted_theorem_chain_closes_declared_dependencies(self):
        f = fixture(); f["nodes"][0]["dependencies"] = ["n2"]
        f["nodes"].append({"id": "n2", "kind": "theorem", "status": "accepted", "dependencies": [], "evidence_sha256": "2" * 64})
        m = measurement(f)
        self.assertIs(m["dependencies_closed"], True)
        self.assertFalse(m["dependency_blockers"])

    def test_assumption_is_not_discharged_by_accepted_parent(self):
        f = fixture(); f["nodes"][0]["dependencies"] = ["environment"]
        f["nodes"].append({"id": "environment", "kind": "assumption", "status": "assumed", "dependencies": [], "evidence_sha256": None})
        self.assertIs(measurement(f)["dependencies_closed"], False)

    def test_accepted_test_identity_or_assumption_is_not_a_theorem(self):
        for kind in ("test", "identity", "assumption", "unresolved"):
            f = fixture(); f["nodes"][0]["dependencies"] = ["support"]
            f["nodes"].append({"id": "support", "kind": kind, "status": "accepted", "dependencies": [], "evidence_sha256": "2" * 64})
            with self.subTest(kind=kind):
                self.assertIs(measurement(f)["dependencies_closed"], False)

    def test_open_or_rejected_root_contributes_no_accepted_selection(self):
        for status in ("open", "rejected", "assumed"):
            f = fixture(); f["nodes"][0].update(status=status, evidence_sha256=None)
            with self.subTest(status=status):
                m = measurement(f)
                self.assertEqual(m["numerator"], 0)
                self.assertEqual(m["accepted_claim_ids"], [])
                self.assertIs(m["dependencies_closed"], False)

    def test_shared_dependency_diamond_is_not_a_cycle(self):
        f = fixture(); f["nodes"][0]["dependencies"] = ["left", "right"]
        for ident, deps in (("left", ["base"]), ("right", ["base"]), ("base", [])):
            f["nodes"].append({"id": ident, "kind": "theorem", "status": "accepted", "dependencies": deps, "evidence_sha256": "2" * 64})
        self.assertIs(measurement(f)["dependencies_closed"], True)

    def test_long_dependency_chain_does_not_hit_python_recursion_limit(self):
        f = fixture(); f["nodes"][0]["dependencies"] = ["chain1"]
        for index in range(1, 1501):
            deps = [f"chain{index + 1}"] if index < 1500 else []
            f["nodes"].append({"id": f"chain{index}", "kind": "theorem", "status": "accepted", "dependencies": deps, "evidence_sha256": "2" * 64})
        self.assertIs(measurement(f)["dependencies_closed"], True)


class ReferenceRatioTests(unittest.TestCase):
    def reference_fixture(self):
        f = fixture()
        f["artifacts"][0].update(representation="runtime_capture", coordinate_space="capture_byte_offset", object_instance="kernel_capture_t0")
        f["artifacts"].append({"id": "disk", "sha256": "2" * 64, "representation": "disk_kernel", "object_instance": "kernel_disk", "coordinate_space": "artifact_byte_offset", "unit": "byte", "extent": [[0, 100]]})
        f["measurements"][0].update(kind="reference_normalized", reference_artifact_id="disk", denominator=[[0, 100]])
        return f

    def test_reference_ratio_is_explicit_and_not_semantic_percentage(self):
        result = report(self.reference_fixture())
        m = result["measurements"][0]
        self.assertEqual((m["numerator"], m["denominator"]), (3, 100))
        self.assertEqual(m["kind"], "reference_normalized")
        self.assertIs(result["whole_native_proved"], False)
        self.assertIsNone(result["semantic_correctness_percent"])

    def test_reference_ratio_requires_reference_id(self):
        f = self.reference_fixture(); del f["measurements"][0]["reference_artifact_id"]
        with self.assertRaises(ledger.LedgerError):
            report(f)

    def test_reference_cannot_be_same_artifact(self):
        f = fixture(); f["measurements"][0].update(kind="reference_normalized", reference_artifact_id="a")
        with self.assertRaises(ledger.LedgerError):
            report(f)

    def test_reference_ratio_cannot_mix_lines_and_bytes(self):
        f = self.reference_fixture(); f["artifacts"][1].update(representation="source_text", coordinate_space="line_index", unit="line")
        with self.assertRaises(ledger.LedgerError):
            report(f)

    def test_disk_and_runtime_claims_cannot_be_added_together(self):
        f = self.reference_fixture(); add_claim(f, "disk_claim", [[2, 5]], artifact_id="disk")
        with self.assertRaises(ledger.LedgerError):
            report(f)


class ResourceBudgetTests(unittest.TestCase):
    def test_claim_reference_budget_rejects_before_report(self):
        with patch.object(ledger, "MAX_CLAIM_REFERENCES", 0):
            with self.assertRaisesRegex(ledger.LedgerError, "claim references"):
                report(fixture())

    def test_dependency_traversal_budget_rejects(self):
        with patch.object(ledger, "MAX_GRAPH_STEPS", 0):
            with self.assertRaisesRegex(ledger.LedgerError, "traversal"):
                report(fixture())

    def test_emitted_report_item_budget_rejects(self):
        with patch.object(ledger, "MAX_REPORT_ITEMS", 0):
            with self.assertRaisesRegex(ledger.LedgerError, "item budget"):
                report(fixture())


class GoalAndEvidenceBoundaryTests(unittest.TestCase):
    def test_raw_and_duplicate_lengths_count_excess_multiplicity(self):
        f = fixture(); f["claims"][0]["ranges"] = [[0, 6]]
        add_claim(f, "d", [[2, 8]])
        add_claim(f, "e", [[4, 10]])
        m = measurement(f)
        self.assertEqual((m["selected_raw_length"], m["numerator"], m["duplicate_selected_length"]), (18, 10, 8))

    def test_requested_goal_includes_open_nodes_outside_claim_roots(self):
        f = fixture()
        f["nodes"].append({"id": "whole", "kind": "unresolved", "status": "open", "dependencies": ["n"], "evidence_sha256": None})
        f["goals"] = ["whole"]
        result = report(f)
        self.assertEqual([x["root"] for x in result["dependency_analysis"]], ["n"])
        goals = result["requested_goal_analysis"]
        self.assertEqual([x["root"] for x in goals], ["whole"])
        self.assertIs(goals[0]["dependencies_closed"], False)
        self.assertEqual(set(goals[0]["reachable_node_ids"]), {"n", "whole"})
        self.assertIs(result["whole_native_proved"], False)

    def test_missing_requested_goal_has_explicit_blocker(self):
        f = fixture(); f["goals"] = ["missing_goal"]
        goal = report(f)["requested_goal_analysis"][0]
        self.assertIs(goal["dependencies_closed"], False)
        self.assertIn("missing:missing_goal", goal["blockers"])

    def test_requested_cyclic_goal_remains_open(self):
        f = fixture()
        f["nodes"].append({"id": "cycle", "kind": "theorem", "status": "accepted", "dependencies": ["cycle"], "evidence_sha256": "2" * 64})
        f["goals"] = ["cycle"]
        goal = report(f)["requested_goal_analysis"][0]
        self.assertIs(goal["dependencies_closed"], False)
        self.assertIn("cycle:cycle", goal["blockers"])

    def test_duplicate_and_invalid_goal_ids_rejected(self):
        for goals in (["n", "n"], [True], ["invalid goal"], "n"):
            f = fixture(); f["goals"] = goals
            with self.subTest(goals=goals), self.assertRaises(ledger.LedgerError):
                report(f)

    def test_semantic_claims_require_theorem_roots(self):
        for mode, kind in itertools.product(("conditional_contract", "instruction_semantics", "source_contract"),
                                           ("test", "identity", "assumption", "unresolved")):
            f = fixture(); f["nodes"][0]["kind"] = kind; f["claims"][0]["mode"] = mode
            with self.subTest(mode=mode, kind=kind), self.assertRaises(ledger.LedgerError):
                report(f)

    def test_selection_mode_accepts_non_theorems_without_closing_proofs(self):
        for kind in ("test", "identity", "assumption", "unresolved"):
            f = fixture(); f["nodes"][0]["kind"] = kind; f["claims"][0]["mode"] = "selection"
            with self.subTest(kind=kind):
                m = measurement(f)
                self.assertEqual(m["numerator"], 3)
                self.assertIs(m["dependencies_closed"], False)
                self.assertIn("non_theorem:n:" + kind, m["dependency_blockers"])

    def test_requested_goals_share_dependency_traversal_budget(self):
        f = fixture()
        f["nodes"].append({"id": "extra", "kind": "theorem", "status": "accepted", "dependencies": [], "evidence_sha256": "2" * 64})
        f["goals"] = ["extra"]
        with patch.object(ledger, "MAX_GRAPH_STEPS", 2):
            with self.assertRaisesRegex(ledger.LedgerError, "traversal"):
                report(f)


if __name__ == "__main__":
    unittest.main(verbosity=2)
