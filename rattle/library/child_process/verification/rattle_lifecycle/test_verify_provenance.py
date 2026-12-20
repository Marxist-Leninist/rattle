#!/usr/bin/env python3
"""Exercise proof-input binding without invoking or imitating a theorem prover.

The tiny subprocess fixture only exercises runner orchestration. These tests
make no claim about Rattle proof results; real proof reproduction is separate.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch


VERIFY_PATH = Path(__file__).with_name("verify.py")
spec = importlib.util.spec_from_file_location("proof_verify", VERIFY_PATH)
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)

CONTROL_NAMES = ("broken_gate", "broken_clear", "broken_wait", "broken_exit",
                 "broken_pid", "broken_stop", "broken_lost")
PROOF_FOLDERS = ("production",) + CONTROL_NAMES


FAKE_COMPILER = r'''#!/usr/bin/env python3
import os
from pathlib import Path
import sys
args=sys.argv[1:]
def flag(name): return Path(args[args.index(name)+1])
out=flag("--output")
step=args[0]
out.parent.mkdir(parents=True,exist_ok=True)
def mutate(label):
    if label==os.environ.get("TEST_PROOF_MUTATE_STEP", "broken_lost") and os.environ.get("TEST_PROOF_MUTATE"):
        target=Path(os.environ["TEST_PROOF_MUTATE"])
        target.write_bytes(target.read_bytes()+b" changed during proof")
if step=="logic":
    out.mkdir()
    (out/"verified.cache").write_text("checked logic fixture")
elif step=="interface":
    out.write_text("core interface fixture")
    flag("--codegen-output").write_text("codegen interface fixture")
elif step=="contracts":
    out.write_text("core contracts fixture")
    for suffix in (".below",".layouts",".records"):
        Path(str(out)+suffix).write_text(suffix)
elif step=="theorem" and Path(args[-1]).parent.name.startswith("broken_"):
    label=Path(args[-1]).parent.name
    goal={"broken_gate":"lifecycle-observation_gate",
          "broken_clear":"lifecycle-take_fd",
          "broken_wait":"lifecycle-decode_wait",
          "broken_exit":"lifecycle-decode_wait",
          "broken_pid":"lifecycle-spawn_errno",
          "broken_stop":"lifecycle-stop_errno",
          "broken_lost":"lifecycle-lose_ownership"}[label]
    mutate(label)
    if label==os.environ.get("TEST_PROOF_ACCEPT_CONTROL"):
        out.write_text("deliberately accepted mutant fixture")
        sys.exit(0)
    if label==os.environ.get("TEST_PROOF_WRONG_GOAL_CONTROL"):
        goal="unrelated-helper"
    print(goal+" has goals that its tactic doesn't prove")
    sys.exit(1)
else:
    out.write_text("output fixture")
    if step=="theorem":
        mutate(Path(args[-1]).parent.name)
'''


class ProofFixture:
    def __init__(self, root):
        self.root = Path(root)
        self.here = self.root / "library/child_process/verification/rattle_lifecycle"
        self.here.mkdir(parents=True)
        self.runner = self.here / "verify.py"
        self.runner.write_bytes(VERIFY_PATH.read_bytes())
        self.rules = self.here / "Lib.antt"
        self.rules.write_text("proof rules fixture")
        self.helper = self.here.parents[1] / "src/lifecycle.rt"
        self.helper.parent.mkdir()
        self.helper.write_text(
            "if lost { 2 }\n*fd = -1;\nif raw <= 320\n(raw - 1) as u8\n"
            "if raw == 0 { return 5; }\nif raw > 4095\n*lost = true;\n")
        self.source = self.root / "source"
        for relative in ("rattle/bazel/BUILD.bazel", "rattle/logic/linux/table/model.lock"):
            path = self.source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")
        self.core = self.source / "rattle/library/core"
        for folder in ("src", "specs", "lemmas", "proofs"):
            path = self.core / folder
            path.mkdir(parents=True)
            (path / ("lib.rt" if folder == "src" else "Lib.antt")).write_text(folder)
        (self.core / "proofs/Lib.antt").write_bytes(
            b"mod proofs where\npub mod Alignment\npub mod Values\n\npub answer = 42\n")
        (self.core / "strict").mkdir()
        (self.core / "strict/RawAlignment.antt").write_text("strict fixture")
        self.logic = self.source / "logic"
        self.logic.mkdir()
        (self.logic / "Lib.antt").write_text("logic fixture")
        self.compiler = self.root / "compiler"
        self.compiler.write_text(FAKE_COMPILER)
        self.compiler.chmod(0o700)

    def make_logic(self, source, work):
        content = (self.logic / "Lib.antt").read_bytes() + b"\0"
        digest = hashlib.sha256(len(content).to_bytes(8, "little") + content).hexdigest()
        manifest = work / "logic.hashes"
        manifest.write_text(f"RattleChecker {digest} Lib.antt\n")
        return ["--logic-hashes", str(manifest), "--logic", "RattleChecker=" + str(self.logic)]

    def run(self, name, reuse=None, mutate=None, mutate_step="broken_lost",
            accepted_control=None, wrong_goal_control=None, core_proof="contracts"):
        work = self.root / name
        args = argparse.Namespace(
            compiler=str(self.compiler), source_root=self.source, work_dir=work,
            checked_logic=(reuse / "checked_logic") if reuse else None,
            core_artifacts=(reuse / "core") if reuse else None,
            reuse_receipt=(reuse / "receipt.json") if reuse else None,
            threads=1, step_timeout=10, core_proof=core_proof,
        )
        disk = shutil._ntuple_diskusage(10 * 1024**3, 1024**3, 9 * 1024**3)
        env = {"TEST_PROOF_MUTATE": str(mutate) if mutate else "",
               "TEST_PROOF_MUTATE_STEP": mutate_step,
               "TEST_PROOF_ACCEPT_CONTROL": accepted_control or "",
               "TEST_PROOF_WRONG_GOAL_CONTROL": wrong_goal_control or ""}
        with patch.object(verify, "arguments", return_value=args), \
             patch.object(verify, "__file__", str(self.runner)), \
             patch.object(verify, "make_logic", side_effect=self.make_logic), \
             patch.object(verify.shutil, "disk_usage", return_value=disk), \
             patch.dict(os.environ, env, clear=False), \
             contextlib.redirect_stdout(io.StringIO()):
            verify.main()
        return work


class ProvenanceTests(unittest.TestCase):
    def test_strict_overlay_rejects_ambiguous_headers(self):
        marker = b"\npub mod Alignment\n"
        for source in (b"mod proofs where\n", marker * 2, marker + b"pub mod RawAlignment\n"):
            with self.subTest(source=source), self.assertRaises(RuntimeError):
                verify.strict_proof_root(source)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_tree_same_content_can_move_but_byte_change_is_detected(self):
        a, b = self.root / "a", self.root / "b"
        a.mkdir()
        (a / "cache").write_bytes(b"same")
        shutil.copytree(a, b)
        self.assertEqual(verify.tree_fingerprint(a), verify.tree_fingerprint(b))
        (b / "cache").write_bytes(b"diff")
        self.assertNotEqual(verify.tree_fingerprint(a), verify.tree_fingerprint(b))

    def test_tree_detects_addition_removal_and_symlink_target_change(self):
        cache = self.root / "cache"
        cache.mkdir()
        target = self.root / "target"
        target.write_text("before")
        (cache / "source").symlink_to(target)
        before = verify.tree_fingerprint(cache)
        target.write_text("after")
        self.assertNotEqual(before, verify.tree_fingerprint(cache))
        before = verify.tree_fingerprint(cache)
        (cache / "extra").write_text("new")
        self.assertNotEqual(before, verify.tree_fingerprint(cache))
        (cache / "source").unlink()
        self.assertNotEqual(before, verify.tree_fingerprint(cache))

    def test_symlink_cycles_fail_instead_of_omitting_content(self):
        cache = self.root / "cache"
        cache.mkdir()
        (cache / "loop").symlink_to(cache, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "cycle"):
            verify.tree_fingerprint(cache)

    def test_fresh_then_bound_reuse_succeeds(self):
        fixture = ProofFixture(self.root)
        first = fixture.run("first")
        second = fixture.run("second", reuse=first)
        for run in (first, second):
            receipt = json.loads((run / "receipt.json").read_text())
            self.assertEqual(receipt["status"], "passed")
            self.assertTrue(receipt["proof_inputs_unchanged"])
            self.assertGreater(receipt["dependency_provenance"]["checked_logic"]["file_count"], 0)

    def test_old_receipt_without_bindings_is_rejected(self):
        fixture = ProofFixture(self.root)
        first = fixture.run("first")
        path = first / "receipt.json"
        receipt = json.loads(path.read_text())
        del receipt["dependency_provenance"]
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(RuntimeError, "fresh baseline"):
            fixture.run("reuse", reuse=first)

    def test_optional_missing_core_directory_is_supported_and_bound(self):
        fixture = ProofFixture(self.root)
        shutil.rmtree(fixture.core / "lemmas")
        first = fixture.run("first")
        fixture.run("reuse", reuse=first)
        (fixture.core / "lemmas").mkdir()
        with self.assertRaisesRegex(RuntimeError, "reused core sources"):
            fixture.run("changed", reuse=first)

    def test_failed_prior_run_cannot_authorize_reuse(self):
        fixture = ProofFixture(self.root)
        first = fixture.run("first")
        path = first / "receipt.json"
        receipt = json.loads(path.read_text())
        receipt["steps"][-1]["accepted"] = False
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(RuntimeError, "proof/control steps"):
            fixture.run("reuse", reuse=first)

    def test_each_current_negative_control_is_required_for_reuse(self):
        fixture = ProofFixture(self.root)
        first = fixture.run("first")
        path = first / "receipt.json"
        original = json.loads(path.read_text())
        for control in CONTROL_NAMES:
            with self.subTest(control=control):
                receipt = dict(original)
                receipt["steps"] = [row for row in original["steps"]
                                    if row["name"] != control]
                path.write_text(json.dumps(receipt))
                with self.assertRaisesRegex(RuntimeError, "proof/control steps"):
                    fixture.run("missing-" + control, reuse=first)
        path.write_text(json.dumps(original))

    def test_each_accepted_semantic_mutant_fails_the_run(self):
        for control in CONTROL_NAMES:
            with self.subTest(control=control), tempfile.TemporaryDirectory() as td:
                fixture = ProofFixture(td)
                with self.assertRaisesRegex(RuntimeError, "Unexpected proof result"):
                    fixture.run("accepted-mutant", accepted_control=control)
                receipt = json.loads((fixture.root / "accepted-mutant/receipt.json").read_text())
                self.assertEqual(receipt["status"], "failed")
                self.assertEqual(receipt["failed_step"], control)
                self.assertEqual(receipt["steps"][-1]["name"], control)
                log = fixture.root / "accepted-mutant" / receipt["steps"][-1]["log"]
                self.assertEqual(receipt["steps"][-1]["log_sha256"], verify.sha256(log))
                self.assertFalse(receipt["steps"][-1]["accepted"])

    def test_each_unrelated_mutant_failure_fails_the_run(self):
        for control in CONTROL_NAMES:
            with self.subTest(control=control), tempfile.TemporaryDirectory() as td:
                fixture = ProofFixture(td)
                with self.assertRaisesRegex(RuntimeError, "Unexpected proof result"):
                    fixture.run("wrong-goal", wrong_goal_control=control)
                receipt = json.loads((fixture.root / "wrong-goal/receipt.json").read_text())
                self.assertNotEqual(receipt["status"], "passed")
                self.assertEqual(receipt["steps"][-1]["name"], control)
                self.assertFalse(receipt["steps"][-1]["accepted"])

    def test_reuse_rejects_each_stale_dependency(self):
        for change in ("compiler", "logic", "cache", "core", "core_source"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as folder:
                fixture = ProofFixture(folder)
                first = fixture.run("first")
                target = {
                    "compiler": fixture.compiler,
                    "logic": fixture.logic / "Lib.antt",
                    "cache": first / "checked_logic/verified.cache",
                    "core": first / "core/core.contracts.layouts",
                    "core_source": fixture.core / "src/lib.rt",
                }[change]
                target.write_bytes(target.read_bytes() + b"\nchanged")
                with self.assertRaisesRegex(RuntimeError, "mismatched"):
                    fixture.run("reuse", reuse=first)

    def test_mid_run_mutations_never_emit_passed_receipt(self):
        for change in ("compiler", "runner", "rules", "helper", "logic", "core_source",
                       "cache", "core"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as folder:
                fixture = ProofFixture(folder)
                work = fixture.root / "changed"
                target = {
                    "compiler": fixture.compiler, "runner": fixture.runner,
                    "rules": fixture.rules, "helper": fixture.helper,
                    "logic": fixture.logic / "Lib.antt",
                    "core_source": fixture.core / "src/lib.rt",
                    "cache": work / "checked_logic/verified.cache",
                    "core": work / "core/core.contracts",
                }[change]
                with self.assertRaises(RuntimeError):
                    fixture.run("changed", mutate=target)
                receipt = json.loads((work / "receipt.json").read_text())
                self.assertNotEqual(receipt["status"], "passed")
                self.assertIsNot(receipt.get("proof_inputs_unchanged"), True)

    def test_mid_run_reuse_receipt_change_fails_closed(self):
        fixture = ProofFixture(self.root)
        first = fixture.run("first")
        with self.assertRaisesRegex(RuntimeError, "reuse receipt during proof"):
            fixture.run("reuse", reuse=first, mutate=first / "receipt.json")
        receipt = json.loads((fixture.root / "reuse/receipt.json").read_text())
        self.assertNotEqual(receipt["status"], "passed")

    def test_core_check_modes_record_scope_commands_and_artifacts(self):
        for mode in ("upstream", "full"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                fixture = ProofFixture(Path(folder))
                work = fixture.run("core", core_proof=mode)
                receipt = json.loads((work / "receipt.json").read_text())
                steps = {s["name"]: s["command"] for s in receipt["steps"]}
                self.assertTrue(receipt["core_theorem_checked"])
                self.assertEqual(receipt["core_unexcluded_theorem_checked"], mode == "full")
                excluded = list(verify.CORE_EXCLUSIONS) if mode == "upstream" else []
                self.assertEqual(receipt["core_proof"]["excluded_modules"], excluded)
                flags = steps["core_theorem"]
                self.assertEqual([flags[i+1] for i,t in enumerate(flags)
                                  if t=="--unproved-module"], excluded)
                self.assertEqual(verify.CORE_EXCLUSIONS, ("slice-disjoint-unproved",))
                self.assertEqual(receipt["core_proof"]["raw_alignment_overlay"], mode == "full")
                self.assertEqual(any(s.startswith("RawAlignment.antt=") for s in flags), mode == "full")
                if mode == "full":
                    self.assertEqual((work / "strict-Lib.antt").read_bytes(),
                                     b"mod proofs where\npub mod Alignment\npub mod RawAlignment\n"
                                     b"pub mod Values\n\npub answer = 42\n")
                    self.assertIn("strict-Lib.antt", receipt["generated_proof_inputs"])
                self.assertIn("--sliced", flags)
                self.assertIn("--sliced", steps["core_typing"])
                self.assertIn(str(work/"core.theorem"), steps["core_typing"])
                self.assertIn(str(work/"core/core.contracts"), flags)
                for artifact in ("theorem","typing"):
                    self.assertEqual(receipt["core_proof"][artifact+"_sha256"],
                                     verify.sha256(work/("core."+artifact)))
                self.assertFalse(receipt["linked_executable_verdict"])

    def test_core_artifact_change_after_typing_rejected(self):
        for artifact in ("theorem","typing"):
            with self.subTest(artifact=artifact), tempfile.TemporaryDirectory() as folder:
                fixture = ProofFixture(Path(folder))
                work = fixture.root / "changed"
                with self.assertRaisesRegex(RuntimeError, "final core "+artifact):
                    fixture.run("changed", core_proof="upstream",
                                mutate=work/("core."+artifact), mutate_step="broken_lost")
                receipt = json.loads((work / "receipt.json").read_text())
                self.assertFalse(receipt["core_theorem_checked"])
                self.assertNotEqual(receipt["status"], "passed")

    def test_intended_generated_inputs_are_recorded(self):
        fixture = ProofFixture(self.root)
        work = fixture.run("bound-inputs")
        receipt = json.loads((work / "receipt.json").read_text())
        expected = {folder + "/" + name
                    for folder in PROOF_FOLDERS
                    for name in ("lib.rt", "lifecycle.rt")}
        self.assertEqual(set(receipt["generated_proof_inputs"]), expected)
        self.assertEqual(len(expected), 16)
        controls = {row["name"] for row in receipt["steps"] if row["expected_rejection"]}
        self.assertEqual(controls, set(CONTROL_NAMES))
        self.assertEqual(verify.REQUIRED_PROOF_STEPS,
                         {"helper_theorem", "helper_typing", *CONTROL_NAMES})
        for relative, digest in receipt["generated_proof_inputs"].items():
            self.assertEqual(digest, hashlib.sha256((work / relative).read_bytes()).hexdigest())
        self.assertEqual((work / "production/lifecycle.rt").read_bytes(),
                         fixture.helper.read_bytes())
        self.assertIn("not an immutable execution snapshot", receipt["input_binding_scope"])

    def test_generated_source_mutations_are_rejected_after_their_steps(self):
        for folder in PROOF_FOLDERS:
            for name in ("lib.rt", "lifecycle.rt"):
                with self.subTest(folder=folder, name=name), tempfile.TemporaryDirectory() as td:
                    fixture = ProofFixture(td)
                    original = fixture.helper.read_bytes()
                    work = fixture.root / "generated-mutation"
                    target = work / folder / name
                    with self.assertRaisesRegex(RuntimeError, "Generated proof input changed"):
                        fixture.run("generated-mutation", mutate=target, mutate_step=folder)
                    receipt = json.loads((work / "receipt.json").read_text())
                    self.assertNotEqual(receipt["status"], "passed")
                    self.assertIsNot(receipt.get("proof_inputs_unchanged"), True)
                    self.assertEqual(fixture.helper.read_bytes(), original)
                    step = "helper_theorem" if folder == "production" else folder
                    self.assertNotIn(step, [row["name"] for row in receipt["steps"]])

    def test_earlier_generated_input_cannot_change_during_a_later_step(self):
        fixture = ProofFixture(self.root)
        work = fixture.root / "late-mutation"
        with self.assertRaisesRegex(RuntimeError, "Generated proof input changed: production/lifecycle.rt"):
            fixture.run("late-mutation", mutate=work / "production/lifecycle.rt")
        receipt = json.loads((work / "receipt.json").read_text())
        self.assertNotEqual(receipt["status"], "passed")
        self.assertIsNot(receipt.get("proof_inputs_unchanged"), True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

