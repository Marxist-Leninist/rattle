"""Synthetic admission controls; these are not Rattle/core theorem evidence."""
import importlib.util
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import signal
import time
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("core_verify", Path(__file__).with_name("verify.py"))
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


class FullCoreAdmissionTests(unittest.TestCase):
    def test_selection_flags_are_rejected(self):
        for flag in verify.FORBIDDEN:
            for option in (flag, flag + "=anything"):
                with self.subTest(option=option), self.assertRaises(RuntimeError):
                    verify.strict(["compiler", "theorem", "--threads", "1", option])

    def test_serial_command_is_required(self):
        verify.strict(["compiler", "theorem", "--threads", "1"])
        for tail in ([], ["--threads", "0"], ["--threads", "2"]):
            with self.subTest(tail=tail), self.assertRaises(RuntimeError):
                verify.strict(["compiler", "theorem", *tail])
        with self.assertRaises(RuntimeError):
            verify.strict(["compiler", "theorem", "--threads", "1", "--threads", "4"])

    def test_worker_refuses_missing_memory_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            verify.dump(root / "command.json", ["compiler", "theorem", "--threads", "1"])
            with patch.object(verify, "cgroup_metrics", return_value={}), \
                    patch.object(verify.subprocess, "run") as run, self.assertRaises(RuntimeError):
                verify.worker(root / "command.json", root / "metrics.json")
            run.assert_not_called()
            self.assertFalse((root / "metrics.json").exists())

    def test_worker_preserves_a_killed_compiler(self):
        metrics = {"memory.max": verify.MEMORY_MAX, "memory.swap.max": 0,
                   "memory.peak": 1234, "memory.events": "oom_kill 1"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            verify.dump(root / "command.json", ["compiler", "theorem", "--threads", "1"])
            result = verify.subprocess.CompletedProcess([], -9)
            with patch.object(verify, "cgroup_metrics", return_value=metrics), \
                    patch.object(verify.subprocess, "run", return_value=result):
                self.assertEqual(verify.worker(root / "command.json", root / "metrics.json"), 137)
            saved = json.loads((root / "metrics.json").read_text())
            self.assertEqual(saved["compiler_returncode"], -9)
            self.assertEqual(saved["cgroup"], metrics)

    def test_portable_backend_rejects_unset_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            verify.dump(root / "command.json", ["compiler", "theorem", "--threads", "1"])
            with patch.object(verify.resource, "setrlimit"), \
                    patch.object(verify.resource, "getrlimit", return_value=(-1, -1)), \
                    patch.object(verify.subprocess, "run") as run, self.assertRaises(RuntimeError):
                verify.worker(root / "command.json", root / "metrics.json", "rlimit-as")
            run.assert_not_called()

    def test_portable_backend_enforces_real_limit_in_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = [sys.executable, "-c",
                       "import json,resource; print(json.dumps(resource.getrlimit(resource.RLIMIT_AS)))",
                       "--threads", "1"]
            verify.dump(root / "command.json", command)
            result = subprocess.run(
                [sys.executable, str(Path(verify.__file__)), "_worker", str(root / "command.json"),
                 str(root / "metrics.json"), "rlimit-as"],
                capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), [verify.ADDRESS_SPACE_MAX] * 2)
            saved = json.loads((root / "metrics.json").read_text())
            self.assertEqual(saved["resource_backend"], "rlimit-as")
            self.assertEqual(saved["limits_enforced"]["mechanism"], "RLIMIT_AS")
            self.assertNotIn("cgroup", saved)
            self.assertGreater(saved["child_peak_rss_bytes"], 0)
            self.assertGreaterEqual(saved["worker_nice"], 10)


class PreparedDependencyReceiptTests(unittest.TestCase):
    def fixture(self):
        outputs = {name: "0" * 64 for name in verify.CORE_FILES}
        steps = []
        for name, action, depth, files in (("core_interface", "interface", "128", verify.CORE_FILES[:2]),
                                           ("core_contracts", "contracts", "2", verify.CORE_FILES[2:])):
            steps.append({"name": name, "status": "passed", "accepted": True,
                          "timed_out": False, "returncode": 0, "resource_backend": "rlimit-as",
                          "metrics": {"compiler_returncode": 0, "resource_backend": "rlimit-as"},
                          "command": ["compiler", action, "--crate-name", "core", "--library-crates", "core",
                                      "--threads", "1", "--max-type-depth", depth, "--search-depth", "128"],
                          "output_hashes": {file: outputs[file] for file in files}})
        return {"scope": verify.PREPARED_SCOPE, "status": "passed", "contracts_checked": True,
                "proof_inputs_unchanged": True, "full_core_proved": False,
                "axioms_added": [], "excluded_modules": [], "steps": steps,
                "configuration": {"interface_max_type_depth": 128, "contracts_max_type_depth": 2,
                                  "theorem_minimum_type_depth": 2, "typing_max_type_depth": 128,
                                  "search_depth": 128},
                "dependency_provenance": {"version": 1, "core_artifacts": outputs, "checked_logic": {},
                                          "core_sources": {name: {} for name in ("src", "specs", "lemmas", "proofs", "strict")}}}

    def read(self, data, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            verify.dump(path, data)
            return verify.load_prepared_receipt(path, **kwargs)

    def test_distinct_dependency_receipt_is_accepted_without_theorem_claim(self):
        data = self.fixture()
        loaded, digest = self.read(data)
        self.assertEqual(loaded, data)
        self.assertEqual(len(digest), 64)
        for field, value in (("full_core_proved", True), ("scope", "production_lifecycle_helper_theorem_and_typing_given_core_contracts")):
            altered = copy.deepcopy(data)
            altered[field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                self.read(altered)

    def test_legacy_preparation_without_strict_tree_is_rejected(self):
        data = self.fixture()
        del data["dependency_provenance"]["core_sources"]["strict"]
        with self.assertRaisesRegex(RuntimeError, "dependency provenance"):
            self.read(data)

    def test_failed_or_missing_dependency_step_is_rejected(self):
        for edit in (lambda data: data["steps"].pop(),
                     lambda data: data["steps"][1].update(accepted=False),
                     lambda data: data["steps"][1]["metrics"].update(compiler_returncode=-9)):
            data = self.fixture()
            edit(data)
            with self.assertRaises(RuntimeError):
                self.read(data)

    def test_depth_mismatch_and_weakening_are_rejected(self):
        data = self.fixture()
        data["steps"][1]["command"][data["steps"][1]["command"].index("--max-type-depth") + 1] = "128"
        with self.assertRaises(RuntimeError):
            self.read(data)
        for flag in ("--sliced", "--untracked", "--unproved-module=mem-unproved"):
            data = self.fixture()
            data["steps"][1]["command"].append(flag)
            with self.subTest(flag=flag), self.assertRaises(RuntimeError):
                self.read(data)

    def test_depth_128_requires_explicit_consistent_request(self):
        data = self.fixture()
        with self.assertRaises(RuntimeError):
            self.read(data, expected_depth=128)
        data["configuration"].update(contracts_max_type_depth=128, theorem_minimum_type_depth=128)
        with self.assertRaises(RuntimeError):
            self.read(data, expected_depth=128)
        command = data["steps"][1]["command"]
        command[command.index("--max-type-depth") + 1] = "128"
        with self.assertRaises(RuntimeError):
            self.read(data)
        self.assertEqual(self.read(data, expected_depth=128)[0], data)
        for invalid in (0, 1, 3, 127, True, "128"):
            with self.subTest(invalid=invalid), self.assertRaises(RuntimeError):
                self.read(data, expected_depth=invalid)

    def test_generated_artifact_hashes_must_match_steps(self):
        data = self.fixture()
        data["dependency_provenance"]["core_artifacts"]["core.contracts"] = "1" * 64
        with self.assertRaises(RuntimeError):
            self.read(data)


class StrictCoreProofTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parent.parent / "rattle_lifecycle/verify.py"
        spec = importlib.util.spec_from_file_location("strict_lifecycle_inputs", path)
        self.helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.helper)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.core = self.work / "core"
        for name in ("src", "specs", "proofs", "strict"):
            (self.core / name).mkdir(parents=True)
        self.original = self.core / "proofs/Lib.antt"
        self.original.write_bytes(b"mod proofs where\npub mod Alignment\npub mod Other\n")
        (self.core / "proofs/Alignment.antt").write_bytes(b"ordinary fixture")
        (self.core / "proofs/Other.antt").write_bytes(b"other fixture")
        self.overlay = self.core / "strict/RawAlignment.antt"
        self.overlay.write_bytes(b"strict fixture")
        self.root = self.work / "strict-Lib.antt"

    def test_unsliced_mapping_includes_strict_header_and_all_sources(self):
        args, hashes = verify.stage_complete_proofs(self.helper, self.core, self.work)
        self.assertEqual(set(hashes),
                         {"Lib.antt", "Alignment.antt", "Other.antt", "RawAlignment.antt"})
        self.assertEqual(args, self.helper.core_proofs(self.core, self.root))
        self.assertIn("Lib.antt=" + str(self.root), args)
        self.assertIn("RawAlignment.antt=" + str(self.overlay), args)
        self.assertEqual(hashes["RawAlignment.antt"], verify.sha256(self.overlay))
        self.assertEqual(hashes["Lib.antt"], verify.sha256(self.root))
        self.assertNotEqual(hashes["Lib.antt"], verify.sha256(self.original))
        self.assertIn(b"pub mod Alignment\npub mod RawAlignment\npub mod Other", self.root.read_bytes())
        verify.strict(["compiler", "theorem", "--threads", "1", *args])

    def test_strict_tree_and_overlay_mutations_are_observable(self):
        before = verify.core_sources(self.helper, self.core)
        self.assertEqual(set(before), {"src", "specs", "proofs", "strict", "lemmas"})
        self.assertEqual(before["lemmas"], {"missing": True})
        self.assertEqual(before["strict"], self.helper.tree_fingerprint(self.core / "strict"))
        expected = verify.stage_complete_proofs(self.helper, self.core, self.work)
        self.overlay.write_bytes(b"replacement")
        self.assertNotEqual(before, verify.core_sources(self.helper, self.core))
        with self.assertRaisesRegex(RuntimeError, "complete strict proof inputs"):
            self.helper.require_same("complete strict proof inputs", expected,
                                     verify.complete_proofs(self.helper, self.core, self.root))
        self.overlay.unlink()
        with self.assertRaisesRegex(RuntimeError, "Missing or conflicting"):
            verify.complete_proofs(self.helper, self.core, self.root)

    def test_generated_root_cannot_lose_header(self):
        verify.stage_complete_proofs(self.helper, self.core, self.work)
        self.root.write_bytes(self.original.read_bytes())
        with self.assertRaisesRegex(RuntimeError, "strict proof root"):
            verify.complete_proofs(self.helper, self.core, self.root)

    def test_strict_mapping_rejects_omitted_and_duplicated_inputs(self):
        args, _ = verify.stage_complete_proofs(self.helper, self.core, self.work)
        for altered in (args[:-2], args + args[-2:]):
            with patch.object(self.helper, "core_proofs", return_value=altered), \
                    self.assertRaisesRegex(RuntimeError, "proof-file mappings"):
                verify.complete_proofs(self.helper, self.core, self.root)


class SupervisedWorkerTests(unittest.TestCase):
    def test_real_supervised_child_observes_limit_and_measured_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            verify.dump(root / "command.json", [sys.executable, "-c",
                "import json,resource,time; print(json.dumps(resource.getrlimit(resource.RLIMIT_AS))); time.sleep(.15)",
                "--threads", "1"])
            result = subprocess.run([sys.executable, str(Path(verify.__file__)), "_worker",
                str(root / "command.json"), str(root / "metrics.json"), "rlimit-as-supervised"],
                capture_output=True, text=True, timeout=10, start_new_session=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), [verify.SUPERVISED_ADDRESS_SPACE_MAX] * 2)
            metrics = json.loads((root / "metrics.json").read_text())
            watched = metrics["supervision"]
            self.assertEqual(watched["status"], "completed")
            self.assertIsNone(watched["stop_reason"])
            self.assertGreater(watched["sample_count"], 0)
            self.assertGreater(watched["sampled_peak_rss_bytes"], 0)
            self.assertGreater(metrics["child_peak_rss_bytes"], 0)
            self.assertNotIn("cgroup", metrics)

    def test_rss_threshold_stops_only_the_owned_child_group(self):
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        try:
            with tempfile.TemporaryDirectory() as directory, patch.object(verify, "RSS_THRESHOLD", 1):
                root = Path(directory)
                code, watched = verify.supervised_run(
                    [sys.executable, "-c", "import time; time.sleep(60)"], root, root / "live.json")
                self.assertIn(code, (-signal.SIGTERM, -signal.SIGKILL))
                self.assertEqual(watched["stop_reason"], "compiler_rss_threshold_reached")
                self.assertEqual(watched["status"], "stopped")
                self.assertIsNone(unrelated.poll())
        finally:
            unrelated.terminate()
            unrelated.wait(timeout=5)

    def test_low_host_memory_or_disk_refuses_to_start_a_child(self):
        cases = [({"host_mem_available_bytes": 0, "disk_available_bytes": 2 * verify.DISK_FREE_FLOOR},
                  "host_mem_available_below_floor"),
                 ({"host_mem_available_bytes": 2 * verify.HOST_MEMORY_FLOOR, "disk_available_bytes": 0},
                  "work_filesystem_available_below_floor")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for observation, reason in cases:
                with self.subTest(reason=reason), patch.object(verify, "system_observation", return_value=observation), \
                        patch.object(verify.subprocess, "Popen") as launch:
                    code, watched = verify.supervised_run(["must-not-run"], root, root / "live.json")
                    launch.assert_not_called()
                    self.assertIsNone(code)
                    self.assertEqual(watched["status"], "not_started")
                    self.assertEqual(watched["stop_reason"], reason)

    def test_monitoring_failure_terminates_its_child(self):
        launched = []
        original = subprocess.Popen
        def launch(*args, **kwargs):
            child = original(*args, **kwargs)
            launched.append(child)
            return child
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(verify, "process_observation", side_effect=RuntimeError("deliberate monitor failure")), \
                patch.object(verify.subprocess, "Popen", side_effect=launch):
            root = Path(directory)
            code, watched = verify.supervised_run([sys.executable, "-c", "import time; time.sleep(60)"],
                                                 root, root / "live.json")
            self.assertEqual(watched["stop_reason"], "supervision_error")
            self.assertIn(code, (-signal.SIGTERM, -signal.SIGKILL))
            self.assertEqual(len(launched), 1)
            self.assertIsNotNone(launched[0].poll())

    def test_worker_signal_cleans_up_compiler_and_descendant_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            program = ("import json,os,subprocess,sys,time; "
                       "p=subprocess.Popen([sys.executable,'-c',"
                       "\"import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); print('ready',flush=True); time.sleep(60)\"],stdout=subprocess.PIPE); "
                       "p.stdout.readline(); "
                       "print(json.dumps({'leader':os.getpid(),'descendant':p.pid}),flush=True); time.sleep(60)")
            verify.dump(root / "command.json", [sys.executable, "-c", program, "--threads", "1"])
            worker = subprocess.Popen([sys.executable, str(Path(verify.__file__)), "_worker",
                str(root / "command.json"), str(root / "metrics.json"), "rlimit-as-supervised"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                children = json.loads(worker.stdout.readline())
                verify.terminate_supervised_worker(worker, root / "metrics.json.live.json")
                _, error = worker.communicate(timeout=10)
                self.assertEqual(worker.returncode, 125, error)
                metrics = json.loads((root / "metrics.json").read_text())
                self.assertEqual(metrics["supervision"]["stop_reason"], "worker_signal_15")
                self.assertIn(metrics["compiler_returncode"], (-signal.SIGTERM, -signal.SIGKILL))
                for pid in children.values():
                    status = Path('/proc') / str(pid) / 'status'
                    if status.exists():
                        state = next(line for line in status.read_text().splitlines() if line.startswith('State:'))
                        self.assertIn('Z', state)
            finally:
                if worker.poll() is None:
                    worker.send_signal(signal.SIGTERM)
                    worker.communicate(timeout=10)

    def test_worker_sigkill_triggers_real_compiler_parent_death_signal(self):
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                program = ("import ctypes,json,os,time; lib=ctypes.CDLL(None); sig=ctypes.c_int(); "
                           "ret=lib.prctl(2,ctypes.byref(sig),0,0,0); "
                           "print(json.dumps({'pid':os.getpid(),'get_result':ret,'signal':sig.value}),flush=True); time.sleep(60)")
                verify.dump(root / "command.json", [sys.executable, "-c", program, "--threads", "1"])
                worker = subprocess.Popen([sys.executable, str(Path(verify.__file__)), "_worker",
                    str(root / "command.json"), str(root / "metrics.json"), "rlimit-as-supervised"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
                try:
                    child = json.loads(worker.stdout.readline())
                    self.assertEqual(child['get_result'], 0)
                    self.assertEqual(child['signal'], signal.SIGKILL)
                    worker.kill()
                    worker.communicate(timeout=5)
                    self.assertEqual(worker.returncode, -signal.SIGKILL)
                    deadline = time.monotonic() + 2
                    status = Path('/proc') / str(child['pid']) / 'status'
                    while status.exists() and time.monotonic() < deadline:
                        if any(line.startswith('State:') and 'Z' in line for line in status.read_text().splitlines()):
                            break
                        time.sleep(.01)
                    if status.exists():
                        self.assertTrue(any(line.startswith('State:') and 'Z' in line for line in status.read_text().splitlines()))
                    self.assertFalse((root / 'metrics.json').exists())
                    self.assertEqual(json.loads((root / 'metrics.json.live.json').read_text())['status'], 'running')
                    self.assertIsNone(unrelated.poll())
                finally:
                    if worker.poll() is None:
                        verify.terminate_supervised_worker(worker, root / 'metrics.json.live.json')
        finally:
            unrelated.terminate()
            unrelated.wait(timeout=5)

    def test_parent_race_check_exits_before_running_compiler_code(self):
        program = ("import sys; sys.path.insert(0,sys.argv[1]); import verify; "
                   "verify.parent_death_sigkill(-1); print('should not execute')")
        result = subprocess.run([sys.executable, '-B', '-c', program, str(Path(verify.__file__).parent)],
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, -signal.SIGKILL)
        self.assertEqual(result.stdout, '')


class SupervisedCompletionTests(unittest.TestCase):
    def test_unresponsive_worker_fallback_only_signals_owned_worker(self):
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
        program = ("import json,os,signal,subprocess,sys,time; sys.path.insert(0,sys.argv[1]); import verify; "
                   "signal.signal(signal.SIGTERM,signal.SIG_IGN); parent=os.getpid(); "
                   "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True,"
                   "preexec_fn=lambda:verify.parent_death_sigkill(parent)); "
                   "print(json.dumps({'pid':child.pid}),flush=True); time.sleep(60)")
        worker = subprocess.Popen([sys.executable, '-B', '-c', program, str(Path(verify.__file__).parent)],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            child = json.loads(worker.stdout.readline())
            verify.terminate_supervised_worker(worker, Path('/does/not/exist'))
            worker.communicate(timeout=5)
            self.assertEqual(worker.returncode, -signal.SIGKILL)
            status = Path('/proc') / str(child['pid']) / 'status'
            if status.exists():
                self.assertTrue(any(line.startswith('State:') and 'Z' in line for line in status.read_text().splitlines()))
            self.assertIsNone(unrelated.poll())
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.communicate(timeout=5)
            unrelated.terminate()
            unrelated.wait(timeout=5)

    def test_driver_death_propagates_through_worker_to_compiler(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            verify.dump(root / 'command.json', [sys.executable, '-c',
                "import json,os,time; print(json.dumps({'pid':os.getpid()}),flush=True); time.sleep(60)",
                '--threads', '1'])
            program = ("import sys; sys.path.insert(0,sys.argv[1]); import verify; "
                       "worker=verify.launch_worker([sys.executable,verify.__file__,'_worker',sys.argv[2],sys.argv[3],"
                       "'rlimit-as-supervised'],None,'rlimit-as-supervised'); worker.wait()")
            driver = subprocess.Popen([sys.executable, '-B', '-c', program, str(Path(verify.__file__).parent),
                                       str(root/'command.json'), str(root/'metrics.json')],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                child = json.loads(driver.stdout.readline())
                live = json.loads((root/'metrics.json.live.json').read_text())
                driver.kill()
                driver.communicate(timeout=5)
                self.assertEqual(driver.returncode, -signal.SIGKILL)
                for pid in (live['worker_pid'], child['pid']):
                    status = Path('/proc') / str(pid) / 'status'
                    if status.exists():
                        self.assertTrue(any(line.startswith('State:') and 'Z' in line for line in status.read_text().splitlines()))
                self.assertFalse((root/'metrics.json').exists())
            finally:
                if driver.poll() is None:
                    driver.kill()
                    driver.communicate(timeout=5)

    def test_normal_compiler_exit_cleans_resistant_descendant_before_reap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            program = ("import pathlib,subprocess,sys; "
                       "p=subprocess.Popen([sys.executable,'-c',"
                       "\"import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); print('ready',flush=True); time.sleep(60)\"],stdout=subprocess.PIPE); "
                       "p.stdout.readline(); pathlib.Path(sys.argv[1]).write_text(str(p.pid))")
            code, watched = verify.supervised_run([sys.executable,'-c',program,str(root/'child.pid')],
                                                 root, root/'live.json')
            self.assertEqual(code, 0)
            self.assertEqual(watched['status'], 'completed')
            self.assertTrue(watched['owned_group_cleanup_before_reap'])
            status = Path('/proc')/(root/'child.pid').read_text()/'status'
            if status.exists():
                self.assertTrue(any(line.startswith('State:') and 'Z' in line for line in status.read_text().splitlines()))


if __name__ == "__main__":
    unittest.main()
