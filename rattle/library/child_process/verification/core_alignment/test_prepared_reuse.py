#!/usr/bin/env python3
"""Focused negative controls for successful-step-only preparation reuse."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


MODULE = Path(__file__).with_name('verify.py')
spec = importlib.util.spec_from_file_location('alignment_verify', MODULE)
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


class Helper:
    @staticmethod
    def require_same(label, wanted, actual):
        if wanted != actual:
            raise RuntimeError(label)


class PreparedReuse(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.expected = []
        self.receipt = {'status': 'failed', 'steps': []}
        for name, outputs in [('core_interface', ['core.rti', 'core.rtc']),
                              ('core_contracts', ['core.contracts', 'core.contracts.below',
                                                  'core.contracts.layouts', 'core.contracts.records'])]:
            paths = [self.root / n for n in outputs]
            for path in paths:
                path.write_text('exact compiled ' + path.name)
            command = ['/exact/compiler', name, '--threads', '1']
            measured = {'compiler_returncode': 0, 'supervision': {'status': 'completed'}}
            (self.root / (name + '.command.json')).write_text(json.dumps(command))
            (self.root / (name + '.metrics.json')).write_text(json.dumps(measured))
            log = self.root / (name + '.log')
            log.write_text('success')
            self.receipt['steps'].append({
                'name': name, 'status': 'passed', 'accepted': True,
                'returncode': 0, 'timed_out': False, 'command': command,
                'measurements': measured, 'log_sha256': verify.sha(log),
                'output_hashes': {str(p): verify.sha(p) for p in paths},
            })
            self.expected.append((name, command, paths))
        self.receipt['steps'].append({'name': 'alignment_theorem', 'status': 'failed',
                                      'accepted': False, 'returncode': 1})

    def tearDown(self):
        self.temporary.cleanup()

    def check(self):
        return verify.validate_prepared_steps(self.receipt, self.root, self.expected, Helper)

    def test_failed_theorem_does_not_hide_successful_preparation(self):
        bound = self.check()
        self.assertEqual(len(bound), 12)
        self.assertEqual(self.receipt['steps'][-1]['status'], 'failed')
        self.assertFalse(any('theorem' in str(p) for p in bound))

    def test_failed_preparation_refused(self):
        self.receipt['steps'][1]['accepted'] = False
        with self.assertRaises(RuntimeError):
            self.check()

    def test_changed_preparation_command_refused(self):
        self.receipt['steps'][1]['command'] = ['/exact/compiler', 'contracts', '--unproved']
        with self.assertRaises(RuntimeError):
            self.check()

    def test_changed_compiled_artifact_refused(self):
        (self.root / 'core.contracts').write_text('changed')
        with self.assertRaises(RuntimeError):
            self.check()

    def test_resource_stop_cannot_count_as_success(self):
        self.receipt['steps'][1]['measurements']['supervision']['status'] = 'resource_stop'
        with self.assertRaises(RuntimeError):
            self.check()

    def test_final_metrics_must_match(self):
        (self.root / 'core_contracts.metrics.json').write_text('{"compiler_returncode": 0}')
        with self.assertRaises(RuntimeError):
            self.check()


class CleanPrefix(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.original = self.root / 'original'
        self.original.mkdir()
        self.names = ['core.rti', 'core.rtc', 'core.contracts', 'core.contracts.below',
                      'core.contracts.layouts', 'core.contracts.records']
        for name in self.names:
            (self.original / name).write_text('verified bytes: ' + name)
        self.cache = self.original / 'core.contracts.cache'
        self.cache.mkdir()
        (self.cache / 'unbound.oantt').write_text('pre-existing unbound cache')
        self.target = self.root / 'clean'
        self.expected = {name: verify.sha(self.original / name) for name in self.names}
        verify.stage_prepared_prefix(self.original, self.target, self.expected, Helper)

    def tearDown(self):
        self.temporary.cleanup()

    def test_existing_cache_is_not_staged(self):
        self.assertEqual(sorted(p.name for p in self.target.iterdir()), sorted(self.names))
        self.assertTrue(self.cache.is_dir())
        for name in self.names:
            self.assertTrue((self.target / name).samefile(self.original / name))
        verify.verify_clean_prefix(self.target, self.expected, Helper)

    def test_added_sibling_cache_is_rejected(self):
        (self.target / 'core.contracts.cache').mkdir()
        with self.assertRaises(RuntimeError):
            verify.verify_clean_prefix(self.target, self.expected, Helper)

    def test_same_bytes_symlink_is_rejected(self):
        path = self.target / 'core.contracts'
        path.unlink()
        path.symlink_to(self.original / 'core.contracts')
        with self.assertRaises(RuntimeError):
            verify.verify_clean_prefix(self.target, self.expected, Helper)

    def test_artifact_change_is_rejected(self):
        (self.target / 'core.contracts').write_text('changed bytes')
        with self.assertRaises(RuntimeError):
            verify.verify_clean_prefix(self.target, self.expected, Helper)

    def test_original_change_cannot_become_new_expected_bytes(self):
        (self.original / 'core.contracts').write_text('changed after receipt validation')
        with self.assertRaises(RuntimeError):
            verify.stage_prepared_prefix(self.original, self.root / 'another', self.expected, Helper)


if __name__ == '__main__':
    unittest.main()
