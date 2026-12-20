# SPDX-License-Identifier: Apache-2.0
"""Focused binding regressions; real semantic controls run in check.py."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import check


ROOT = Path(__file__).resolve().parent


class BindingRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exact installed bytes are private proof inputs, not public Git fixtures.
        # A source-only checkout can supply them using LIBC_PROOF_INPUTS.
        import os
        directory = Path(os.environ.get('LIBC_PROOF_INPUTS', str(ROOT/'inputs')))
        cls.raw = {name: (directory/name).read_bytes() for name in check.PINS}
        cls.capture = json.loads((directory/'capture.json').read_text())

    def test_unchanged_complete_inputs_extract(self):
        functions, metadata, public = check.extract(self.raw)
        self.assertEqual(set(functions), {'__errno_location', 'waitpid', 'wait4'})
        self.assertEqual(metadata['tls_symbol_offset'], 16)
        self.assertEqual(public['functions']['__errno_location']['size_bytes'], 21)

    def test_outside_code_mutation_fails_before_parser(self):
        changed = {**self.raw, 'libc.elf': self.raw['libc.elf']+b'outer translation unit change'}
        with patch.object(check, 'ELF', side_effect=AssertionError('Parser must not be called')):
            with self.assertRaisesRegex(ValueError, 'Full-file pin mismatch: libc.elf'):
                check.extract(changed)

    def test_loader_change_fails_before_parser(self):
        changed = {**self.raw, 'loader.elf': self.raw['loader.elf']+b'change'}
        with patch.object(check, 'ELF', side_effect=AssertionError('Parser must not be called')):
            with self.assertRaisesRegex(ValueError, 'Full-file pin mismatch: loader.elf'):
                check.extract(changed)

    def test_different_recorded_loader_resolution_rejected(self):
        changed = json.loads(json.dumps(self.capture))
        changed['loader_resolved_files'][0]['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'Capture loader resolution differs'):
            check.validate_capture(self.raw, changed)

    def test_unreviewed_loader_environment_rejected(self):
        changed = json.loads(json.dumps(self.capture))
        changed['loader_environment']['LD_PRELOAD'] = 'unreviewed'
        with self.assertRaisesRegex(ValueError, 'reviewed loader environment'):
            check.validate_capture(self.raw, changed)

    def test_metadata_controls_preserve_selected_bodies(self):
        functions, _, _ = check.extract(self.raw)
        controls = check.structural_controls(self.raw, functions)
        self.assertEqual(len(controls), 4)
        self.assertTrue(all(c.get('selected_function_bytes_unchanged') for c in controls[:3]))

    def test_persistent_whole_file_mutation_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'libc.elf'
            p.write_bytes(self.raw['libc.elf'])
            bound = check.BoundFiles({'libc.elf': p})
            p.write_bytes(self.raw['libc.elf']+b'outside selected instructions')
            with self.assertRaisesRegex(ValueError, 'Bound input changed'):
                bound.verify()

    def test_same_bytes_symlink_retarget_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('first', 'second'):
                (root/name).write_bytes(b'same bytes')
            (root/'selected').symlink_to(root/'first')
            bound = check.BoundFiles({'input': root/'selected'})
            (root/'selected').unlink()
            (root/'selected').symlink_to(root/'second')
            with self.assertRaisesRegex(ValueError, 'Bound input changed'):
                bound.verify()

    def test_generated_query_mutation_during_solver_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file = root/'bound'
            input_file.write_bytes(b'unchanged')
            bound = check.BoundFiles({'input': input_file, 'solver': input_file})

            def mutate_query(argv, **kwargs):
                Path(argv[-1]).write_text('(assert false)\n(check-sat)\n')
                return subprocess.CompletedProcess(argv, 0, 'sat\n', '')

            with patch.object(check.subprocess, 'run', side_effect=mutate_query):
                with self.assertRaisesRegex(ValueError, 'Generated SMT input changed'):
                    check.solve(Path('/unused-synthetic-solver'), root/'query.smt2',
                                '(check-sat)\n', 'sat', bound)

    def test_bare_solver_executes_bound_file_instead_of_path_shadow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'chosen').mkdir()
            (root/'shadow').mkdir()
            for folder, answer in (('chosen', 'sat'), ('shadow', 'unsat')):
                executable = root/folder/'z3'
                executable.write_text('#!/bin/sh\nprintf "'+answer+'\\n"\n')
                executable.chmod(0o700)
            old_cwd = Path.cwd()
            try:
                os.chdir(root/'chosen')
                bound = check.BoundFiles({'solver': Path('z3')})
                with patch.dict(os.environ, {'PATH': str(root/'shadow')+':/usr/bin:/bin'}):
                    result = check.solve(Path('z3'), root/'query.smt2', '(check-sat)\n', 'sat', bound)
                self.assertEqual(result['observed'], 'sat')
            finally:
                os.chdir(old_cwd)


if __name__ == '__main__':
    unittest.main(verbosity=2)
