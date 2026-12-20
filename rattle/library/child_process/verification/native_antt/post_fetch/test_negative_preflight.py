#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dummy-input regression tests for negative-control baseline admission.

No compiler runs. A sentinel replaces subprocess.run: unchanged fixtures must
reach it, and tampered compiler/source/manifest or unadmitted baselines must
fail before it. These tests are provenance checks, not theorem evidence.
"""
import hashlib
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
RUNNER = ROOT/'negative.py'
HELPER = """from pathlib import Path
import hashlib,json

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tree_fingerprint(root):
 root=Path(root)
 entries={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
 return {'sha256':hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest(),'file_count':len(entries)}
def logic_inputs(command,manifest):
 result={}
 for i,arg in enumerate(command):
  if arg=='--logic':
   name,path=command[i+1].split('=',1)
   result[name]={'sha256':sha(Path(path)/'Lib.antt'),'file_count':1}
 return result
"""

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class CompilerInvoked(RuntimeError):
    pass

class NegativePreflightTests(unittest.TestCase):
    def fixture(self, root):
        compiler = root/'compiler'
        compiler.write_text('dummy compiler identity\n')
        source = root/'source'
        source.mkdir()
        (source/'Lib.antt').write_text('dummy accepted source identity\n')
        manifest = root/'logic.hashes'
        manifest.write_text('FetchedExecution fixture Lib.antt\n')
        helper = root/'helper.py'
        helper.write_text(HELPER)
        functions = runpy.run_path(str(helper))
        cache = root/'cache'
        (cache/'carried').mkdir(parents=True)
        for name, content in [('begun','begun'),('libraries','libraries'),
                              ('carried/sum','sum'),('FetchedExecution.oantt','interface')]:
            (cache/name).write_text(content+'\n')
        command = [str(compiler),'logic','--threads','1','--output',str(cache),
                   '--logic-hashes',str(manifest),'--logic','FetchedExecution='+str(source)]
        base = {'status':'passed','returncode':0,'input_observations_unchanged':True,
                'added_axioms':[], 'command':command,
                'compiler_sha256':sha(compiler), 'input_helper_sha256':sha(helper),
                'logic_hashes_sha256':sha(manifest),
                'logic_sources':functions['logic_inputs'](command,manifest),
                'checked_logic_output':functions['tree_fingerprint'](cache),
                'lemma_interface_sha256':sha(cache/'FetchedExecution.oantt')}
        receipt = root/'positive.json'
        receipt.write_text(json.dumps(base))
        return {'compiler':compiler,'source':source/'Lib.antt','manifest':manifest,
                'helper':helper,'receipt':receipt,'base':base,'root':root}

    def run_case(self, change=None, expected=None):
        with tempfile.TemporaryDirectory(prefix='post-fetch-preflight-') as directory:
            f = self.fixture(Path(directory))
            if change:
                change(f)
            argv = [str(RUNNER),'--positive-receipt',str(f['receipt']),
                    '--positive-receipt-sha256',sha(f['receipt']),
                    '--input-helper',str(f['helper']),
                    '--output',str(f['root']/'output')]
            caught = None
            with patch.object(sys,'argv',argv), patch('subprocess.run',
                    side_effect=CompilerInvoked('compiler sentinel')) as run:
                try:
                    runpy.run_path(str(RUNNER),run_name='__main__')
                except RuntimeError as error:
                    caught = error
            self.assertIsNotNone(caught)
            if expected is None:
                self.assertIsInstance(caught,CompilerInvoked)
                run.assert_called_once()
            else:
                self.assertNotIsInstance(caught,CompilerInvoked)
                self.assertIn(expected,str(caught))
                run.assert_not_called()

    def test_matching_fixture_reaches_compiler(self):
        self.run_case()

    def test_changed_compiler_stops_before_execution(self):
        self.run_case(lambda f:f['compiler'].write_text('different compiler\n'),
                      'Baseline compiler differs')

    def test_changed_source_stops_before_execution(self):
        self.run_case(lambda f:f['source'].write_text('different imported source\n'),
                      'Baseline logic sources differ')

    def test_changed_manifest_stops_before_execution(self):
        self.run_case(lambda f:f['manifest'].write_text('different manifest\n'),
                      'Baseline logic manifest differs')

    def test_unobserved_baseline_stops_before_execution(self):
        def change(f):
            f['base']['input_observations_unchanged']=False
            f['receipt'].write_text(json.dumps(f['base']))
        self.run_case(change,'Baseline not accepted with unchanged inputs')

    def test_axiom_baseline_stops_before_execution(self):
        def change(f):
            f['base']['added_axioms']=['dummy.axiom']
            f['receipt'].write_text(json.dumps(f['base']))
        self.run_case(change,'Baseline adds axioms')

if __name__=='__main__':
    unittest.main()
