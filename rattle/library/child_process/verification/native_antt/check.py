#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the existing pinned X86 AnTT library; this is not an adapter theorem."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path('/opt/sg-private/rattle-native-composition-20261220')
REPO = ROOT / 'repo'
SOURCE = Path('/opt/sg-private/rattle-lifecycle-proof-20261219/source')
COMPILER = Path('/opt/sg-private/rattle-toolchain-20261219/compiler')
PEER = Path('/run/sg-rattle-lifecycle-proof-20261219')
WORK_ROOT = Path('/run/rattle-native-antt-20261220')
EXPECTED_COMPILER = '31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a'
REV = 'b4d6298002fa98be3ab9c9964f5569001f6ddb46'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--lemma-dir', type=Path)
    args = parser.parse_args()
    WORK = args.output.resolve()
    if WORK.parent != WORK_ROOT:
        raise RuntimeError('Output must be a fresh direct child of '+str(WORK_ROOT))
    self_path = Path(__file__).resolve()
    self_hash = digest(self_path.read_bytes())
    WORK.parent.mkdir(parents=True, exist_ok=True)
    if WORK.exists():
        raise RuntimeError('Use a fresh model-check output directory')
    if shutil.disk_usage(WORK.parent).free < 512*1024**2:
        raise RuntimeError('Less than 512 MiB free for the private model check')
    WORK.mkdir(mode=0o700)
    receipt = {'status':'running','scope':'upstream_x86_logic_check_with_optional_explicit_lemma',
               'runner_sha256':self_hash,
               'native_adapter_theorem_proved':False,'whole_native_verdict':False,
               'added_axioms':[],'compiler_threads':1}
    def save():
        (WORK/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    save()
    try:
        helper_path = REPO/'rattle/library/child_process/verification/rattle_lifecycle/verify.py'
        spec = importlib.util.spec_from_file_location('proof_inputs',helper_path)
        helper_hash = digest(helper_path.read_bytes())
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        if digest(helper_path.read_bytes()) != helper_hash:
            raise RuntimeError('Input helper changed while loading')
        prior_path = Path('/opt/sg-private/rattle-process/rattle/library/child_process/verification/rattle_lifecycle/receipt.json')
        prior, prior_sha = helper.load_reuse_receipt(prior_path)
        logic = helper.make_logic(SOURCE,WORK)
        cache = helper.tree_fingerprint(PEER/'checked_logic')
        compiler_hash = helper.sha256(COMPILER)
        helper.require_same('pinned compiler',EXPECTED_COMPILER,compiler_hash)
        helper.check_reuse(prior,compiler=compiler_hash,manifest=helper.sha256(WORK/'logic.hashes'),checked_logic=cache)
        lock = subprocess.check_output(['git','show',REV+':rattle/compiler/backend/refinement/model/source/model.lock'],
                                       cwd=REPO,env=dict(os.environ,GIT_NO_LAZY_FETCH='1'))
        (WORK/'model.lock').write_bytes(lock)
        model_inputs = {}
        for line in lock.decode().splitlines():
            expected, relative = line.split()
            path = SOURCE/'x86-model'/relative
            raw = path.read_bytes()
            text = raw.decode()
            if text.startswith('-- Copyright '):
                lines = text.split('\n')
                for at, part in enumerate(lines):
                    if part.startswith(('-- SPDX-License-Identifier: ','-- Modified by ')):
                        text = '\n'.join(lines[at+1:])
                        break
                    if not part.startswith('--'):
                        break
            helper.require_same('pinned model '+relative,expected,digest(text.encode()))
            model_inputs[relative] = digest(raw)
        folder = SOURCE/'x86-model/x86/antt/X86'
        paths = sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*.antt'))
        expected_paths = sorted(p[len('x86/antt/X86/'):] for p in model_inputs if p.startswith('x86/antt/X86/'))
        helper.require_same('complete locked X86 module set',expected_paths,paths)
        contents = b''.join((folder/p).read_bytes()+b'\0' for p in paths)
        with (WORK/'logic.hashes').open('a') as out:
            print('X86',digest(len(contents).to_bytes(8,'little')+contents),*paths,file=out)
        logic += ['--logic','X86='+str(folder)]
        if args.lemma_dir:
            lemma_dir = args.lemma_dir.resolve()
            paths = sorted(p.relative_to(lemma_dir).as_posix() for p in lemma_dir.rglob('*.antt'))
            if not paths or 'Lib.antt' not in paths:
                raise RuntimeError('Lemma library must have Lib.antt and explicit source files')
            contents = b''.join((lemma_dir/p).read_bytes()+b'\0' for p in paths)
            with (WORK/'logic.hashes').open('a') as out:
                print('WaitAdapter',digest(len(contents).to_bytes(8,'little')+contents),*paths,file=out)
            logic += ['--logic','WaitAdapter='+str(lemma_dir)]
            receipt['lemma_sources'] = {p:digest((lemma_dir/p).read_bytes()) for p in paths}
        before_logic = helper.logic_inputs(logic,WORK/'logic.hashes')
        manifest_hash = helper.sha256(WORK/'logic.hashes')
        checked = WORK/'checked_logic'
        shutil.copytree(PEER/'checked_logic',checked)
        helper.require_same('private checked-logic copy',cache,helper.tree_fingerprint(checked))
        command = [str(COMPILER),'logic','--crate-name','native_x86_model','--threads','1',
                   '--output',str(checked),*logic]
        receipt.update(command=command,compiler_sha256=compiler_hash,
                       input_helper_sha256=helper_hash,prior_receipt_sha256=prior_sha,
                       model_source_count=len(model_inputs),
                       model_lock_sha256=digest(lock),model_source_hashes=model_inputs,
                       logic_hashes_sha256=manifest_hash,logic_sources=before_logic,
                       checked_logic_input=cache)
        save()
        start = time.monotonic()
        with (WORK/'check.log').open('w') as log:
            try:
                result = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=240)
                returncode = result.returncode
            except subprocess.TimeoutExpired:
                returncode = 'timeout'
        receipt.update(returncode=returncode,seconds=time.monotonic()-start,
                       child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        helper.require_same('runner after check',self_hash,helper.sha256(self_path))
        helper.require_same('input helper after check',helper_hash,helper.sha256(helper_path))
        helper.require_same('prior receipt after check',prior_sha,helper.sha256(prior_path))
        helper.require_same('compiler after check',compiler_hash,helper.sha256(COMPILER))
        helper.require_same('source manifest after check',manifest_hash,helper.sha256(WORK/'logic.hashes'))
        helper.require_same('logic sources after check',before_logic,helper.logic_inputs(logic,WORK/'logic.hashes'))
        helper.require_same('peer checked logic after check',cache,helper.tree_fingerprint(PEER/'checked_logic'))
        helper.require_same('model sources after check',model_inputs,
                            {p:helper.sha256(SOURCE/'x86-model'/p) for p in model_inputs})
        receipt['input_observations_unchanged'] = True
        if returncode != 0:
            raise RuntimeError('The X86 logic prerequisite did not pass; inspect check.log')
        receipt.update(status='passed',lemma_checked=bool(args.lemma_dir),
                       checked_logic_output=helper.tree_fingerprint(checked))
        save()
        print(json.dumps({'status':'passed','receipt':str(WORK/'receipt.json')},indent=2))
    except BaseException as error:
        receipt.update(status='failed',error=type(error).__name__+': '+str(error))
        save()
        raise


if __name__=='__main__':
    main()
