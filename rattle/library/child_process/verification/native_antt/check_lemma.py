#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check an explicit AnTT lemma against a receipt-bound upstream X86 library.

This checks the declared lemma only. It does not create a whole-program verdict.
Observed input hashes bind bytes at the boundaries, not concurrent-write exclusion.
The prior proof cache and proof-checker implementation remain trusted inputs.
"""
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
PROJECT = ROOT/'repo/rattle/library/child_process/verification'
COMPILER = Path('/opt/sg-private/rattle-toolchain-20261219/compiler')
SOURCE = Path('/opt/sg-private/rattle-lifecycle-proof-20261219/source')
WORK_ROOT = Path('/run/rattle-native-antt-20261220')
COMPILER_SHA256 = '31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-receipt', type=Path, required=True)
    p.add_argument('--model-receipt-sha256', required=True)
    p.add_argument('--lemma-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    work = a.output.resolve()
    require(work.parent == WORK_ROOT, 'Use a fresh direct child of '+str(WORK_ROOT))
    require(not work.exists(), 'Output already exists')
    require(shutil.disk_usage(WORK_ROOT).free >= 450*1024**2, 'Less than 450 MiB free')
    work.mkdir(mode=0o700)
    receipt = {'status':'running','scope':'explicit_antt_lemma',
               'whole_native_verdict':False,'complete_adapter_proved':False,
               'added_axioms':[],'compiler_threads':1}
    def save():
        (work/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    save()
    try:
        self_path = Path(__file__).resolve()
        self_hash = sha256(self_path)
        helper_path = PROJECT/'rattle_lifecycle/verify.py'
        helper_hash = sha256(helper_path)
        spec = importlib.util.spec_from_file_location('native_antt_inputs',helper_path)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        require(sha256(helper_path)==helper_hash, 'Input helper changed while loading')
        require(sha256(COMPILER)==COMPILER_SHA256, 'Compiler hash differs')
        model_receipt_hash = sha256(a.model_receipt)
        require(model_receipt_hash==a.model_receipt_sha256, 'Model receipt hash differs')
        base = json.loads(a.model_receipt.read_text())
        require(base['status']=='passed' and base['returncode']==0 and
                base['input_observations_unchanged'] is True, 'Model prerequisite did not pass')
        require(base['compiler_sha256']==COMPILER_SHA256 and
                base['input_helper_sha256']==helper_hash, 'Model tools differ')
        command = list(base['command'])
        require(command[0]==str(COMPILER) and command[1]=='logic', 'Wrong prerequisite command')
        require(not any(x in command for x in ['--axiom','--untracked','--only','--sliced','--trial']),
                'Unexpected proof weakening option')
        base_manifest = Path(command[command.index('--logic-hashes')+1])
        base_cache = Path(command[command.index('--output')+1])
        helper.require_same('model input manifest',base['logic_hashes_sha256'],sha256(base_manifest))
        helper.require_same('model source observations',base['logic_sources'],
                            helper.logic_inputs(command,base_manifest))
        helper.require_same('model cache',base['checked_logic_output'],
                            helper.tree_fingerprint(base_cache))
        model_inputs = {relative:sha256(SOURCE/'x86-model'/relative)
                        for relative in base['model_source_hashes']}
        helper.require_same('all pinned model inputs',base['model_source_hashes'],model_inputs)

        lemma_dir = a.lemma_dir.resolve()
        lemma_inputs = helper.tree_fingerprint(lemma_dir)
        copied = work/'lemma'
        shutil.copytree(lemma_dir,copied)
        helper.require_same('lemma copy',lemma_inputs,helper.tree_fingerprint(copied))
        paths = sorted(x.relative_to(copied).as_posix() for x in copied.rglob('*.antt'))
        require('Lib.antt' in paths, 'Lemma library needs Lib.antt')
        raw = b''.join((copied/f).read_bytes()+b'\0' for f in paths)
        manifest = work/'logic.hashes'
        manifest.write_bytes(base_manifest.read_bytes())
        with manifest.open('a') as f:
            print('WaitAdapter',hashlib.sha256(len(raw).to_bytes(8,'little')+raw).hexdigest(),
                  *paths,file=f)
        checked = work/'checked_logic'
        shutil.copytree(base_cache,checked)
        helper.require_same('private model cache copy',base['checked_logic_output'],
                            helper.tree_fingerprint(checked))
        command[command.index('--output')+1]=str(checked)
        command[command.index('--logic-hashes')+1]=str(manifest)
        command += ['--logic','WaitAdapter='+str(copied)]
        inputs = helper.logic_inputs(command,manifest)
        manifest_hash = sha256(manifest)
        receipt.update(command=command,runner_sha256=self_hash,input_helper_sha256=helper_hash,
                       compiler_sha256=COMPILER_SHA256,model_receipt=str(a.model_receipt),
                       model_receipt_sha256=model_receipt_hash,model_source_hashes=model_inputs,
                       model_cache_input=base['checked_logic_output'],
                       lemma_original=str(lemma_dir),lemma_source_fingerprint=lemma_inputs,
                       lemma_files={name:sha256(copied/name) for name in paths},
                       logic_hashes_sha256=manifest_hash,logic_sources=inputs)
        save()
        start=time.monotonic()
        with (work/'check.log').open('w') as log:
            try:
                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=240)
                returncode=result.returncode
            except subprocess.TimeoutExpired:
                returncode='timeout'
        receipt.update(returncode=returncode,seconds=time.monotonic()-start,
                       child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        helper.require_same('runner after check',self_hash,sha256(self_path))
        helper.require_same('helper after check',helper_hash,sha256(helper_path))
        helper.require_same('compiler after check',COMPILER_SHA256,sha256(COMPILER))
        helper.require_same('model receipt after check',model_receipt_hash,sha256(a.model_receipt))
        helper.require_same('model cache after check',base['checked_logic_output'],
                            helper.tree_fingerprint(base_cache))
        helper.require_same('logic manifest after check',manifest_hash,sha256(manifest))
        helper.require_same('logic sources after check',inputs,helper.logic_inputs(command,manifest))
        helper.require_same('original lemma after check',lemma_inputs,
                            helper.tree_fingerprint(lemma_dir))
        helper.require_same('snapshot lemma after check',lemma_inputs,
                            helper.tree_fingerprint(copied))
        helper.require_same('all pinned model inputs after check',model_inputs,
                            {relative:sha256(SOURCE/'x86-model'/relative)
                             for relative in model_inputs})
        receipt['input_observations_unchanged']=True
        receipt['check_log_sha256']=sha256(work/'check.log')
        if returncode!=0:
            raise RuntimeError('AnTT did not accept the lemma; inspect check.log')
        require((checked/'WaitAdapter.oantt').is_file(), 'Expected lemma interface was not written')
        receipt.update(status='passed',lemma_checked=True,
                       lemma_interface_sha256=sha256(checked/'WaitAdapter.oantt'),
                       checked_logic_output=helper.tree_fingerprint(checked))
        save()
        print(json.dumps({'status':'passed','receipt':str(work/'receipt.json')},indent=2))
    except BaseException as e:
        receipt.update(status='failed',error=type(e).__name__+': '+str(e))
        save()
        raise


if __name__=='__main__':
    main()
