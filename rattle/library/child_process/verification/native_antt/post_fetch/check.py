#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the pinned WaitExecution and FetchedExecution libraries.

A complete admitted logic receipt containing WaitAdapter is required. This is
component evidence, never a whole-native verdict. Reusing a proof cache trusts
that cache, as Rattle itself does. Input hashes bind observed bytes, not an
immutable filesystem snapshot. --reuse-owned-cache is for a cache you own.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()

def require(ok, why):
    if not ok:
        raise RuntimeError(why)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-receipt', type=Path, required=True)
    p.add_argument('--base-receipt-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--input-helper', type=Path,
                   default=ROOT.parent.parent/'rattle_lifecycle/verify.py')
    p.add_argument('--reuse-owned-cache', action='store_true',
                   help='Reuse the receipt cache in place; only for your own isolated cache')
    a = p.parse_args()
    work = a.output.resolve()
    require(not work.exists(), 'Output already exists')
    work.mkdir(parents=True, mode=0o700)
    r = {'status':'preflight', 'scope':'post-fetch execution only',
         'whole_native_verdict':False, 'machine_cycle_proved':False,
         'complete_adapter_proved':False, 'added_axioms':[], 'compiler_threads':1}
    def save():
        (work/'receipt.json').write_text(json.dumps(r, indent=2)+'\n')
    save()
    try:
        pins_path = ROOT/'pins.json'
        pins = json.loads(pins_path.read_text())
        runner_hash = sha(Path(__file__))
        pins_hash = sha(pins_path)
        require(sha(a.base_receipt)==a.base_receipt_sha256, 'Base receipt hash differs')
        base = json.loads(a.base_receipt.read_text())
        require(base['status']=='passed' and base['returncode']==0 and
                base['input_observations_unchanged'] is True, 'Base is not admitted')
        require(not base.get('added_axioms'), 'Base adds axioms')
        require(sha(a.input_helper)==pins['input_helper_sha256'], 'Input helper differs')
        spec = importlib.util.spec_from_file_location('bound_inputs', a.input_helper)
        h = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(h)
        command = list(base['command'])
        require(command[1]=='logic', 'Expected a logic receipt')
        require(not any(x in command for x in
                        ['--axiom','--untracked','--only','--sliced','--trial']),
                'Unexpected weakening option')
        compiler = Path(command[0])
        require(sha(compiler)==pins['compiler_sha256']==base['compiler_sha256'],
                'Compiler differs')
        original_cache = Path(command[command.index('--output')+1])
        base_manifest = Path(command[command.index('--logic-hashes')+1])
        require(sha(base_manifest)==base['logic_hashes_sha256'], 'Base manifest differs')
        require(h.logic_inputs(command, base_manifest)==base['logic_sources'],
                'Base logic source differs')
        for name, wanted in pins['required_logic'].items():
            require(base['logic_sources'].get(name)==wanted, 'Pinned dependency differs: '+name)
        require(h.tree_fingerprint(original_cache)==base['checked_logic_output'],
                'Base cache differs')
        cache_bytes = sum(x.stat().st_size for x in original_cache.rglob('*') if x.is_file())
        needed = 512*1024**2 + (0 if a.reuse_owned_cache else cache_bytes)
        require(shutil.disk_usage(work).free>=needed, 'Insufficient disk headroom')
        cache = original_cache if a.reuse_owned_cache else work/'checked_logic'
        if not a.reuse_owned_cache:
            shutil.copytree(original_cache, cache)
            require(h.tree_fingerprint(cache)==base['checked_logic_output'], 'Cache copy differs')
        manifest = work/'logic.hashes'
        manifest.write_bytes(base_manifest.read_bytes())
        mounted = {command[i+1].split('=',1)[0]:i+1
                   for i,x in enumerate(command) if x=='--logic'}
        for name, item in pins['modules'].items():
            source = ROOT/item['relative']
            require(sha(source/'Lib.antt')==item['file_sha256'], 'Bundled source differs: '+name)
            snapshot = work/'logic'/name
            snapshot.parent.mkdir(exist_ok=True)
            shutil.copytree(source, snapshot)
            if name in mounted:
                require(base['logic_sources'][name]==item['logic'], 'Existing module differs: '+name)
                command[mounted[name]] = name+'='+str(snapshot)
            else:
                paths = sorted(str(x.relative_to(snapshot)) for x in snapshot.rglob('*.antt'))
                raw = b''.join((snapshot/x).read_bytes()+b'\0' for x in paths)
                digest = hashlib.sha256(len(raw).to_bytes(8,'little')+raw).hexdigest()
                require({'sha256':digest,'file_count':len(paths)}==item['logic'], 'Module manifest differs')
                with manifest.open('a') as f:
                    print(name, digest, *paths, file=f)
                command += ['--logic', name+'='+str(snapshot)]
        command[command.index('--output')+1] = str(cache)
        command[command.index('--logic-hashes')+1] = str(manifest)
        if '--threads' in command:
            command[command.index('--threads')+1] = '1'
        else:
            command += ['--threads','1']
        inputs = h.logic_inputs(command, manifest)
        r.update(status='running', command=command,
                 base_receipt_sha256=a.base_receipt_sha256,
                 compiler_sha256=sha(compiler), input_helper_sha256=sha(a.input_helper),
                 runner_sha256=runner_hash, pins_sha256=pins_hash,
                 logic_hashes_sha256=sha(manifest), logic_sources=inputs,
                 reused_owned_cache=a.reuse_owned_cache,
                 theorem_names=pins['theorems'])
        save()
        start = time.monotonic()
        with (work/'check.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        r.update(returncode=result.returncode, seconds=time.monotonic()-start)
        require(sha(Path(__file__))==runner_hash and sha(pins_path)==pins_hash, 'Checker inputs changed')
        require(sha(compiler)==r['compiler_sha256'], 'Compiler changed')
        require(h.logic_inputs(command,manifest)==inputs, 'Proof source changed')
        if not a.reuse_owned_cache:
            require(h.tree_fingerprint(original_cache)==base['checked_logic_output'], 'Base cache changed')
        require(sha(a.base_receipt)==a.base_receipt_sha256, 'Base receipt changed')
        r.update(input_observations_unchanged=True, check_log_sha256=sha(work/'check.log'))
        require(result.returncode==0, 'AnTT did not accept; inspect check.log')
        r.update(status='passed', interfaces={name:sha(cache/(name+'.oantt'))
                 for name in pins['modules']}, checked_logic_output=h.tree_fingerprint(cache))
        save()
        print(json.dumps({'status':r['status'],'receipt':str(work/'receipt.json')}))
    except BaseException as e:
        r.update(status='failed', error=type(e).__name__+': '+str(e))
        save()
        raise

if __name__=='__main__':
    main()
