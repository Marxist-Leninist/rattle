#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt in to a separate bounded-retry build and its deterministic checks."""
import argparse, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
if not __debug__:
    raise RuntimeError("Optimized Python disables required validation")
COMPILER='31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a'
CRATES=['core','os','access','global','alloc','heap','std']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    for n in ['base','retry','compiler','library','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();here=Path(__file__).resolve().parent;out=a.output.resolve()
    assert sha(a.compiler)==COMPILER,'Compiler differs'
    assert shutil.disk_usage(out.parent).free>=512*1024**2,'Less than 512 MiB scratch free'
    lib=a.library.resolve()
    libraries={str(f.relative_to(lib)):sha(f) for n in CRATES for f in (lib/n/'src').rglob('*.rt')}
    assert libraries and all((lib/n/'src/lib.rt').is_file() for n in CRATES),'Incomplete library'
    out.mkdir(parents=True,exist_ok=False)
    result={'status':'running','profile':'opt_in_bounded_64_attempts','steps':[],
        'compiler_sha256':COMPILER,'library_sources':libraries,'native_verdict':False,
        'unproved_build_retained':True,'scripts_sha256':{n:sha(here/n) for n in ['run.py','generate.py','test.py','mock.rt','mock.c','one_attempt.c','real.rt']}}
    def save():(out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    def run(name,cmd,timeout=240,env=None):
        start=time.monotonic()
        with (out/(name+'.log')).open('w') as f:r=subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,timeout=timeout,env=env)
        result['steps'].append({'name':name,'returncode':r.returncode,'seconds':time.monotonic()-start,'log_sha256':sha(out/(name+'.log'))});save()
        if r.returncode:raise RuntimeError(name+' failed')
    save()
    try:
        generated=out/'child_process'
        run('generate',['python3',here/'generate.py','--base',a.base,'--retry',a.retry,'--output',generated])
        env=dict(os.environ,RATTLE=str(a.compiler.resolve()),RATTLE_LIBRARY=str(lib))
        run('build',['bash',generated/'build.sh',out/'build',here/'real.rt'],env=env)
        run('test',['python3',here/'test.py','--compiler',a.compiler,'--generated',generated,'--build',out/'build','--output',out/'tests'])
        assert sha(a.compiler)==COMPILER
        assert {n:sha(lib/n) for n in libraries}==libraries,'Library inputs changed'
        assert {n:sha(here/n) for n in result['scripts_sha256']}==result['scripts_sha256'],'Runner inputs changed'
        result.update(status='passed',generation_sha256=sha(generated/'generation.json'),
                      tests_sha256=sha(out/'tests/receipt.json'),real_elf_sha256=sha(out/'build/app'),
                      mock_elf_sha256=sha(out/'tests/app'),input_observations_unchanged=True)
        save()
    except BaseException as e:
        result.update(status='failed',error=str(e));save();raise
if __name__=='__main__':main()
