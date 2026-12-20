#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the generated profile's actual C attempts and Rattle retry consumers."""
import argparse, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
if not __debug__:
    raise RuntimeError("Optimized Python disables required validation")
COMPILER='31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    for n in ['compiler','generated','build','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--c-only',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    here=Path(__file__).resolve().parent;gen=a.generated.resolve();out=a.output.resolve();build=a.build.resolve()
    assert sha(a.compiler)==COMPILER,'Compiler differs'
    expected=json.loads((gen/'generation.json').read_text())['generated_sha256']
    assert {n:sha(gen/n) for n in expected}==expected,'Generated input changed'
    cc=Path(shutil.which('cc')).resolve()
    inputs={str(p):sha(p) for p in [Path(__file__),here/'mock.rt',here/'mock.c',here/'one_attempt.c',a.compiler,cc]}
    result={'status':'running','scope':'deterministic_tests_of_opt_in_profile','steps':[],
       'native_verdict':False,'blocking_syscall_termination_proved':False,'input_sha256':inputs}
    def save():(out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    def run(name,cmd,timeout=30):
        start=time.monotonic()
        with (out/(name+'.log')).open('w') as f:r=subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
        result['steps'].append({'name':name,'returncode':r.returncode,'seconds':time.monotonic()-start,'log_sha256':sha(out/(name+'.log'))});save()
        if r.returncode:raise RuntimeError(name+' failed; inspect log')
    save()
    try:
        run('c_compile',[cc,'-std=c11','-O2','-Wall','-Wextra','-Werror','-I',gen,here/'one_attempt.c','-o',out/'one-attempt'])
        run('c_one_attempt',[out/'one-attempt'])
        if not a.c_only:
            common=['--library-crates','core,os,access,global,alloc,heap,std','--threads','2','--crate-name','app']
            flags=list(common);objects=[]
            for n in ['core','os','access','global','alloc','heap','std','child_process']:
                flags+=['--interface',build/(n+'.rti'),'--codegen-interface',build/(n+'.rtc')];objects.append(build/(n+'.rto'))
            run('mock_object',[a.compiler,'object',*flags,'--baseline','--output',out/'app.rto',here/'mock.rt'],90)
            objects.append(out/'app.rto')
            run('mock_imports',[a.compiler,'imports',*common,'--output',out/'imports.o',*objects],90)
            run('mock_host',[cc,'-std=c11','-O2','-Wall','-Wextra','-Werror','-pthread','-include',gen/'abi.h',out/'imports.o',here/'mock.c','-o',out/'image'])
            run('mock_link',[a.compiler,'link','--unproved',*common,'--output',out/'app','--image',out/'image',*objects],90)
            run('mock_execute',[out/'app'],10)
            run('real_true',[build/'app'],10)
        assert {n:sha(gen/n) for n in expected}==expected
        assert {n:sha(n) for n in inputs}==inputs
        result.update(status='passed',c_cases=12,rattle_scenarios=0 if a.c_only else 9,
                      input_observations_unchanged=True,real_bin_true=not a.c_only,
                      evidence_rank_strongest_first=['actual generated Rattle consumers with deterministic host' if not a.c_only else 'not run: actual Rattle consumers','actual generated C single-attempt calls','real /bin/true smoke' if not a.c_only else 'not run: real /bin/true'])
        save()
    except BaseException as e:
        result.update(status='failed',error=str(e));save();raise
if __name__=='__main__':main()
