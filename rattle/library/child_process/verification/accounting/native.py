#!/usr/bin/env python3
"""Rebuild the real ledger CLI with the existing unproved native build recipe.

The build has no native proof verdict. A separately owned process group is
sampled under the same memory/disk floors as the helper checks. Compiler wrappers
exec exact bound tools with parent-death signaling and serial Rattle threads.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
PIN = '618af47909f01a300b38ba0964a87ba011f54fab106e719a91b927852e6737ed'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def helper(path):
    if sha(path) != PIN:
        raise RuntimeError('Reviewed supervisor changed')
    spec = importlib.util.spec_from_file_location('native_supervisor', path)
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)
    return s


def exec_tool(config, tool):
    c = json.loads(Path(config).read_text())
    s = helper(c['supervisor'])
    # This build has its own unreaped session leader. The shell is the parent
    # except when it directly execs its final command.
    parent = int(os.environ['INTERVAL_BUILD_WORKER']) if os.getpid() == os.getpgrp() else os.getpgrp()
    s.parent_death_sigkill(parent)
    executable = c[tool]
    if sha(executable) != c['tool_hashes'][tool]:
        raise RuntimeError('Bound native tool changed')
    args = sys.argv[4:]
    if tool == 'compiler':
        if args[0] not in ('interface','object','imports','link'):
            raise RuntimeError('Unexpected native compiler action')
        index = args.index('--threads')
        args[index+1] = '1'
    os.execv(executable, [executable, *args])


def worker(config, metrics):
    c = json.loads(Path(config).read_text())
    s = helper(c['supervisor'])
    s.RSS_THRESHOLD = 2*1024**3
    s.HOST_MEMORY_FLOOR = s.DISK_FREE_FLOOR = 1024**3
    s.POLL_SECONDS = 0.05
    original_observe = s.process_observation

    def group_observe(pid):
        # The caller retains the directly owned group leader unreaped while
        # sampling and signalling, preventing its process-group ID reuse.
        result = original_observe(pid)
        total_rss = 0
        for candidate in Path('/proc').iterdir():
            if not candidate.name.isdecimal():
                continue
            try:
                fields = (candidate/'stat').read_text().rpartition(')')[2].split()
                if int(fields[2]) == pid:
                    total_rss += original_observe(int(candidate.name))['rss_bytes']
            except (FileNotFoundError, ProcessLookupError):
                pass
        result['rss_bytes'] = total_rss
        return result

    s.process_observation = group_observe
    resource.setrlimit(resource.RLIMIT_AS, (8*1024**3, 8*1024**3))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256*1024**2, 256*1024**2))
    os.nice(10)
    os.environ.update(RATTLE=c['compiler_wrapper'], CC=c['cc_wrapper'],
                      RATTLE_LIBRARY=c['library'], INTERVAL_BUILD_WORKER=str(os.getpid()))
    command = [c['bash'], c['build_script'], str(Path(config).parent/'build'), c['main']]
    started = time.monotonic()
    code, observed = s.supervised_run(command, Path(config).parent, Path(str(metrics)+'.live.json'))
    observed['scope'] = 'Sampled sum of RSS for the owned native-build process group; not a hard RSS cap. Processes that leave the group are outside this sampled total.'
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
    if observed['status'] == 'completed' and peak >= s.RSS_THRESHOLD:
        observed.update(status='completed_above_rss_threshold',stop_reason='post_exit_peak')
    s.dump(metrics, {'exit_code':code,'seconds':time.monotonic()-started,'supervision':observed,
                     'peak_single_child_rss_bytes':peak,'native_verdict':False,'link_unproved':True})
    return code if code is not None and code >= 0 and observed['status'] == 'completed' else 125


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('compiler','library','build-script','supervisor','main','proof-receipt','input-helper','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    for name in vars(a):
        if name!='out':setattr(a,name,getattr(a,name).resolve(strict=True))
    work=a.out.absolute()
    s=helper(a.supervisor)
    obs=s.system_observation(work.parent)
    if obs['host_mem_available_bytes']<4*1024**3 or obs['disk_available_bytes']<1024**3:
        raise RuntimeError('Initial resource gates not met: '+str(obs))
    work.mkdir(parents=True,exist_ok=False)
    spec=importlib.util.spec_from_file_location('native_inputs',a.input_helper)
    h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
    proof=json.loads(a.proof_receipt.read_text())
    if proof['status']!='passed':raise RuntimeError('Accepted source theorem required')
    for name in ('main.rt','ledger.rt','lib.rt'):
        source=a.main.parent/name
        if proof['input_fingerprints']['files'][str(source)]!=sha(source):
            raise RuntimeError('Native source differs from proved version')
    cc=Path(shutil.which('cc')).resolve(strict=True)
    bash=Path(shutil.which('bash')).resolve(strict=True)
    bridge=a.build_script.parent
    paths=[Path(__file__).resolve(),a.compiler,a.build_script,a.supervisor,a.input_helper,
           a.proof_receipt,a.main,a.main.parent/'ledger.rt',a.main.parent/'lib.rt',
           bridge/'linux.c',bridge/'abi.h',cc,bash]
    def fixed():
        return {'files':{str(f):sha(f) for f in paths},'library':h.tree_fingerprint(a.library),
                'bridge_source':h.tree_fingerprint(bridge/'src')}
    before=fixed()
    config={'compiler':str(a.compiler),'cc':str(cc),'bash':str(bash),
            'supervisor':str(a.supervisor),'library':str(a.library),'build_script':str(a.build_script),
            'main':str(a.main),'compiler_wrapper':str(work/'rattle'),'cc_wrapper':str(work/'cc'),
            'tool_hashes':{'compiler':sha(a.compiler),'cc':sha(cc)}}
    c=work/'config.json';c.write_text(json.dumps(config,indent=2)+'\n')
    for name,tool in [('rattle','compiler'),('cc','cc')]:
        file=work/name
        file.write_text('#!'+sys.executable+'\nimport os\nos.execv('+repr(sys.executable)+', ['+
                        repr(sys.executable)+', "-B", '+repr(str(Path(__file__).resolve()))+
                        ', "--tool", '+repr(str(c))+', '+repr(tool)+'] + __import__("sys").argv[1:])\n')
        file.chmod(0o700)
    generated={str(f):sha(f) for f in (c,work/'rattle',work/'cc')}
    receipt={'status':'running','scope':'native_cli_build_and_source_binding_only',
             'native_verdict':False,'link_unproved':True,'inputs':before,'generated':generated,
             'proof_receipt_sha256':sha(a.proof_receipt),'preflight':obs}
    s.dump(work/'receipt.json',receipt)
    try:
        m=work/'metrics.json'
        with (work/'build.log').open('w') as log:
            proc=s.launch_worker([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',str(c),str(m)],log,'rlimit-as-supervised')
            try:code=proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                s.terminate_supervised_worker(proc,Path(str(m)+'.live.json'))
                raise RuntimeError('Native build timeout')
        h.require_same('native build input bytes',before,fixed())
        for f,v in generated.items():h.require_same('generated launcher',v,sha(f))
        metrics=json.loads(m.read_text()) if m.exists() else {'missing':True}
        if code!=0 or metrics.get('supervision',{}).get('status')!='completed':
            raise RuntimeError('Native build failed: '+str(code))
        exe=work/'build/app'
        if not exe.is_file() or not exe.stat().st_size:raise RuntimeError('Missing native ledger')
        receipt.update(status='passed',executable_sha256=sha(exe),executable_size_bytes=exe.stat().st_size,
                       metrics=metrics,log_sha256=sha(work/'build.log'),inputs_unchanged_before_after=True)
        s.dump(work/'receipt.json',receipt)
        print(json.dumps({'status':'passed','executable':str(exe),'sha256':sha(exe)}))
    except BaseException as exc:
        receipt.update(status='failed',error=type(exc).__name__+': '+str(exc));s.dump(work/'receipt.json',receipt);raise


if __name__=='__main__':
    if len(sys.argv)>=4 and sys.argv[1]=='--tool':exec_tool(sys.argv[2],sys.argv[3])
    elif len(sys.argv)==4 and sys.argv[1]=='--worker':raise SystemExit(worker(sys.argv[2],sys.argv[3]))
    else:main()
