#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated slice-interface replay on a local, previously verified Rattle kit."""
import argparse, hashlib, json, os, pathlib, subprocess, time
P=pathlib.Path
SRC=P(__file__).resolve().parent
LIBS=('core','os','access','heap','global','alloc','std')
COMPILER_SHA='49a6dd26898f02f8bb9246bb3ecb547da404076d3b396b8555c92532fe9a9c2f'
KIT_SHA='90ee3b04ff4e632c81a15c1fe3c36537e562878bd1b66599a6dc03125b15a773'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release',type=P)
    parser.add_argument('work',type=P)
    a=parser.parse_args()
    release=a.release.resolve();work=a.work.resolve()
    compiler=release/'rattle';prebuilt=release/'prove/prebuilt';source=release/'prove/source'
    if sha(compiler)!=COMPILER_SHA or sha(release/'prove/KIT.json')!=KIT_SHA:raise ValueError('Pinned compiler/kit mismatch')
    work.mkdir(parents=True,exist_ok=False)
    recipe=json.loads((release/'prove/recipe.json').read_text())
    env={'PATH':'/usr/bin:/bin','HOME':str(work)}
    rows=[]
    def run(label,args,expected=0,contains=None,timeout=180,cwd=source):
        log=work/(label+'.log');start=time.monotonic()
        with log.open('wb') as f:
            r=subprocess.run([str(x) for x in args],cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
        t=log.read_text(errors='replace')
        required=() if contains is None else (contains,) if isinstance(contains,str) else tuple(contains)
        ok=r.returncode==expected and all(x in t for x in required)
        row={'label':label,'rc':r.returncode,'expected':expected,'required_text':contains,'seconds':round(time.monotonic()-start,3),'pass':ok,'log_sha256':sha(log)}
        rows.append(row);print(json.dumps(row),flush=True)
        if not ok: print(t[-10000:]);raise SystemExit(1)
    def common(linux=False):
        label='//bazel:checked_linux_logic' if linux else '//bazel:checked_logic'
        orig=next(x['args'] for x in recipe if x['label']==label and x['mnemonic']=='RattleLogic')
        logic=[]
        for i,v in enumerate(orig):
            if v=='--logic':
                n,rel=orig[i+1].split('=',1);loc=(source/rel).resolve()
                if not loc.is_relative_to(source.resolve()):raise ValueError('outside pinned kit')
                logic+=['--logic',n+'='+str(loc)]
        return ['--threads','2','--logic-hashes',release/'prove'/('linux_logic.hashes' if linux else 'logic.hashes'),*logic,'--checked-logic',prebuilt/('checked_linux_logic' if linux else 'checked_logic')]
    def p(c,ext):return prebuilt/'library'/c/(c+'.'+ext)
    def interfaces(names):return [x for c in names for x in ('--interface',p(c,'rti'))]
    def codegen(names):return [x for c in names for x in ('--codegen-interface',p(c,'rtc'))]
    iface=interfaces(('core','std'));cg=codegen(('core','std'))
    deps=[w for c in LIBS for w in ('--contracts',p(c,'contracts'))]
    libarg=['--library-crates',','.join(LIBS)]
    proof=['--antt','Lib.antt='+str(SRC/'proofs/Lib.antt')]
    # Same compiler, same crate, only the dependency artefacts differ.
    for filename in ('scalar.rs','sliceref.rs','sliceref.rt'):
        crate=filename.split('.')[0];suffix=filename.split('.')[1]
        ed=['--edition',crate+'/2021'] if suffix=='rs' else []
        for label,i,c,expected,contains in (
            ('bare',[],[],0 if crate=='scalar' else 1,None if crate=='scalar' else 'this needs the lang item `ref_slice`'),
            ('std-only',interfaces(('std',)),codegen(('std',)),1,"built against a `core` that this crate isn't given"),
            ('core',interfaces(('core',)),codegen(('core',)),0,None),
            ('core-std',iface,cg,0,None),
            ('codegen-only',[],cg,1,'this step needs a `--codegen-interface` for each `--interface`'),
        ):
            out=work/(crate+'-'+suffix+'-'+label)
            run(out.name,[compiler,'interface','--crate-name',crate,*ed,'--threads','1','--output',out.with_suffix('.rti'),*i,*c,'--codegen-output',out.with_suffix('.rtc'),SRC/filename],expected,contains)
            if expected==0 and not all(out.with_suffix(x).is_file() and out.with_suffix(x).stat().st_size>0 for x in ('.rti','.rtc')):raise ValueError('missing output')
    # Proof of the contracted Rattle dialect case, and downstream Rust-dialect caller.
    leaf=work/'sliceref';runtime=work/'runtime';src=SRC/'sliceref.rt';rs=SRC/'runtime.rs'
    for crate,pre,src,extra,extra_c,extra_dep,ed in (
        ('sliceref',leaf,src,[],[],[],[]),
        ('runtime',runtime,rs,['--interface',leaf.with_suffix('.rti')],['--codegen-interface',leaf.with_suffix('.rtc')],['--contracts',leaf.with_suffix('.contracts')],['--edition','runtime/2021']),
    ):
        run(crate+'-interface',[compiler,'interface','--crate-name',crate,*ed,'--threads','1','--output',pre.with_suffix('.rti'),*iface,*extra,*cg,*extra_c,'--codegen-output',pre.with_suffix('.rtc'),src])
        run(crate+'-contracts',[compiler,'contracts','--crate-name',crate,*ed,'--output',pre.with_suffix('.contracts'),*libarg,*common(),*iface,*extra,*deps,*extra_dep,'--untracked',src])
        run(crate+'-theorem',[compiler,'theorem','--crate-name',crate,*ed,'--output',pre.with_suffix('.theorem'),*common(),*iface,*extra,*deps,*extra_dep,'--contracts',pre.with_suffix('.contracts'),*proof,'--untracked',src])
        run(crate+'-typing',[compiler,'typing','--crate-name',crate,*ed,'--output',pre.with_suffix('.typing'),*common(),*deps,*extra_dep,pre.with_suffix('.theorem')])
        run(crate+'-bodies',[compiler,'bodies','--crate-name',crate,*ed,'--threads','1','--output',pre.with_suffix('.rtb'),*iface,*extra,*cg,*extra_c,'--export-output',pre.with_suffix('.rtg'),src])
    # Keep the contract, change only its implementation. Require a named proof failure.
    bad=work/'wrong-count.rt'
    original=(SRC/'sliceref.rt').read_text()
    if original.count('    xs.len()')!=1:raise ValueError('mutation anchor changed')
    bad.write_text(original.replace('    xs.len()', '    0', 1))
    run('negative-count-contracts',[compiler,'contracts','--crate-name','sliceref','--output',work/'wrong.contracts',*libarg,*common(),*iface,*deps,'--untracked',bad])
    run('negative-count-theorem',[compiler,'theorem','--crate-name','sliceref','--output',work/'wrong.theorem',*common(),*iface,*deps,'--contracts',work/'wrong.contracts',*proof,'--untracked',bad],1,("error: `count` has goals that its tactic doesn't prove",'goal returns','result ≡ length xs.now','result = 0'))
    if (work/'wrong.theorem').exists():raise ValueError('unexpected mutant theorem')
    verdict=work/'runtime.verdict'
    bodies=[w for c in LIBS for w in ('--bodies',p(c,'rtb'))]+[w for pre in (leaf,runtime) for w in ('--bodies',pre.with_suffix('.rtb'))]
    run('linux-verdict',[compiler,'verdict','--crate-name','runtime','--output',verdict,*common(True),*bodies,*[p(c,'theorem') for c in LIBS],leaf.with_suffix('.theorem'),runtime.with_suffix('.theorem')])
    os.chmod(verdict,0o755)
    run('linux-verdict-run',[verdict],0,'38 slices, 76 equality checks passed',10,work)
    (work/'results.json').write_text(json.dumps({'steps':rows,'expected_outcomes':len(rows),'verdict_sha256':sha(verdict)},indent=2)+'\n')
    print('all',len(rows),'expected outcomes met')
if __name__=='__main__':main()
