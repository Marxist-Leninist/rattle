#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay an original synthetic composition example against the pinned preview.

This calls the Rattle compiler directly. No package downloads, external scripts,
credentials or live services. The unpacked release's archive must already be
SHA256-verified, per README.md.
"""
import argparse, hashlib, json, os, pathlib, subprocess, time
P=pathlib.Path
SRC=P(__file__).resolve().parent
LIBS=('core','os','access','heap','global','alloc','std')
COMPILER_SHA='49a6dd26898f02f8bb9246bb3ecb547da404076d3b396b8555c92532fe9a9c2f'
KIT_SHA='90ee3b04ff4e632c81a15c1fe3c36537e562878bd1b66599a6dc03125b15a773'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def once(text,old,new):
    if text.count(old)!=1:raise ValueError('Expected precisely one mutation anchor')
    return text.replace(old,new,1)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release',type=P,help='unpacked pinned community release')
    parser.add_argument('work',type=P,help='fresh scratch output folder')
    a=parser.parse_args()
    release=a.release.resolve();work=a.work.resolve()
    compiler=release/'rattle';prebuilt=release/'prove/prebuilt';source=release/'prove/source'
    if sha(compiler)!=COMPILER_SHA or sha(release/'prove/KIT.json')!=KIT_SHA:
        raise ValueError('Compiler or proof kit identity differs')
    work.mkdir(parents=True,exist_ok=False)
    recipe=json.loads((release/'prove/recipe.json').read_text())
    src=(SRC/'example.rt').read_text()
    harness=(SRC/'runtime_harness.rt').read_text()
    proof=(SRC/'proofs/Lib.antt').resolve()
    env={'PATH':'/usr/bin:/bin','HOME':str(work)}
    results=[]
    def run(label,argv,expected=0,contains=None,timeout=180,cwd=source):
        log=work/(label+'.log')
        start=time.monotonic()
        with log.open('wb') as f:
            r=subprocess.run([str(v) for v in argv],cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
        t=log.read_text(errors='replace')
        # Direct Python invocation observes signal 4 as -4, not shell code 132.
        allowed=expected if isinstance(expected,tuple) else (expected,)
        ok=r.returncode in allowed and (contains is None or contains in t)
        row={'label':label,'rc':r.returncode,'expected':allowed,'seconds':round(time.monotonic()-start,3),'pass':ok,'log_sha256':sha(log)}
        results.append(row)
        print(json.dumps(row),flush=True)
        if not ok:
            print(t[-8000:]);raise SystemExit(1)
    def common(linux=False):
        label='//bazel:checked_linux_logic' if linux else '//bazel:checked_logic'
        orig=next(x['args'] for x in recipe if x['label']==label and x['mnemonic']=='RattleLogic')
        logic=[]
        for i,arg in enumerate(orig):
            if arg=='--logic':
                n,rel=orig[i+1].split('=',1)
                location=(source/rel).resolve()
                if not location.is_relative_to(source.resolve()):raise ValueError('Logic path outside pinned kit')
                logic+=['--logic',n+'='+str(location)]
        return ['--threads','2','--logic-hashes',release/'prove'/('linux_logic.hashes' if linux else 'logic.hashes'),
                *logic,'--checked-logic',prebuilt/('checked_linux_logic' if linux else 'checked_logic')]
    def p(c,ext):return prebuilt/'library'/c/(c+'.'+ext)
    weak=src.split('#[total]\npub fn classify_pair')[0]
    weak=once(weak,'    ensures left { result.0 ≡ first }\n','')
    weak=once(weak,'    ensures right { result.1 ≡ second }\n','')
    swap=lambda s:once(s,'    (first, second)','    (second, first)')
    variants={
        'candidate':(src,None),
        'threshold-mutant':(once(src,'if value < bound ||','if value <= bound ||'),'returns-clause-unmatched'),
        'ordered-mutant':(swap(src),'returns-clause-left'),
        'caller-mutant':(once(src,'    ordered(a, b)','    ordered(b, a)'),'returns-clause-a_below'),
        'aggregate-only-swap':(swap(weak),None),
    }
    for v,(text,goal) in variants.items():
        d=work/v;d.mkdir()
        f=d/'example.rt';f.write_text(text)
        c=d/'receipts.contracts';th=d/'receipts.theorem';ty=d/'receipts.typing'
        deps=['--interface',p('core','rti'),'--contracts',p('core','contracts')]
        run(v+'-contracts',[compiler,'contracts','--crate-name','receipts','--library-crates','core','--output',c,*common(),*deps,'--untracked',f])
        run(v+'-theorem',[compiler,'theorem','--crate-name','receipts','--output',th,*common(),*deps,'--contracts',c,'--antt','Lib.antt='+str(proof),'--untracked',f],1 if goal else 0,goal)
        if goal is None:
            run(v+'-typing',[compiler,'typing','--crate-name','receipts','--output',ty,*common(),'--contracts',p('core','contracts'),th])
        binary=d/'receipt_test';runtime=d/'runtime.rt'
        tail = '''
#[unconfined]
fn main() {
    let pair = ordered(0, 1);
    assert_eq!(pair, (1, 0));
    assert_eq!(pair.0 + pair.1, 1);
    println!("sum preserved; slots swapped");
}
''' if v=='aggregate-only-swap' else harness
        runtime.write_text(text+'\n'+tail)
        run(v+'-native-build',[compiler,'build','--unproved','--crate-name','receipt_test','--output',binary,
            '--library-crates',','.join(LIBS),*[c+'='+str(release/'std'/(c+'.rti')) for c in LIBS],
            'receipt_test='+str(runtime)+',core,std'])
        marker = 'sum preserved; slots swapped' if v=='aggregate-only-swap' else ('736 checks passed' if v=='candidate' else None)
        run(v+'-native-run',[binary],(-4,132) if goal else 0,marker,10,work)
    # End-to-end verdict for the small program, not the richer runtime harness.
    d=work/'demo';d.mkdir();f=d/'proved_demo.rt'
    f.write_text(src+'''
#[unconfined]
fn main() {
    let pair = classify_pair(50, 3, 50, 8, 50, 3);
    println!("first={} second={}", pair.0, pair.1);
}
''')
    iface=[w for c in ('core','std') for w in ('--interface',p(c,'rti'))]
    cg=[w for c in ('core','std') for w in ('--codegen-interface',p(c,'rtc'))]
    contracts=[w for c in LIBS for w in ('--contracts',p(c,'contracts'))]
    def demo(step,args):
        run('demo-'+step,[compiler,step,'--crate-name','receipt_demo',*args])
    demo('interface',['--threads','1','--output',d/'demo.rti',*iface,*cg,'--codegen-output',d/'demo.rtc',f])
    demo('bodies',['--threads','1','--output',d/'demo.rtb',*iface,*cg,'--export-output',d/'demo.rtg',f])
    demo('theorem',['--output',d/'demo.theorem',*common(),*iface,*contracts,'--antt','Lib.antt='+str(proof),'--untracked',f])
    bodies=[w for c in LIBS for w in ('--bodies',p(c,'rtb'))]+['--bodies',d/'demo.rtb']
    exe=d/'demo.verdict'
    demo('verdict',['--output',exe,*common(True),*bodies,*[p(c,'theorem') for c in LIBS],d/'demo.theorem'])
    os.chmod(exe,0o755)
    run('demo-verdict-run',[exe],0,'first=1 second=0',5,work)
    print('all',len(results),'expected outcomes met; verdict SHA256',sha(exe))
    (work/'results.json').write_text(json.dumps({'steps':results,'verdict_sha256':sha(exe)},indent=2)+'\n')
if __name__=='__main__':main()
