#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Direct local proof and native replay on a previously verified pinned kit."""
import argparse, hashlib, json, os, pathlib, subprocess, time
P=pathlib.Path
SRC=P(__file__).resolve().parent
LIBS=('core','os','access','heap','global','alloc','std')
COMPILER_SHA='49a6dd26898f02f8bb9246bb3ecb547da404076d3b396b8555c92532fe9a9c2f'
KIT_SHA='90ee3b04ff4e632c81a15c1fe3c36537e562878bd1b66599a6dc03125b15a773'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def once(s,a,b):
    if s.count(a)!=1:raise ValueError('expected exactly one mutation anchor')
    return s.replace(a,b,1)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release',type=P)
    parser.add_argument('work',type=P)
    parser.add_argument('--variants',nargs='+',default=['baseline','public-field','trait-bound','borrow-only','alias-field','nominal-controls'])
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
        ok=(r.returncode==expected and all(x in t for x in required))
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
    iface=[w for c in ('core','std') for w in ('--interface',p(c,'rti'))]
    cg=[w for c in ('core','std') for w in ('--codegen-interface',p(c,'rtc'))]
    deps=[w for c in LIBS for w in ('--contracts',p(c,'contracts'))]
    libarg=['--library-crates',','.join(LIBS)]
    proof=['--antt','Lib.antt='+str(SRC/'proofs/Lib.antt')]
    ls=(SRC/'lower.rs').read_text()
    us=(SRC/'upper.rs').read_text()
    borrowed=once(us,'pub fn transfer(p: Packet<Word>) -> Packet<Word> {\n    p\n}\n\n','')
    variants={
        'baseline':(ls,us,1),
        'public-field':(once(ls,'    field: F::Field,','    pub field: F::Field,'),us,0),
        'trait-bound':(once(ls,'    type Field;','    type Field: Copy;'),us,0),
        'borrow-only':(ls,borrowed,0),
        'alias-field':((SRC/'alias_lower.rs').read_text(),us,0),
        'nominal-controls':((SRC/'nominal_lower.rs').read_text()+'\n'+(SRC/'nominal_controls.rs').read_text(),us+'\npub fn transfer_owned(p: Packet<lower::Owned>) -> Packet<lower::Owned> { p }\n',0),
    }
    for v in a.variants:
        lower,upper,expected=variants[v]
        d=work/v;d.mkdir()
        (d/'lower.rs').write_text(lower);(d/'upper.rs').write_text(upper)
        for crate in ('lower','upper'):
            src=d/(crate+'.rs');prefix=d/crate
            i=iface+(['--interface',d/'lower.rti'] if crate=='upper' else [])
            c=cg+(['--codegen-interface',d/'lower.rtc'] if crate=='upper' else [])
            dep=deps+(['--contracts',d/'lower.contracts'] if crate=='upper' else [])
            base=[compiler,'interface','--crate-name',crate,'--edition',crate+'/2021','--threads','1','--output',prefix.with_suffix('.rti'),*i,*c,'--codegen-output',prefix.with_suffix('.rtc'),src]
            run(v+'-'+crate+'-interface',base)
            run(v+'-'+crate+'-contracts',[compiler,'contracts','--crate-name',crate,'--edition',crate+'/2021','--output',prefix.with_suffix('.contracts'),*libarg,*common(),*i,*dep,'--untracked',src])
            ex=expected if crate=='upper' else 0
            run(v+'-'+crate+'-theorem',[compiler,'theorem','--crate-name',crate,'--edition',crate+'/2021','--output',prefix.with_suffix('.theorem'),*common(),*i,*dep,'--contracts',prefix.with_suffix('.contracts'),*proof,'--untracked',src],ex,('compiler bug: the proof generated for `transfer`','one has `.right` (expected)','the other has `.left`') if ex else None)
            if not ex:
                run(v+'-'+crate+'-typing',[compiler,'typing','--crate-name',crate,'--edition',crate+'/2021','--output',prefix.with_suffix('.typing'),*common(),*dep,prefix.with_suffix('.theorem')])
        # Native smoke tests use the same six values on all variants.
        if v in variants:
            exe=d/'runtime'
            runtime=SRC/'runtime.rs'
            if v=='borrow-only':
                runtime=d/'borrow_runtime.rs'
                rt=(SRC/'runtime.rs').read_text()
                rt=once(rt,'use upper::{borrowed, transfer};','use upper::borrowed;')
                rt=once(rt,'let t = transfer(p);','let t = local_move(p);')
                runtime.write_text(rt)
            if v=='nominal-controls':
                runtime=d/'nominal_runtime.rs'
                rt=(SRC/'runtime.rs').read_text()
                rt=once(rt,'    println!', '    let p = lower::make_owned(55);\n    assert_eq!(lower::consume_owned(upper::transfer_owned(p)), 55);\n    println!')
                rt=once(rt,'six boundary values, 24 equality checks passed','six boundary values, 25 equality checks passed')
                runtime.write_text(rt)
            run(v+'-native-build',[compiler,'build','--unproved','--crate-name','runtime','--output',exe,'--threads','2',
                *libarg,'--edition','lower/2021','--edition','upper/2021','--edition','runtime/2021',
                *[c+'='+str(release/'std'/(c+'.rti')) for c in LIBS],
                'lower='+str(d/'lower.rs')+',core,std',
                'upper='+str(d/'upper.rs')+',core,std,lower',
                'runtime='+str(runtime)+',core,std,lower,upper'])
            run(v+'-native-run',[exe],0,'six boundary values, 25 equality checks passed' if v=='nominal-controls' else 'six boundary values, 24 equality checks passed',10,work)
        if v=='nominal-controls':
            # This checks actual type distinctions across the crate boundary and
            # hidden representation rather than relying on the source spelling.
            for name,body,marker in (
                ('private-access','pub fn bad(p: &Packet<Word>) -> u64 { p.field.0 }','no visible field `field`'),
                ('different-format','pub fn bad(p: Packet<Word>) -> Packet<lower::Other> { p }','expected `PacketData<Other, Word>`, found `PacketData<Word, Word>`'),
                ('noncopy-reuse','pub fn bad(p: Packet<lower::Owned>) -> Packet<lower::Owned> { let q = p; lower::consume_owned(p); q }','error[moved-value]: this value may have been moved'),
            ):
                neg=d/(name+'.rs');neg.write_text(upper+'\n'+body+'\n')
                run(v+'-'+name,[compiler,'bodies','--crate-name','upper','--edition','upper/2021','--threads','1','--output',d/(name+'.rtb'),*iface,'--interface',d/'lower.rti',*cg,'--codegen-interface',d/'lower.rtc','--export-output',d/(name+'.rtg'),neg],1,marker)
            # An actual Linux verdict linking all dependencies and this demo.
            for crate in ('lower','upper','runtime'):
                src=d/(crate+'.rs') if crate!='runtime' else runtime
                pre=d/crate
                dd=() if crate=='lower' else ('lower',) if crate=='upper' else ('lower','upper')
                i=iface+[w for x in dd for w in ('--interface',d/(x+'.rti'))]
                c=cg+[w for x in dd for w in ('--codegen-interface',d/(x+'.rtc'))]
                if crate=='runtime':
                    run('verdict-runtime-interface',[compiler,'interface','--crate-name',crate,'--edition',crate+'/2021','--threads','1','--output',pre.with_suffix('.rti'),*i,*c,'--codegen-output',pre.with_suffix('.rtc'),src])
                    run('verdict-runtime-theorem',[compiler,'theorem','--crate-name',crate,'--edition',crate+'/2021','--output',pre.with_suffix('.theorem'),*common(),*i,*deps,*[w for x in dd for w in ('--contracts',d/(x+'.contracts'))],*proof,'--untracked',src])
                run('verdict-'+crate+'-bodies',[compiler,'bodies','--crate-name',crate,'--edition',crate+'/2021','--threads','1','--output',pre.with_suffix('.rtb'),*i,*c,'--export-output',pre.with_suffix('.rtg'),src])
            exe=d/'runtime.verdict'
            bodies=[w for c in LIBS for w in ('--bodies',p(c,'rtb'))]+[w for c in ('lower','upper','runtime') for w in ('--bodies',d/(c+'.rtb'))]
            run('nominal-verdict',[compiler,'verdict','--crate-name','runtime','--output',exe,*common(True),*bodies,*[p(c,'theorem') for c in LIBS],*[d/(c+'.theorem') for c in ('lower','upper','runtime')]])
            os.chmod(exe,0o755)
            run('nominal-verdict-run',[exe],0,'six boundary values, 25 equality checks passed',10,work)
        if v=='trait-bound':
            neg=d/'noncopy_format.rs'
            neg.write_text(lower+'\npub struct Owned(pub u64);\nimpl Format for Owned { type Field = Owned; }\n')
            run(v+'-noncopy-format',[compiler,'interface','--crate-name','lower','--edition','lower/2021','--threads','1','--output',d/'negative.rti',*iface,*cg,'--codegen-output',d/'negative.rtc',neg],1,'the bound of an associated type, needs an impl of `Copy`')
        if v=='alias-field':
            # The untagged alias collapses two formats with the same field type.
            neg=d/'same_field.rs'
            neg.write_text(lower+'\npub struct Other;\nimpl Format for Other { type Field = Word; }\npub fn cast(p: Packet<Word>) -> Packet<Other> { p }\n')
            run(v+'-same-field-accepted',[compiler,'bodies','--crate-name','lower','--edition','lower/2021','--threads','1','--output',d/'same_field.rtb',*iface,*cg,'--export-output',d/'same_field.rtg',neg])
    verdict=work/'nominal-controls/runtime.verdict'
    (work/'results.json').write_text(json.dumps({'steps':rows,'expected_outcomes':len(rows),'verdict_sha256':sha(verdict) if verdict.is_file() else None},indent=2)+'\n')
    print('all',len(rows),'expected outcomes met')
if __name__=='__main__':main()
