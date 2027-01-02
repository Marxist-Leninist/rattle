#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated bit-packing proof replay on a local, previously verified Rattle kit."""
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

    src=SRC/'bitpack.rt';leaf=work/'bitpack';crate='bitpack'
    def contract(label,src,out,cr='bitpack',ed=(),extra=(),extra_dep=()):
        run(label,[compiler,'contracts','--crate-name',cr,*ed,'--output',out,*libarg,*common(),*iface,*extra,*deps,*extra_dep,'--untracked',src])
    def theorem(label,src,con,out,lib,expected=0,contains=None,cr='bitpack',ed=(),extra=(),extra_dep=()):
        run(label,[compiler,'theorem','--crate-name',cr,*ed,'--output',out,*common(),*iface,*extra,*deps,*extra_dep,'--contracts',con,'--antt','Lib.antt='+str(lib),'--untracked',src],expected,contains)
    def interface(label,src,pre,cr='bitpack',ed=(),extra=(),extra_c=()):
        run(label,[compiler,'interface','--crate-name',cr,*ed,'--threads','1','--output',pre.with_suffix('.rti'),*iface,*extra,*cg,*extra_c,'--codegen-output',pre.with_suffix('.rtc'),src])
    def typing(label,pre,cr='bitpack',ed=(),extra_dep=()):
        run(label,[compiler,'typing','--crate-name',cr,*ed,'--output',pre.with_suffix('.typing'),*common(),*deps,*extra_dep,pre.with_suffix('.theorem')])
    def bodies(label,src,pre,cr='bitpack',ed=(),extra=(),extra_c=()):
        run(label,[compiler,'bodies','--crate-name',cr,*ed,'--threads','1','--output',pre.with_suffix('.rtb'),*iface,*extra,*cg,*extra_c,'--export-output',pre.with_suffix('.rtg'),src])
    default=SRC/'proofs/Default.antt';improved=SRC/'proofs/Lib.antt'
    interface('interface',src,leaf)
    contract('contracts',src,leaf.with_suffix('.contracts'))
    theorem('baseline',src,leaf.with_suffix('.contracts'),work/'baseline.theorem',default,1,("error: `join` has goals that its tactic doesn't prove",'goal returns-clause-small'))
    theorem('improved',src,leaf.with_suffix('.contracts'),leaf.with_suffix('.theorem'),improved)
    typing('typing',leaf)
    bodies('bodies',src,leaf)
    # Prove the arithmetic alternative with the original tactic.
    arithmetic=work/'arithmetic.rt'
    arithmetic.write_text('pub fn join_arithmetic'+src.read_text().split('pub fn join_arithmetic',1)[1].split('pub fn join_u64',1)[0])
    contract('arithmetic-contracts',arithmetic,work/'arithmetic.contracts')
    theorem('arithmetic-default',arithmetic,work/'arithmetic.contracts',work/'arithmetic.theorem',default)
    # False contracts must not become provable with the new local rules.
    for label,old,new in (
       ('shift-nine','low as usize | (high as usize) << 8','low as usize | (high as usize) << 9'),
       ('off-by-one','ensures small { result < 65536 }','ensures small { result < 65535 }'),
       ('word-bound','ensures small { result < 4294967296 }','ensures small { result < 2147483648 }'),
    ):
        text=src.read_text()
        if old not in text: raise ValueError('mutation anchor not found')
        bad=work/(label+'.rt');bad.write_text(text.replace(old,new,1))
        con=work/(label+'.contracts');out=work/(label+'.theorem')
        contract(label+'-contracts',bad,con)
        theorem(label+'-theorem',bad,con,out,improved,1,("error: `"+('join_words' if label=='word-bound' else 'join')+"` has goals that its tactic doesn't prove",'goal returns-clause-small'))
        if out.exists():raise ValueError('mutant theorem exists')
    # Use the full Linux verdict, not merely a --unproved binary.
    r=work/'runtime';rs=SRC/'runtime.rs';ed=['--edition','runtime/2021']
    ext=['--interface',leaf.with_suffix('.rti')];extc=['--codegen-interface',leaf.with_suffix('.rtc')];extd=['--contracts',leaf.with_suffix('.contracts')]
    interface('runtime-interface',rs,r,'runtime',ed,ext,extc)
    contract('runtime-contracts',rs,r.with_suffix('.contracts'),'runtime',ed,ext,extd)
    theorem('runtime-theorem',rs,r.with_suffix('.contracts'),r.with_suffix('.theorem'),default,cr='runtime',ed=ed,extra=ext,extra_dep=extd)
    typing('runtime-typing',r,'runtime',ed,extd)
    bodies('runtime-bodies',rs,r,'runtime',ed,ext,extc)
    verdict=work/'runtime.verdict'
    linked=[w for c in LIBS for w in ('--bodies',p(c,'rtb'))]+[w for pre in (leaf,r) for w in ('--bodies',pre.with_suffix('.rtb'))]
    run('linux-verdict',[compiler,'verdict','--crate-name','runtime','--output',verdict,*common(True),*linked,*[p(c,'theorem') for c in LIBS],leaf.with_suffix('.theorem'),r.with_suffix('.theorem')])
    os.chmod(verdict,0o755)
    run('linux-verdict-run',[verdict],0,'65536 byte pairs, 144 word pairs, 262288 equality checks passed',10,work)
    (work/'results.json').write_text(json.dumps({'steps':rows,'expected_outcomes':len(rows),'verdict_sha256':sha(verdict)},indent=2)+'\n')
    print('all',len(rows),'expected outcomes met',flush=True)
if __name__=='__main__':main()
