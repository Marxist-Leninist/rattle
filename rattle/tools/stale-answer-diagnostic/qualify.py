#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the exact issue-1801 replay plus independent finite native checks."""
import argparse, hashlib, json, pathlib, subprocess, sys
from diagnose import Kit, LIBS, sha, answer_location, goal_visible, classify
P=pathlib.Path
SRC=P(__file__).resolve().parent
ANSWER='next_small-returns-clause-advance'
GOAL='returns-clause-advance'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('release',type=P);p.add_argument('work',type=P);a=p.parse_args()
    kit=Kit(a.release);work=a.work.resolve();work.mkdir(parents=True,exist_ok=False)
    originals={str(i.relative_to(SRC)):sha(i) for i in sorted(SRC.rglob('*')) if i.is_file() and '__pycache__' not in i.parts}
    proof=SRC/'proofs'; badproof=work/'Bad.antt';badproof.write_text('this is not valid AnTT\n')
    badsrc=work/'Malformed.rt';badsrc.write_text('fn incomplete(\n')
    cases=[
       ('original','example.rt','Lib.antt','Default.antt',GOAL,0,'primary_passed',False),
       ('rename','renamed.rt','Lib.antt','Default.antt',GOAL,1,'alternate_proved_primary_still_failed',True),
       ('wrong','wrong.rt','Lib.antt','Default.antt',GOAL,1,'alternate_reports_selected_open_goal_primary_still_failed',True),
       ('revised-hand','renamed.rt','Revised.antt','Default.antt',GOAL,0,'primary_passed',False),
       ('wrong-goal','wrong.rt','Lib.antt','Default.antt','returns-clause-not-this',1,'alternate_inconclusive_primary_still_failed',True),
       ('alternate-malformed','renamed.rt','Lib.antt',badproof,GOAL,1,'alternate_inconclusive_primary_still_failed',True),
       ('primary-malformed',badsrc,'Lib.antt','Default.antt',GOAL,1,'primary_failed_elsewhere_or_infrastructure',False),
    ]
    rows=[]
    for name,source,primary,alternate,goal,expected_rc,expected,ran in cases:
        d=work/name
        command=[sys.executable,SRC/'diagnose.py',kit.release,d,SRC/source,proof/primary,proof/alternate,
                 '--crate','stale','--answer',ANSWER,'--goal',goal,'--function','next_small']
        r=subprocess.run([str(x) for x in command],capture_output=True,text=True,timeout=180)
        (work/(name+'.stdout')).write_text(r.stdout);(work/(name+'.stderr')).write_text(r.stderr)
        assert r.returncode==expected_rc,(name,r.returncode,r.stderr,r.stdout)
        q=json.loads((d/'diagnosis.json').read_text())
        assert q['classification']==expected and (q['alternate'] is not None)==ran,(name,q)
        assert q['primary_passed']==(expected_rc==0)
        if ran:
            assert q['alternate']['source_sha256']==q['primary']['source_sha256']
            assert q['primary']['theorem']['rc']==1
            assert not (d/'primary/out.theorem').is_file()
            primary_text=(d/'primary/theorem.log').read_text()
            assert 'has no field `old`' in primary_text
            assert not goal_visible(primary_text,GOAL,'next_small')
        if name=='wrong':
            t=(d/'alternate/theorem.log').read_text()
            assert 'the goal does not follow' in t and 'known.revised.result` = `2`' in t
        rows.append({'name':name,'rc':r.returncode,'classification':q['classification'],
                     'alternate_executed':ran,'receipt_sha256':sha(d/'diagnosis.json')})
        print(name,expected,flush=True)
    # Test conservative classification: exact named source location and goal;
    # never treat a quoted hint, unrelated answer or neighboring goal as a match.
    exact=work/'hypothetical/Lib.antt'
    loc=f' --> {exact}:8:4\n  |\n8 | {ANSWER} known = known.old.is\n'
    assert answer_location(loc,exact,ANSWER)
    assert not answer_location('hint: '+ANSWER,exact,ANSWER)
    assert not answer_location(loc.replace(ANSWER,ANSWER+'-other'),exact,ANSWER)
    assert not answer_location(loc.replace(str(exact),str(exact)+'-other'),exact,ANSWER)
    assert not answer_location(loc.replace('8 |','9 |'),exact,ANSWER)
    header="error: `next_small` has goals that its tactic doesn't prove\n"
    assert goal_visible(header+f'    goal {GOAL}, line 8 : x','returns-clause-advance','next_small')
    assert not goal_visible(header+f'    goal {GOAL}-other, line 8 : x',GOAL,'next_small')
    assert not goal_visible(header+f' hint: goal {GOAL}, line 8 : x',GOAL,'next_small')
    assert not goal_visible(header.replace('next_small','other')+f'    goal {GOAL}, line 8 : x',GOAL,'next_small')
    assert not goal_visible(header+"error: `other` has goals that its tactic doesn't prove\n"+f'    goal {GOAL}, line 8 : x',GOAL,'next_small')
    prim={'passed':False,'theorem':{'rc':None}}
    assert classify(prim,None,loc,'',exact,ANSWER,GOAL,'next_small')=='primary_failed_elsewhere_or_infrastructure'
    # Native is a separate explicitly unproved check of the arithmetic.
    native=[]
    for variant,expected in [('example','checked=100 mismatches=0 first=1'),('renamed','checked=100 mismatches=0 first=1'),('wrong','checked=100 mismatches=100 first=2')]:
        d=work/('native-'+variant);d.mkdir()
        executable=d/'runtime'
        build=kit.run([kit.compiler,'build','--unproved','--crate-name','runtime','--output',executable,
            '--threads','2','--library-crates',','.join(LIBS),
            *[c+'='+str(kit.release/'std'/(c+'.rti')) for c in LIBS],
            'stale='+str(SRC/(variant+'.rt'))+',core,std',
            'runtime='+str(SRC/'runtime.rt')+',core,std,stale'],d/'build.log',d,120)
        assert build['rc']==0,(variant,(d/'build.log').read_text())
        run=kit.run([executable],d/'run.log',d,10)
        assert run['rc']==0 and (d/'run.log').read_text().strip()==expected,(variant,(d/'run.log').read_text())
        native.append({'variant':variant,'result':expected,'binary_sha256':sha(executable),'build':build,'run':run})
        print(variant,expected,flush=True)
    for rel,h in originals.items():
        assert sha(SRC/rel)==h,rel
    receipt={'original_source_hashes':originals,'cases':rows,'classifier_checks':11,'native':native,
             'notes':'Theorem+typing for standalone crate only; native binaries explicitly unproved; no compiler patch.'}
    (work/'results.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('7 real diagnostic CLI cases, 11 classifier checks, 300 native comparisons; sources unchanged.')

if __name__=='__main__':main()
