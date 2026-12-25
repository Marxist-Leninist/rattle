"""Produce, never execute, scoped original-core theorem candidates."""
import pathlib,json,sys,hashlib
p=pathlib.Path(sys.argv[1]);full=json.loads(p.read_text())
assert full['no_execution']
base=full['commands']['theorem_FULL_NOT_ADMITTED']
src=base[-1]
out=pathlib.Path(base[base.index('--output')+1]).parent
commands={}
# These are source prefixes, not yet confirmed compiler canonical names. First
# trial must enumerate the selected functions and actual reachable closure.
for name,prefix in [('slice_module','slice'),('slice_iter','slice::iter'),('slice_core','core::slice')]:
    a=base[:-1].copy()
    a[a.index('--output')+1]=str(out/('core-'+name+'-trial.unproved'))
    commands[name+'_trial']=a+['--only',prefix,'--trial',src]
    b=base[:-1].copy()
    b[b.index('--output')+1]=str(out/('core-'+name+'.theorem'))
    commands[name+'_theorem_NOT_ADMITTED']=b+['--only',prefix,src]
# No --no-callees. Never accept empty selection or rely on guessing a prefix.
print(json.dumps({'no_execution':True,'required_src_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'candidate_commands':commands,'gate':'exact canonical roots and transitive callees verified from compiler listing/trial; no broader proof or verdict, no false completion'},indent=2))
