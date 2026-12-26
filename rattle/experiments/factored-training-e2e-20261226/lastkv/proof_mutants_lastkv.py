#!/usr/bin/env python3
"""Theorem-negative controls for the new LastKV word-list semantic interface."""
import hashlib,json,resource,subprocess,tempfile,time,sys
from pathlib import Path
B=Path(__file__).resolve().parent;kind=sys.argv[1] if len(sys.argv)>1 else 'corrected';assert kind in ['checked','corrected']
O=B/'out'/kind;S=B/('stage_corrected' if kind=='corrected' else 'stage')/'lastkv_checked.rt'
resource.setrlimit(resource.RLIMIT_AS,(12*1024**3,12*1024**3))
receipt=json.loads((O/'build_receipt.json').read_text());cmd=next(x['command'] for x in receipt['steps'] if x['stage']=='theorem')
src=S.read_text();root=B/('proof_mutants_'+kind);root.mkdir(exist_ok=True)
cases=[('fadd_to_fmul','fadd_neg_word(0x7221, 9, 9, 4, 0)','fadd_neg_word(0x7220, 9, 9, 4, 0)'),('second_scale_uses_a','const_word(0x7a20, 4, 4, 0x17c)','const_word(0x7a20, 4, 4, 0x178)'),('addition_repeats_first','fadd_neg_word(0x7221, 9, 9, 4, 0)','fadd_neg_word(0x7221, 9, 9, 9, 0)')]
if kind=='corrected':cases.append(('reverts_physical_stall_guard','top_word(0x000fde, 0x0000000000)','top_word(0x000fc8, 0x0000000000)'))
rows=[]
for name,old,new in cases:
 assert src.count(old)==1,(name,src.count(old))
 p=Path(tempfile.mkdtemp(prefix=name+'-',dir=root));f=p/'mutant.rt';f.write_text(src.replace(old,new));theorem=p/'mutant.theorem'
 args=[str(f) if v==str(S) else str(theorem) if v==str(O/'lastkv.theorem') else v for v in cmd]
 t=time.monotonic();r=subprocess.run(args,capture_output=True,text=True)
 (p/'stderr.txt').write_text(r.stderr);(p/'stdout.txt').write_text(r.stdout)
 row={'name':name,'returncode':r.returncode,'theorem_emitted':theorem.exists(),'rejected':r.returncode!=0 and not theorem.exists(),'elapsed_s':time.monotonic()-t,'mutant_source_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'stderr_path':str(p/'stderr.txt'),'first_error':next((v for v in r.stderr.splitlines() if 'error:' in v),'')}
 rows.append(row);print(json.dumps(row),flush=True)
 summary={'all_rejected':all(v['rejected'] for v in rows),'count':len(rows),'mutants':rows}
 (O/'proof_mutants.json').write_text(json.dumps(summary,indent=2)+'\n')
assert summary['all_rejected'] and summary['count']==len(cases)
