#!/usr/bin/env python3
"""Theorem-negative controls for the new native SwiGLU instruction sequence."""
import concurrent.futures, hashlib, json, os, subprocess, tempfile, time
from pathlib import Path
B=Path(__file__).resolve().parent
receipt=json.loads((B/'out/build_receipt.json').read_text())
command=next(r['command'] for r in receipt['steps'] if r['stage']=='theorem')
src=B/'rattle_gpu_swiglu.rt'
original=src.read_text()
mutants=[
 ('ex2_to_log2','imm_word(0x7308, 0, 0, 0),       top_word(0x03fe24, 0x0000000800)','imm_word(0x7308, 0, 0, 0),       top_word(0x03fe24, 0x0000000c00)'),
 ('reciprocal_to_rsqrt','imm_word(0x7308, 9, 0, 0),       top_word(0x03fe22, 0x0000001000)','imm_word(0x7308, 9, 0, 0),       top_word(0x03fe22, 0x0000001400)'),
 ('gate_operand_to_x','imm_word(0x7220, 8, 2, 4),       top_word(0x008fc8, 0x0000400000)','imm_word(0x7220, 8, 2, 2),       top_word(0x008fc8, 0x0000400000)'),
]
def run(item):
    name,old,new=item
    assert original.count(old)==1,(name,original.count(old))
    folder=Path(tempfile.mkdtemp(prefix=name+'-',dir=B/'mutants'))
    changed=folder/'mutant.rt';changed.write_text(original.replace(old,new))
    out=folder/'mutant.theorem'
    cmd=[str(changed) if x==str(src) else str(out) if x==str(B/'build/swiglu.theorem') else x for x in command]
    started=time.monotonic()
    p=subprocess.run(cmd,capture_output=True,text=True)
    (folder/'stderr.txt').write_text(p.stderr);(folder/'stdout.txt').write_text(p.stdout)
    ok=p.returncode!=0 and not out.exists()
    first=next((line for line in p.stderr.splitlines() if 'error:' in line),'')
    result={'name':name,'returncode':p.returncode,'theorem_emitted':out.exists(),'rejected':ok,
      'elapsed_s':time.monotonic()-started,'first_error':first,'source_sha256':hashlib.sha256(changed.read_bytes()).hexdigest(),
      'stderr_path':str(folder/'stderr.txt')}
    print(json.dumps(result),flush=True)
    return result
(B/'mutants').mkdir(exist_ok=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:results=list(ex.map(run,mutants))
summary={'all_rejected':all(r['rejected'] for r in results),'count':len(results),'mutants':results}
(B/'out/proof_mutants.json').write_text(json.dumps(summary,indent=2))
assert summary['all_rejected']
