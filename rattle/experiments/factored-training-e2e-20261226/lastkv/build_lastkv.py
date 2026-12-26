#!/usr/bin/env python3
"""Qualify LastKV with the retained checked Rattle toolchain; no fallback."""
import hashlib,json,os,resource,subprocess,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent
TC=Path(os.environ.get('RATTLE_TOOLCHAIN','/opt/sg-private/rattle-verified-toolchain-20261226'))
R=str(TC/'rattle-cdylib');CORE=B/'repro/core_checked'
kind=sys.argv[1] if len(sys.argv)>1 else 'corrected'
assert kind in ['original','checked','corrected']
P=B/'original_proofs' if kind=='original' else B/('stage_corrected' if kind=='corrected' else 'stage')
SRC=B/'inputs/source/lastkv_main.rt' if kind=='original' else P/'lastkv_checked.rt'
O=B/'out'/kind;O.mkdir(parents=True,exist_ok=True)
IMAGE=B/'repro'/('cli_image' if kind=='original' else 'cli_image_'+kind)
resource.setrlimit(resource.RLIMIT_AS,(12*1024**3,12*1024**3))
common=['--crate-name','native_sass_fp32','--library-crates','core','--threads','1']
logic=['--checked-logic',str(TC/'checked_logic'),'--logic-hashes',str(TC/'verdict.hashes')]
for name,folder in json.loads((TC/'logic_profile.json').read_text())['logic']:
 logic+=['--logic',f'{name}={folder}']
logic+=['--logic',f'RattleLinuxHost={TC}/host_logic']
interface=['--interface',str(CORE/'core.rti'),'--contracts',str(CORE/'core.contracts')]
dependency_theorems=[str(CORE/'core.theorem')]
if kind!='original':
 BYTE=B/'repro/ai_kernel_bytes/build'
 interface+=['--interface',str(BYTE/'ai_kernel_bytes.rti'),'--contracts',str(BYTE/'ai_kernel_bytes.contracts')]
 dependency_theorems+=[str(BYTE/('bytes.theorem' if kind=='corrected' else 'bytes_import.theorem'))]
proofs=['--antt',f'Lib.antt={P}/Lib.antt','--antt',f'Invariants.antt={P}/Invariants.antt']
specs=[]
if kind!='original':
 for name in ['Lib','GpuFp32RoundingContracts','GpuSfuAndDotContracts','SassFullIsaV2','LastKVSm75']:
  specs+=['--spec',f'{name}.antt={P}/'+('SpecLib.antt' if name=='Lib' else name+'.antt')]
steps=[
 ('theorem',[R,'theorem',*common,*interface,*logic,*specs,*proofs,'--output',str(O/'lastkv.theorem'),str(SRC)]),
 ('typing',[R,'typing',*common,*interface,*logic,'--output',str(O/'lastkv.typing'),str(O/'lastkv.theorem')]),
 ('verdict',[R,'verdict','-O3','--no-fallback',*common,*logic,'--axiom','native_sass_fp32::getchar','--axiom','native_sass_fp32::putchar','--image',str(IMAGE),'--output',str(O/'lastkv_emitter.elf'),*dependency_theorems,str(O/'lastkv.theorem')]),
]
receipt={'kind':kind,'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),'compiler_sha256':hashlib.sha256(Path(R).read_bytes()).hexdigest(),'steps':[]}
if '--resume-verdict' in sys.argv:
 prior=json.loads((O/'build_receipt.json').read_text())
 assert prior['kind']==kind and prior['source_sha256']==receipt['source_sha256'] and prior['compiler_sha256']==receipt['compiler_sha256']
 assert [r['stage'] for r in prior['steps'][:2]]==['theorem','typing'] and all(r['returncode']==0 for r in prior['steps'][:2])
 receipt['steps']=prior['steps'][:2]
 steps=steps[2:]
for name,cmd in steps:
 t=time.monotonic();r=subprocess.run(cmd,capture_output=True,text=True)
 (O/(name+'.stdout')).write_text(r.stdout);(O/(name+'.stderr')).write_text(r.stderr)
 row={'stage':name,'command':cmd,'returncode':r.returncode,'elapsed_s':time.monotonic()-t};receipt['steps'].append(row)
 (O/'build_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps({k:v for k,v in row.items() if k!='command'}),flush=True)
 if r.returncode:
  print(r.stderr[:20000],flush=True);raise SystemExit(r.returncode)
elf=O/'lastkv_emitter.elf';elf.chmod(0o755)
hashes={}
for mode in range(5):
 r=subprocess.run([str(elf)],input=bytes([mode]),capture_output=True)
 assert r.returncode==0 and len(r.stdout)==2984,(mode,r.returncode,len(r.stdout),r.stderr[:400])
 raw=r.stdout;(O/f'mode{mode}.cubin').write_bytes(raw);hashes[str(mode)]=hashlib.sha256(raw).hexdigest()
 if mode<4:assert raw==(B/'repro/baseline'/f'mode{mode}.cubin').read_bytes(),f'Baseline {mode} changed'
expected='e7bf2d251cf4696a7b612fae096b02d8da005a4a78ef62ac9ca7947328c10150' if kind=='corrected' else 'da777ff982bf9093fd645d304b85fe163871743d2e0c435a4172500e967ce8e7'
assert hashes['4']==expected,'LastKV candidate differs from its pinned expected bytes'
for data in [b'',b'\x05',b'\xff',b'\x63']:
 r=subprocess.run([str(elf)],input=data,capture_output=True);assert r.returncode==2 and not r.stdout
receipt.update({'emitter_sha256':hashlib.sha256(elf.read_bytes()).hexdigest(),'cubin_hashes':hashes,'all_four_baseline_modes_unchanged':True,'lastkv_exact_static_candidate_match':kind!='corrected','invalid_mode_and_truncated_input_rejected':True,'no_unproved':True,'no_fallback':True,'no_ptxas':True,'inherited_foreign_axioms':['native_sass_fp32::getchar','native_sass_fp32::putchar'],'host_image_sha256':hashlib.sha256(IMAGE.read_bytes()).hexdigest(),'proof_scope':'Host encoders/layout/guards and return contracts; checked variants additionally require full sequential modeled LastKV instruction composition and out-of-bounds no-write semantics, and reuse checked exact-array instruction-byte writing. Stdio, backend/link, physical instruction latency and GPU/driver assumptions retained.','scheduling_correction':'Final FADD-to-STG stall increased from4 to15; one cubin byte differs from rejected published candidate.' if kind=='corrected' else None,'dependency_theorem_sha256':{Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in dependency_theorems}})
(O/'build_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='steps'},indent=2),flush=True)
