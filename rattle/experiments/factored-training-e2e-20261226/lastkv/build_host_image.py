#!/usr/bin/env python3
"""Regenerate the host import image for LastKV and the checked byte dependency.

Object files here describe imports; the final verdict recompiles checked MIR.
The host linker/libc and inherited stdio contracts remain explicit assumptions.
"""
import hashlib,json,os,resource,subprocess,time,sys
from pathlib import Path
B=Path(__file__).resolve().parent
TC=Path(os.environ.get('RATTLE_TOOLCHAIN','/opt/sg-private/rattle-verified-toolchain-20261226'))
R=str(TC/'rattle-cdylib');C=B/'repro/core_checked';D=B/'repro/ai_kernel_bytes/build'
kind=sys.argv[1] if len(sys.argv)>1 else 'corrected';assert kind in ['checked','corrected']
P=B/('stage_corrected' if kind=='corrected' else 'stage');SRC=P/'lastkv_checked.rt'
O=B/'out'/kind;O.mkdir(parents=True,exist_ok=True)
resource.setrlimit(resource.RLIMIT_AS,(12*1024**3,12*1024**3))
common=['--crate-name','native_sass_fp32','--library-crates','core','--threads','1']
steps=[
 ('host-bodies',[R,'bodies',*common,'--interface',str(C/'core.rti'),'--codegen-interface',str(C/'core.rtc'),'--interface',str(D/'ai_kernel_bytes.rti'),'--codegen-interface',str(D/'ai_kernel_bytes.rtc'),'--output',str(O/'lastkv.rtb'),str(SRC)]),
 ('host-core-export',[R,'export','--crate-name','core','--library-crates','core','--output',str(C/'core.rte'),str(C/'core.rtb')]),
 ('host-object',[R,'object','-O3','--no-fallback',*common,'--output',str(O/'lastkv.rto'),str(O/'lastkv.rtb'),str(C/'core.rte'),str(D/'ai_kernel_bytes.rte')]),
 ('host-imports',[R,'imports',*common,'--output',str(O/'imports.o'),str(C/'core.rto'),str(D/'bytes.rto'),str(O/'lastkv.rto')]),
 ('host-image',['cc',str(O/'imports.o'),'-pthread','-o',str(B/'repro'/('cli_image_'+kind))]),
]
receipt={'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),'steps':[]}
for name,cmd in steps:
 t=time.monotonic();p=subprocess.run(cmd,capture_output=True,text=True)
 (O/(name+'.stdout')).write_text(p.stdout);(O/(name+'.stderr')).write_text(p.stderr)
 row={'stage':name,'command':cmd,'returncode':p.returncode,'elapsed_s':time.monotonic()-t};receipt['steps'].append(row)
 (O/'host_image_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps({k:v for k,v in row.items() if k!='command'}),flush=True)
 if p.returncode:print(p.stderr[:5000],flush=True);raise SystemExit(p.returncode)
receipt['host_image_sha256']=hashlib.sha256((B/'repro'/('cli_image_'+kind)).read_bytes()).hexdigest()
(O/'host_image_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
