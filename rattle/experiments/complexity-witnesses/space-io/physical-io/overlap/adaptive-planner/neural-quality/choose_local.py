#!/usr/bin/env python3
"""Bind optimizer receipts to the existing checked local hardware profile.
No training, calibration, production mutation or automatic deployment.
"""
import argparse,importlib.util,json,pathlib as P,sys
import quality_host as Q
HARDWARE_HOST_SHA='03885adf2dfce2a5b9ab414f997fa9fe00bf3c11f586d1950cd3ee372bbb862e'
def load_adapter(path):
 p=P.Path(path).resolve()
 Q.require(Q.filehash(p)==HARDWARE_HOST_SHA,'unqualified previous hardware adapter digest')
 spec=importlib.util.spec_from_file_location('verified_hardware_profile',p)
 Q.require(spec is not None and spec.loader is not None,'cannot import hardware adapter')
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def choose_local(args):
 h=load_adapter(args.hardware_adapter)
 body=h.load_checked(args.hardware_profile,args.target,args.sign_dso,args.sweep,args.pipeline)
 # This exact profile binds the machine; its BF16 timing is NOT used for
 # optimizer scoring. Distinct optimizer receipts supply measured timing.
 hw_sha=Q.sha(Q.canon(body))
 envelope=json.loads(P.Path(args.optimizer_profile).read_text())
 receipts=json.loads(P.Path(args.receipts).read_text())
 # Receipt paths are explicitly supplied by the local operator, never taken
 # from an untrusted candidate receipt. All bytes checked against declared hashes.
 Q.require(isinstance(receipts,dict) and all(isinstance(v,list) and len(v) in (2,3) and all(isinstance(x,str) for x in v) for v in receipts.values()),'invalid receipt path mapping')
 rows,rejected=Q.load_profile(envelope,args.workload_sha,hw_sha,receipts)
 native=Q.Native(args.quality_dso,args.quality_dso_sha)
 result=Q.choose(rows,native,args.budget_bytes,args.reserve_bytes,h.mem_available(),objective=args.objective,tol=args.tolerance_micro_bpb)
 result['rejected']=rejected;result['hardware_profile_sha256']=hw_sha;result['scope']+=' Local verified hardware identity only; optimizer metrics from their separately pinned measured receipts. No deployment.'
 return result
def main():
 ap=argparse.ArgumentParser()
 for name in ('hardware-adapter','hardware-profile','target','sign-dso','sweep','optimizer-profile','receipts','workload-sha','quality-dso','quality-dso-sha'):
  ap.add_argument('--'+name,required=True)
 ap.add_argument('--pipeline')
 ap.add_argument('--budget-bytes',type=int,required=True);ap.add_argument('--reserve-bytes',type=int,required=True)
 ap.add_argument('--objective',type=int,choices=(1,2,3,4),default=1)
 ap.add_argument('--tolerance-micro-bpb',type=int,default=0)
 args=ap.parse_args()
 try:print(json.dumps(choose_local(args)))
 except (ValueError,KeyError,TypeError,OSError) as e:
  print(json.dumps({'chosen':None,'status':'refused','reason':str(e)}));sys.exit(2)
if __name__=='__main__':main()
