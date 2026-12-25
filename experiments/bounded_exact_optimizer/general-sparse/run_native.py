import parser as P,verify_native as V,struct,time,subprocess,pathlib,json,statistics,hashlib,sys,copy,random
from scipy.optimize import milp,Bounds,LinearConstraint
from fractions import Fraction as F
import numpy as np
D=pathlib.Path('.');FIX=json.loads((D/'FIXTURES.json').read_text())
class Native:
 def __init__(self):self.p=subprocess.Popen(['./native/general-opt'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 def run(self,b):
  self.p.stdin.write(struct.pack('<I',len(b))+b);self.p.stdin.flush();h=self.p.stdout.read(4)
  assert len(h)==4;ln=struct.unpack('<I',h)[0];assert 1<=ln<=3000000;v=self.p.stdout.read(ln);assert len(v)==ln;return v
 def close(self):
  self.p.stdin.close();assert self.p.wait(timeout=20)==0
def problem(m):
 b=Bounds(*np.array(m['bounds'],dtype=float).T)
 c=-np.array(m['c'],dtype=float);cons=LinearConstraint(np.array(m['A'],dtype=float),-np.inf,np.array(m['b'],dtype=float)) if m['A'] else None
 return c,np.array(m['integer'],dtype=int),b,cons
def solve_highs(p):
 c,i,b,co=p;t=time.monotonic();r=milp(c,integrality=i,bounds=b,constraints=co,options={'time_limit':5,'mip_rel_gap':0});dt=time.monotonic()-t
 assert r.status in (0,2),r.message
 return (None if r.status==2 else -r.fun),dt
def native_call(s,m,budget):
 q=P.pack(m,budget);t=time.monotonic();raw=s.run(q);mid=time.monotonic();r=V.checked(m,raw,budget);end=time.monotonic()
 return raw,r,mid-t,end-mid,end-t
def verify_truth(r,truth):
 if truth is None:assert r['lower'] is None and r['status'] in ('unknown','infeasible_certified')
 else:
  assert r['upper'] is not None and float(r['upper'])>=truth-1e-8
  if r['lower'] is not None:assert float(r['lower'])<=truth+1e-8
  if r['status']=='optimal_certified':assert abs(float(r['lower'])-truth)<1e-8
def main():
 phase=sys.argv[1] if len(sys.argv)>1 else 'pilot'
 rows=FIX[:28] if phase=='pilot' else FIX[28:]
 s=Native();out=[];neg=0;malformed=0
 for j,f in enumerate(rows):
  m=f['model'];p=problem(m);truth,h=solve_highs(p);rlist=[]
  for budget in (0,1,300):
   raw,r,sol,ver,total=native_call(s,m,budget);verify_truth(r,truth)
   # Intentionally forged status, upper rational, truncated coverage and expanded count.
   for off,fmt,value in [(1,'<B',3 if raw[1]!=3 else 2),(4,'<Q',r['expanded']+1),(44,'<q',int.from_bytes(raw[44:52],'little',signed=True)+1000)]:
    b=bytearray(raw);struct.pack_into(fmt,b,off,value)
    try:V.checked(m,b,budget);raise RuntimeError("forged field accepted")
    except V.Rejected:neg+=1
   try:V.checked(m,raw[:-1],budget);raise RuntimeError("truncated tree accepted")
   except V.Rejected:neg+=1
   rlist.append(dict(budget=budget,solve_s=sol,verify_s=ver,total_s=total,**r))
  out.append(dict(family=f['family'],truth_float=truth,highs_s=h,results=rlist))
  print(f['family'],rlist[-1]['status'],rlist[-1]['lower'],rlist[-1]['bases'],rlist[-1]['total_s'],flush=True)
  if j<12 and phase=='pilot':
   # Keep complete named certificates as hex for standalone replay.
   D.joinpath(f"cert-{f['family']}.hex").write_text(raw.hex()+'\n')
 # Strict malformed frame admission.
 b=P.pack(rows[0]['model'],1)
 cases=[b'\x00',bytes([6])+b[1:],b[:3],b+b'\x00',b[:4]+bytes([17])+b[5:],b[:4]+b'\x00\x01\x00\x00'+b[8:]]
 for x in cases:assert s.run(x)==b'\x01';malformed+=1
 s.close()
 complete=[v for v in out if v['results'][-1]['status'] in ('optimal_certified','infeasible_certified')]
 summary=dict(phase=phase,cases=len(out),certified=len(complete),negative_controls=neg,malformed_frames=malformed,results=out,executable_sha256=hashlib.sha256(D.joinpath('native/general-opt').read_bytes()).hexdigest())
 D.joinpath(f'{phase.upper()}_RESULTS.json').write_text(json.dumps(summary,default=str,indent=2));print(dict(phase=phase,cases=len(out),certified=len(complete),negative_controls=neg,malformed=malformed),flush=True)
if __name__=='__main__':main()
