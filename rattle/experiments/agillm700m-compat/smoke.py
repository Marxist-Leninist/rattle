#!/usr/bin/env python3
"""Bounded public CI compatibility test of ScAGI's published 700M Rattle decoder.
Linux uses the pin-verified Rattle ELF; Mac uses the identical PyTorch model with
Python speculative control (not Rattle native). No training or weight artifact.
"""
import gc, hashlib, json, os, platform, resource, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
REPO = "ScAGI/AGILLM-3-v21-700M-Reasoning-v2"
REV = "ae1a311068e62e570520883ac6b8c6f4f85d791d"
FILES = {
 "reasoner.py":(7249,"a6fe5c8070473ad49dcdc3db4bb63a885d4f991679adec7739aefc4d62a5a8b8"),
 "speed/speedup.py":(7778,"8b340885223a532244c13a5d6557ca4361c853e8a8964d8455438d7aa790a2da"),
 "speed/spec.rt":(1984,"ccb7c450a0051a61509537339b43968883424e698d9cd4be9b31987e66bf81e0"),
 "speed/check_gate.py":(1223,"83b6b4f3f75f623e5bcc02432b7b382e997285aeab9316e3164c2c9affa2bebf"),
 "speed/build/compiler.json":(1356,"fee5e62106c44864a12319d5e8f870629b26e9fa86d9be4f53be6725bb0682eb"),
 "speed/build/plan.so":(129808,"c09afc15dca5220a0626f4da09b517c11b318d943af9b123ff81189b9e77ba7d"),
 "agillm3-v21-reasoning-merged.pt":(2548245009,"b21c0f2e9c9abd1ef888ddd729de9592d2568285050c5e64a3e2297674100c29"),
}
cases = [("Find x if 3x + 13 = 28.",1),("What is 37 plus 15?",2)]
def fetch(path,root):
 n,expected=FILES[path];dest=root/path;dest.parent.mkdir(parents=True,exist_ok=True)
 url=f"https://huggingface.co/{REPO}/resolve/{REV}/{path}"
 h=hashlib.sha256();count=0;start=time.monotonic()
 with urllib.request.urlopen(url,timeout=45) as response,dest.open("xb") as f:
  while block:=response.read(1<<20):
   count+=len(block)
   if count>n: raise RuntimeError("Source size exceeded: "+path)
   h.update(block);f.write(block)
 if count!=n or h.hexdigest()!=expected: raise RuntimeError("Pinned source mismatch: "+path)
 print("verified",path,count,h.hexdigest(),"seconds",round(time.monotonic()-start,3),flush=True)
def rss_bytes():
 n=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 return n if sys.platform=="darwin" else n*1024
def phys():
 if sys.platform=="darwin":
  return int(subprocess.check_output(["sysctl","-n","hw.memsize"],text=True))
 return os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")
class Py:
 @staticmethod
 def rt_width(a,b):return min(a,b-1) if 0<=a<=3 and 1<=b<=128 else -1
 @staticmethod
 def rt_keep(a,b):return a+b if 0<=a<=288 and 1<=b<=4 else -1
 @staticmethod
 def rt_accept(a,b,c,x,y,z):return 1 if a!=x else 2 if b!=y else 3 if c!=z else 4
class Capture:
 def __init__(self,t):self.tokenizer=t
 def __getattr__(self,k):return getattr(self.tokenizer,k)
 def decode(self,ids,*a,**kw):self.ids=list(ids);return self.tokenizer.decode(ids,*a,**kw)
def main():
 arch=platform.machine(); system=platform.system();native=system=="Linux" and arch=="x86_64"
 if not native and not(system=="Darwin" and arch=="arm64"):raise RuntimeError("Unexpected runner "+system+" "+arch)
 if phys()<6_000_000_000 or shutil.disk_usage(".").free<5_000_000_000:raise RuntimeError("Resource preflight")
 print("runner",system,arch,"physical_bytes",phys(),flush=True)
 with tempfile.TemporaryDirectory(prefix="agillm700m-ci-") as z:
  root=Path(z)
  for path in FILES:
   if not native and path in ("speed/build/plan.so","speed/build/compiler.json","speed/check_gate.py"):continue
   fetch(path,root)
  weight=root/"agillm3-v21-reasoning-merged.pt"
  (root/"SHA256SUMS").write_text(FILES[weight.name][1]+"  "+weight.name+"\n")
  sys.path.insert(0,str(root));import torch
  torch.set_num_threads(2);torch.set_num_interop_threads(1)
  from reasoner import Model as Serial
  from speed.speedup import Model as Spec,Draft,load_rattle
  if native:subprocess.run([sys.executable,str(root/"speed/check_gate.py")],check=True,timeout=30)
  t=time.perf_counter();m=Serial.from_merged.__func__(Spec,weight);m.draft=Draft(m);m.tok=Capture(m.tok)
  load_time=time.perf_counter()-t
  lib=load_rattle() if native else None
  receipt={"repo":REPO,"rev":REV,"weights_sha256":FILES[weight.name][1],"system":system,"arch":arch,"physical_bytes":phys(),"torch":torch.__version__,"threads":torch.get_num_threads(),"load_seconds":load_time,"rattle_native":native,"rows":[]}
  if system=="Darwin":receipt["cpu"]=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip()
  with torch.inference_mode():
   ids=torch.tensor([m.encode("User: Find x if 3x + 13 = 28.\nReason step by step.\nAssistant:")])
   logits=m.logits(ids,{},1);assert torch.isfinite(logits).all()
   receipt["logits_probe"]={"top5":torch.topk(logits,5).indices.tolist(),"values":[float(logits[i]) for i in (0,1,128798,128799)]}
  for q,k in cases:
   baseline=None
   for name,fn,ctrl in [("serial",Serial.answer,Py),("spec-python",Spec.answer,Py)]+([("spec-rattle",Spec.answer,lib)] if native else []):
    m.ctrl=ctrl;start=time.perf_counter();r=fn(m,q,k,32);sec=time.perf_counter()-start
    ids=list(m.tok.ids);row={"mode":name,"question":q,"k":k,"seconds":sec,"tokens":r["tokens"],"ids":ids,"id_digest":hashlib.sha256(json.dumps(ids).encode()).hexdigest(),"finish":r["finish_reason"],"stats":getattr(m,"last_stats",{}) if name!="serial" else {}}
    if baseline is None:baseline=row
    row["matches_serial"]=ids==baseline["ids"] and row["finish"]==baseline["finish"]
    receipt["rows"].append(row);print("ROW",json.dumps(row),flush=True)
  expected=receipt["rows"][0]["ids"][:8]
  del m;gc.collect()
  t=time.perf_counter();m=Serial.from_merged(weight);m.tok=Capture(m.tok);receipt["reload_seconds"]=time.perf_counter()-t
  r=m.answer(cases[0][0],cases[0][1],8);receipt["reload_exact"]=list(m.tok.ids)==expected
  receipt["peak_rss_bytes"]=rss_bytes()
  receipt["all_same_backend_parity"]=all(x["matches_serial"] for x in receipt["rows"])
  receipt["drafted_total"]=sum(x["stats"].get("drafted",0) for x in receipt["rows"] if x["mode"]!="serial")
  print("AGILLM700M_RECEIPT "+json.dumps(receipt,sort_keys=True),flush=True)
  assert receipt["reload_exact"] and receipt["all_same_backend_parity"],"Actual model parity/reload mismatch"
  assert receipt["drafted_total"]>0,"No real speculative proposal observed"
if __name__=="__main__":main()
