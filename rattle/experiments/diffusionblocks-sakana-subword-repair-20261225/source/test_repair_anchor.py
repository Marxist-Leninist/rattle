import math,json,torch
import torch.nn.functional as F
from run_subword_repair import repaired_onepass,M,V,T
torch.set_num_threads(1);M.sass_axpby=lambda x,z,a,b:x*a+z*b
class Probe(torch.nn.Module):
 def __init__(self):
  super().__init__();self.sigma_min=.05;self.sigma_max=5.;self.cb=torch.randn(V,128);self.w=torch.nn.Parameter(torch.ones(128));self.head=torch.nn.Linear(128,V)
 def encode_ctx(self,x):return x
 def denoise_from_ctx(self,h,z,sigma):self.seen=z.detach().clone();self.sigma=sigma;return z*self.w
 def coda_head(self,d):return self.head(d)
x=torch.zeros(2,T,dtype=torch.long);ya=torch.zeros_like(x);yb=torch.ones_like(x)
rows=[]
for candidate in ('highnoise','spread'):
 for step in range(4):
  t=[]
  for y in (ya,yb):
   torch.manual_seed(413);m=Probe();torch.manual_seed(525);repaired_onepass(m,x,y,step,candidate);t.append((m.seen,m.sigma))
  equal=torch.equal(t[0][0],t[1][0]);assert equal==(step%2==0);assert t[0][1]==t[1][1]
  rows.append({'candidate':candidate,'step_mod4':step,'input_z_identical_on_changed_targets':equal,'sigma':t[0][1]})
print(json.dumps({'target_value_interventions':len(rows),'target_free_anchors_identical':4,'teacher_noised_controls_changed':4,'rows':rows,'scope':'CPU exact value-flow negative controls, no theorem or GPU training claim'},indent=2))
