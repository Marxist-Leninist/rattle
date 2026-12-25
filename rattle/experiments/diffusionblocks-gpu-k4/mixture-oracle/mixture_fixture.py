"""Independent lightweight exact rational mixture and Jensen counterexample.
No native code, GPU, framework or target-dependent inference.
"""
from fractions import Fraction as Q
import math,random,json,pathlib,argparse
def go():
 # Two independent draws: predictive mixture differs from averaging their NLL.
 p=(Q(9,10),Q(1,10));avg=sum(p,Q(0))/len(p)
 pred=-math.log2(float(avg));mean=sum(-math.log2(float(x)) for x in p)/len(p)
 assert avg==Q(1,2) and pred==1.0 and 1.7369<mean<1.7371
 # Independent exact rational 4-draw normalized rows, 65536 denominator each.
 rng=random.Random(6400);rows=73;words=0;wrong=0;gap_min=math.inf
 for _ in range(rows):
  draws=[]
  for d in range(4):
   cuts=[0]+sorted(rng.randrange(65537) for _ in range(255))+[65536]
   v=[b-a for a,b in zip(cuts,cuts[1:])];assert sum(v)==65536
   draws.append(v)
  numer=[sum(q[v] for q in draws) for v in range(256)]
  assert sum(numer)==262144
  for j in range(256):
   actual=Q(numer[j],262144);independent=sum((Q(q[j],65536) for q in draws),Q(0))/4
   assert actual==independent;words+=1
   if Q(numer[j]+1,262144)!=independent:wrong+=1
   if all(q[j]>0 for q in draws):
    g=sum(-math.log2(q[j]/65536) for q in draws)/4+math.log2(float(independent));assert g>=-1e-12;gap_min=min(gap_min,g)
 return {'two_draw_target_probabilities':['9/10','1/10'],'predictive_probability':'1/2','predictive_bpb':pred,'mean_per_draw_nll_bpb':mean,'difference_bpb':mean-pred,'rational_rows':rows,'exact_words':words,'wrong_numerator_controls_rejected':wrong,'minimum_positive_jensen_gap':gap_min,'scope':'independent oracle only; finite mixture estimate, not exact diffusion likelihood; no native execution'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();pathlib.Path(a.out).write_text(json.dumps(go(),indent=2)+'\n')
