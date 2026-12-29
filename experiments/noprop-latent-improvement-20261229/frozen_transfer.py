"""Frozen operator transfer: no fit, no lookup in prediction, explicit new topology."""
import numpy as np,pathlib,json,itertools,hashlib
import tree_diagnostic as td
from experiment import TAB
E=np.eye(6,dtype=np.float32)
def balanced(p,x):
 s=E[x]
 while s.shape[1]>1:s=td.pair(s[:,::2],s[:,1::2],p)[0]
 return s[:,0]
def left(p,x):
 s=E[x[:,0]]
 for j in range(1,x.shape[1]):s=td.pair(s,E[x[:,j]],p)[0]
 return s
def truth(x):
 y=np.zeros(len(x),np.int64)
 for j in range(x.shape[1]):y=TAB[y,x[:,j]]
 return y
def score(p,y):return {"n":len(y),"correct":int((p.argmax(-1)==y).sum()),"max_wrong_confidence":float(np.max(np.where(p.argmax(-1)!=y,p.max(-1),0))),"mean_correct_prob":float(p[np.arange(len(y)),y].mean())}
def main():
 root=pathlib.Path('.');rows=[json.loads(x) for x in (root/'tree-results.jsonl').read_text().splitlines()[1:]]
 pairs=np.array(list(itertools.product(range(6),repeat=2)));tri=np.array(list(itertools.product(range(6),repeat=3)))
 # Both bracketings retain soft distributions, not argmax hard tokens.
 rng=np.random.default_rng(7218);longs={L:rng.integers(6,size=(1024,L)) for L in (16,32,64)}
 swaps=[]
 for w in tri:
  for j in (0,1):
   q=w.copy();q[j],q[j+1]=q[j+1],q[j]
   if TAB[w[j],w[j+1]]!=TAB[w[j+1],w[j]]:swaps.extend((w.copy(),q))
 swaps=np.array(swaps);assert np.all(truth(swaps)[::2]!=truth(swaps)[1::2])
 out=[]
 for a in rows:
  f=root/'tree-checkpoints'/f"tree-{a['arm']}-{a['seed']}.npz";assert hashlib.sha256(f.read_bytes()).hexdigest()==a['sha256'];p=dict(np.load(f,allow_pickle=False))
  q=td.pair(E[pairs[:,0]],E[pairs[:,1]],p)[0]
  abcL=left(p,tri);bc=td.pair(E[tri[:,1]],E[tri[:,2]],p)[0];abcR=td.pair(E[tri[:,0]],bc,p)[0]
  result={"arm":a["arm"],"seed":a["seed"],"pairs":score(q,truth(pairs)),"triples_left":score(abcL,truth(tri)),"triples_right":score(abcR,truth(tri)),"bracket_agreement":int((abcL.argmax(-1)==abcR.argmax(-1)).sum()),"swap_pairs":{},"lengths":{}}
  for name,fun in (("left",left),("right",lambda p,x:td.pair(E[x[:,0]],td.pair(E[x[:,1]],E[x[:,2]],p)[0],p)[0])):
   pred=fun(p,swaps).argmax(-1);ok=pred==truth(swaps);result["swap_pairs"][name]={"n":len(ok)//2,"correct":int((ok[::2]&ok[1::2]).sum())}
  for L,x in longs.items():
   result["lengths"][str(L)]={name:score(fun(p,x),truth(x)) for name,fun in (("balanced",balanced),("left",left))}
  out.append(result)
 print(json.dumps({"frozen_checkpoints":len(out),"pair_cases":36,"triple_cases":216,"swaps":len(swaps)//2,"fresh_words_per_length":1024,"results":out},indent=2))
if __name__=="__main__":main()

