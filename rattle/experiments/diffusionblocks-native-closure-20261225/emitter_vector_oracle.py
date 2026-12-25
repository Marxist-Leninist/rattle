"""Observed x86 copy interval semantics, not general x86 interpreter."""
import json
N=14427;TAIL=N-64
def coverage(a,start_mut=0,stride_mut=0):
 writes=[0]*N
 def interval(i,w=64):
  assert 0<=i and i+w<=N,(i,w)
  for j in range(i,i+w):writes[j]+=1
 interval(0);interval(TAIL);i=64-a+start_mut;loops=0
 while True:
  interval(i);loops+=1;i+=64+stride_mut
  if i>=TAIL:break
  assert loops<230
 return writes,loops
logical=0;stores=0;overlap=0;gap_mut=[0,0];loops=[]
for align in range(32):
 w,n=coverage(align);assert all(v>=1 for v in w);logical+=len(w);stores+=sum(w);overlap+=sum(v-1 for v in w);loops.append(n)
 for i,args in enumerate(((1,0),(0,1))):
  x,_=coverage(align,*args);gap_mut[i]+=sum(v==0 for v in x)
assert all(v>0 for v in gap_mut)
scalar=list(range(N));assert len(scalar)==N and scalar[0]==0 and scalar[-1]==N-1
print(json.dumps({'alignment_cases':32,'logical_positions':logical,'actual_abstract_byte_stores':stores,'overlapping_same_value_stores':overlap,'middle_loop_count_min_max':[min(loops),max(loops)],'mutant_start_plus_one_missing_byte_count':gap_mut[0],'mutant_stride_plus_one_missing_byte_count':gap_mut[1],'scalar_index_count':len(scalar)},sort_keys=True,indent=2))
