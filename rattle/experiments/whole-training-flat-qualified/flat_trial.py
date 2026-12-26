import matched as m, flat_candidate as cand,base as b, numpy as np,json,time,statistics,resource
# Candidate is not a distinct Rattle math kernel; identify general graph allocation improvements separately.
original=b.forward
def val():
 count=0;words=0;rng=np.random.default_rng(9111)
 for B,T in ((2,32),(8,64)):
  b.B,b.T=B,T;b.MASK=np.triu(np.ones((T,T),bool),1)
  for i in range(12):
   p=b.init(25000+i);a=b.batch(rng);before={k:v.copy() for k,v in p.items()}
   l,x=original(p,a,True);q,y=cand.forward(p,a,True)
   assert l==q,(B,T,i,l,q)
   for k,v in x.items():
    if not np.array_equal(v.view(np.uint32),y[k].view(np.uint32)):raise RuntimeError((B,T,k,float(np.max(np.abs(v-y[k])))))
    words+=v.size
   assert all(np.array_equal(p[k],v) for k,v in before.items());count+=1
 return dict(cases=count,exact_words=words)
if __name__=='__main__':
 print(json.dumps(val()),flush=True)
 b.B,b.T=8,64;b.MASK=np.triu(np.ones((b.T,b.T),bool),1);ev=b.evset('test')
 for seed in (18621,18622,18623):
  arms=[('original_C',m.Arm('c',seed),original),('flat_C',m.Arm('c',seed),cand.forward),('flat_Rattle',m.Arm('rattle',seed),cand.forward)]
  for step in range(384):
   records={}
   for ix in ((step+seed)%3,(step+seed+1)%3,(step+seed+2)%3):
    name,a,fn=arms[ix];b.forward=fn;records[name]=a.run(.003)
   assert len({x[0] for x in records.values()})==1
   assert all(np.array_equal(records['original_C'][1],x[1]) for x in records.values())
   if step in (0,7,31,127,383):assert len({a.digest() for _,a,_ in arms})==1
   if step==7:
    ch={name:a.checkpoint(f'flat-{seed}-{name}.npz') for name,a,_ in arms}
    assert len(set(ch.values()))==1
  b.forward=original;row={name:a.summary(ev) for name,a,_ in arms};assert len({x['state_sha'] for x in row.values()})==1 and all(x['loss']==row['original_C']['loss'] for x in row.values())
  result=dict(seed=seed,checkpoints=ch,rows=row,whole_cpu_vs_original_C={k:row['original_C']['total_cpu_s']/v['total_cpu_s'] for k,v in row.items()},whole_wall_vs_original_C={k:row['original_C']['total_wall_s']/v['total_wall_s'] for k,v in row.items()},pure_backend_cpu=row['flat_C']['total_cpu_s']/row['flat_Rattle']['total_cpu_s'],pure_backend_wall=row['flat_C']['total_wall_s']/row['flat_Rattle']['total_wall_s'],scope='same graph reuse and flattened GEMMs in C and Rattle; actual optimizer native code only',peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  with open('flat-results.ndjson','a') as f:f.write(json.dumps(result,sort_keys=True)+'\n')
  print(json.dumps(result),flush=True)
