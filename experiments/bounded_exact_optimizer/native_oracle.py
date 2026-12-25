import optimizer as o,verify as v,random,math,struct,pathlib,subprocess,time,json,resource,hashlib,statistics,sys
P=pathlib.Path('.');DATA=json.loads((P/'RESULTS.json').read_text())
R=random.Random(829137)
def dp_req(m):
 return struct.pack('<BBHH',1,len(m['c']),*m['b'])+b''.join(struct.pack('<IHH',p,w,t) for p,w,t in zip(m['c'],*m['A']))
def cut_req(n,E,k,fix=True):return struct.pack('<BBBBH',2,n,k,int(fix),len(E))+b''.join(struct.pack('<BBI',i,j,w) for i,j,w in E)
class Native:
 def __init__(self,path):
  self.p=subprocess.Popen([path],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 def call(self,b):
  self.p.stdin.write(struct.pack('<I',len(b))+b);self.p.stdin.flush()
  h=self.p.stdout.read(4)
  if len(h)!=4:raise RuntimeError("native frame")
  n=struct.unpack('<I',h)[0];r=self.p.stdout.read(n)
  assert len(r)==n and n in (1,25)
  if n==1:return r
  assert r[0]==0;return struct.unpack('<QQQ',r[1:])
 def close(self):
  self.p.stdin.close();ret=self.p.wait(timeout=10);assert ret==0
def checked(n,req,m,ref,kind):
 t=time.monotonic();b=n.call(req);d=time.monotonic()-t
 assert isinstance(b,tuple),b
 val,mask,count=b;x=[int((mask>>i)&1) for i in range(len(m['c']))]
 assert mask>>len(x)==0 and o.feasible(m,x) and o.obj(m,x)==val==ref['objective']
 assert count==ref['states' if kind=='dp' else 'subsets']
 return dict(objective=val,mask=mask,count=count,selected=[i+1 for i,x in enumerate(x) if x],seconds=d)
def main():
 exe=sys.argv[1] if len(sys.argv)>1 else './native-dev/exact-opt'
 m=o.parse_binary_lp((P/'orion_public_36bin.lp').read_text());ref=DATA['rows'][0]['result']
 E=[tuple(e) for e in DATA['rows'][1]['edges']];m2=o.balanced_cut(20,E,10,True);ref2=DATA['rows'][1]['result']
 n=Native(exe);times1=[];times2=[]
 a=b=None
 for _ in range(7):
  a=checked(n,dp_req(m),m,ref,'dp');times1.append(a['seconds'])
  b=checked(n,cut_req(20,E,10),m2,ref2,'cut');times2.append(b['seconds'])
 fixed=[a,b]
 for q in range(96):
  dim=R.randint(1,12);cap=[R.randint(0,26),R.randint(0,26)]
  C=[R.randint(0,50) for _ in range(dim)];A=[[R.randint(0,14) for _ in range(dim)] for _ in cap]
  mm=o.model(C,A,cap,[[0,1]]*dim,'binary');rr=o.dp(mm);assert v.verify(mm,rr)
  checked(n,dp_req(mm),mm,rr,'dp')
 for q in range(96):
  nn=R.randint(2,12);fix=bool(q%2);k=R.randint(0,nn-int(fix));ee=[(i,j,R.randint(0,25)) for i in range(nn) for j in range(i+1,nn) if R.random()<.5]
  mm=o.balanced_cut(nn,ee,k,fix);rr=o.cut_exact(nn,ee,k,fix)
  # separate tiny exhaustive box oracle
  best=max(o.obj(mm,tuple((mask>>i)&1 for i in range(nn))) for mask in range(1<<nn) if mask.bit_count()==k and (not fix or (mask&1)==0))
  assert best==rr['objective']
  checked(n,cut_req(nn,ee,k,fix),mm,rr,'cut')
 bad=[b'\xff',b'\x01',b'\x02',struct.pack('<BBHH',1,41,0,0),struct.pack('<BBHH',1,1,513,0)+struct.pack('<IHH',1,0,0),struct.pack('<BBHH',1,1,512,512)+struct.pack('<IHH',1,0,0),struct.pack('<BBHH',1,1,1,1)+struct.pack('<IHH',1000001,1,1),struct.pack('<BBHH',1,1,1,1)+struct.pack('<IHH',1,513,1),cut_req(3,[(0,1,3),(0,1,5)],1),cut_req(3,[(2,1,3)],1),cut_req(3,[(0,3,3)],1),cut_req(3,[(0,2,1000001)],1),cut_req(3,[],4),struct.pack('<BBBBH',2,23,1,1,0),struct.pack('<BBBBH',2,3,1,2,0),dp_req(m)[:-1],cut_req(20,E,10)+b'\x00']
 for q in bad:assert n.call(q)==b'\x01'
 # 40 zero-resource items, max bound and bit 39.
 mm=o.model([1000000]*40,[[0]*40,[0]*40],[0,0],[[0,1]]*40,'binary');rr=o.dp(mm);assert v.verify(mm,rr);z=checked(n,dp_req(mm),mm,rr,'dp');assert z['mask']==(1<<40)-1
 n.close()
 out=dict(executable=exe,sha256=hashlib.sha256(pathlib.Path(exe).read_bytes()).hexdigest(),dp_fixed=fixed[0],cut_fixed=fixed[1],dp_median_seconds=statistics.median(times1),cut_median_seconds=statistics.median(times2),dp_samples=times1,cut_samples=times2,random_dp=96,random_cut=96,edge_case_dp=z,malformed_rejected=len(bad),peak_parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 (P/'NATIVE_RESULTS.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
