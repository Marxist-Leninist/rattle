"""Pre-native independent checker controls built directly from rational witnesses."""
import struct,verify_native as V
def result(status,n,has,expanded,bases,nodes,val,den,ub,ud,x,proof):
 return struct.pack('<BBBBQQQqqqq',0,status,n,has,expanded,bases,nodes,val,den,ub,ud)+b''.join(struct.pack('<q',z) for z in x)+struct.pack('<I',len(proof))+proof
def record(tag,den,entries):return struct.pack('<BBq',tag,len(entries),den)+b''.join(struct.pack('<Bq',i,v) for i,v in entries)
base=dict(names=['x'],c=[1],A=[[2]],b=[1],bounds=[[0,1]],integer=[False],sense='max',objective_scale=1)
p=result(2,1,1,1,1,1,1,2,1,2,[1],record(1,2,[(0,1)]))
assert V.checked(base,p,1)['status']=='optimal_certified'
q=result(1,1,1,0,0,1,0,1,1,1,[0],b'\x03');assert V.checked(base,q,0)['absolute_gap']==1
bad=dict(base,A=[[1]],b=[-1])
r=result(3,1,0,1,2,1,0,0,0,0,[0],record(0,1,[(0,1),(2,1)]));assert V.checked(bad,r,1)['status']=='infeasible_certified'
equal=dict(base,A=[[2],[-2]],b=[1,-1])
s=result(0,1,0,0,0,1,0,0,1,1,[0],b'\x03');assert V.checked(equal,s,0)['status']=='unknown'
mut=[p[:-1],p+b'\0',bytes([0,1])+p[2:],p[:29]+struct.pack('<q',2)+p[37:],p[:1]+b'\x03'+p[2:]]
for m in mut:
 try:V.checked(base,m,1);raise RuntimeError('bad cert accepted')
 except V.Rejected:pass
print('4 exact status fixtures and 5 malformed proofs passed')
