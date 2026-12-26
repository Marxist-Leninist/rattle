import sys; sys.path.insert(0,'own')
import numpy as np, model as M, itertools
f32=np.float32; f64=np.float64
vals=np.array([-80.,-64.,-40.,-20.,-10.,-1.,-1e-20,-0.,0.,1e-20,1.,10.,20.,40.,64.,80.],f32)
pub={-3.0:(1.2366922419460025e-07,7.306732248855856e-07),1.0:(4.1223074731533416e-08,7.807084762291424e-07),3.0:(1.2366922419460025e-07,7.306732248855856e-07)}
def metrics(o,rf):
    ae=np.abs(o.astype(f64)-rf); re=ae/np.maximum(np.abs(rf),1e-30); return float(ae.max()),float(re.max())
print('uniform SFU deviations (EX2 off by dex ULP, RCP off by drc ULP at every point) that reproduce the published fixed-case numbers exactly:')
for dex,drc in itertools.product(range(-3,4),range(-3,4)):
    ok=True; row=[]
    for gate,(pa,pr) in pub.items():
        z=np.full_like(vals,gate); o=M.kernel(vals,z,dex=dex,drc=drc); a,r=metrics(o,M.ref64(vals,z)); row.append((a==pa,r==pr))
        ok&=(a==pa and r==pr)
    if ok or (dex,drc)==(0,0): print('   dex=%+d drc=%+d  exact match (max_abs,max_rel) per gate -3,1,3: %s %s'%(dex,drc,row,'<== reproduces published receipt' if ok else ''))
# per-point: which single-step change at x=-64 explains the published max_rel?
for gate in (1.0,3.0,-3.0):
    z=np.full_like(vals,gate); o=M.kernel(vals,z); rf=M.ref64(vals,z); i=1
    for k in (-2,-1,0,1,2):
        o2=o.copy(); o2[i]=M.nudge(o[i:i+1],k)[0]; a,r=metrics(o2,rf)
        print('   gate=%+g: output at x=-64 moved %+d float32 step(s): max_abs=%.16e max_rel=%.16e %s'%(gate,k,a,r,'<== equals published' if (a,r)==pub[gate] else ''))
