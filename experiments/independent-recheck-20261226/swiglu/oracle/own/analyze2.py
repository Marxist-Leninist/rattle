#!/usr/bin/env python3
import sys,math,json; sys.path.insert(0,'own')
import numpy as np, model as M, mpmath as mp
f32=np.float32; f64=np.float64; mp.mp.prec=200
rng=np.random.default_rng(7)
# ---- 1. mpmath validation of (a) float64 reference, (b) correctly-rounded EX2/RCP model, on 20,000 points ----
x=np.concatenate([rng.uniform(-88.7,88.7,14000),rng.standard_normal(4000)*8,rng.uniform(-88.7,-60,2000)]).astype(f32)
g=(rng.standard_normal(x.size)*3).astype(f32)
t0=M.mul32(x,M.A32); t1=M.ex2_cr(t0); t2=M.add32(t1,f32(1)); t3=M.rcp_cr(t2); out=M.kernel(x,g); ref=M.ref64(x,g)
def rn32(v):  # correctly rounded binary32 of an mpf (normal range), via exact comparison with neighbours
    c=f32(float(v)); best=c
    for k in (np.nextafter(c,f32(-np.inf)),np.nextafter(c,f32(np.inf))):
        dk=abs(mp.mpf(float(k))-v); db=abs(mp.mpf(float(best))-v)
        if dk<db or (dk==db and (int(f32(k).view(np.int32))&1)==0 and (int(f32(best).view(np.int32))&1)==1): best=k
    return f32(best)
bad_ex2=bad_rcp=0; max_ref_rel=0.0; max_ulp_mp=0.0; worst=None
for i in range(x.size):
    e=mp.power(2,mp.mpf(float(t0[i])))
    if rn32(e)!=t1[i]: bad_ex2+=1
    if rn32(1/mp.mpf(float(t2[i])))!=t3[i]: bad_rcp+=1
    xx=mp.mpf(float(x[i])); true=mp.mpf(float(g[i]))*xx/(1+mp.exp(-xx))
    if true!=0: max_ref_rel=max(max_ref_rel,float(abs(mp.mpf(float(ref[i]))-true)/abs(true)))
    u=float(abs(mp.mpf(float(out[i]))-true)/mp.mpf(float(M.ulp32(np.array([float(true)]))[0])))
    if u>max_ulp_mp: max_ulp_mp=u; worst=(float(x[i]),float(g[i]),float(out[i]),float(true))
print('mpmath(200-bit) check on %d points: EX2 model != correctly rounded: %d ; RCP model != correctly rounded: %d'%(x.size,bad_ex2,bad_rcp))
print('  max relative error of my float64 reference vs mpmath: %.3e ; max kernel error vs mpmath reference: %.4f ULP at x=%r gate=%r out=%r true=%r'%(max_ref_rel,max_ulp_mp,*worst))
# ---- 2. hardware-style FTZ SFU (subnormal MUFU results flushed to zero): where does the kernel go to exact zero? ----
xs=np.linspace(-92,-86,600001).astype(f32); g1=np.ones_like(xs)
for nm,kw in [('IEEE model (gradual underflow)',{}),('FTZ SFU outputs + FTZ add',dict(ftz_add=True,ftz_mufu=True))]:
    o=M.kernel(xs,g1,**kw); nz=xs[o!=0]; z=xs[o==0]
    print('  %-32s: most negative x with nonzero output = %.6f ; zero outputs for x <= %.6f ; true value there %.6e'%(nm,nz.min(),z.max(),float(M.ref64(np.array([z.max()],f32),np.ones(1,f32))[0])))
# on the authors' qualified domain the FTZ variants make no difference
xq=np.linspace(-80,80,800001).astype(f32); gq=(rng.standard_normal(xq.size)*3).astype(f32)
a=M.kernel(xq,gq); b=M.kernel(xq,gq,ftz_add=True,ftz_mufu=True)
print('  |x|<=80, gate~3N: IEEE vs FTZ-SFU model bitwise identical:',bool((a.view(np.int32)==b.view(np.int32)).all()))
# ---- 3. headline numbers on dense sweep with several gates ----
xs=np.linspace(-88.72,88.72,1774401).astype(f32)
for gate in (1.0,-3.0,0.37,1e-3,123.456):
    gg=np.full_like(xs,gate); o=M.kernel(xs,gg); r=M.ref64(xs,gg); u=M.ulp_err(o,r); i=int(np.argmax(u)); pos=xs>=0; mid=np.abs(xs)<=80
    print('  gate=%-8g max ULP all[-88.72,88.72]=%.3f at x=%.5f ; |x|<=80: %.3f ; x>=0: %.3f ; nonfinite=%d wrongsign=%d'%(gate,u[i],xs[i],u[mid].max(),u[pos].max(),int((~np.isfinite(o)).sum()),int(((np.signbit(o)!=np.signbit(r))&(o!=0)&(r!=0)).sum())))
# ---- 4. error budget: how much of the error is the argument rounding of x*alpha? ----
xn=np.linspace(-80,-1,790001).astype(f32); g1=np.ones_like(xn)
o=M.kernel(xn,g1); r=M.ref64(xn,g1)
t0e=xn.astype(f64)*(-math.log2(math.e))                       # exact-ish argument
t0k=M.mul32(xn,M.A32).astype(f64)
pred=np.abs(t0k-t0e)*math.log(2.0)                             # predicted relative error from argument error alone
act=np.abs(o.astype(f64)-r)/np.abs(r)
print('  x in [-80,-1]: max actual rel err %.4e ; max rel err predicted from argument error alone %.4e ; correlation %.4f'%(act.max(),pred.max(),float(np.corrcoef(act,pred)[0,1])))
