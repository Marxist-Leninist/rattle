#!/usr/bin/env python3
import sys,json,math; sys.path.insert(0,'own')
import numpy as np, model as M
f32=np.float32; f64=np.float64
R={}
def stats(name,x,g,out=None,quiet=False):
    x=np.asarray(x,f32); g=np.asarray(g,f32)
    out=M.kernel(x,g) if out is None else out
    ref=M.ref64(x,g)
    with np.errstate(all='ignore'): cr=ref.astype(f32)          # correctly rounded float32 of the float64 reference
    fin_in=np.isfinite(x)&np.isfinite(g)
    ref_fin=np.isfinite(cr)
    spurious=fin_in&ref_fin&~np.isfinite(out)                     # finite answer exists, kernel gives inf/nan
    both=fin_in&ref_fin&np.isfinite(out)
    wrongsign=both&(out!=0)&(cr!=0)&(np.signbit(out)!=np.signbit(cr))
    lost=both&(out==0)&(np.abs(cr)>=M.TINY)                       # kernel 0, true result a NORMAL float32
    lost_sub=both&(out==0)&(cr!=0)&(np.abs(cr)<M.TINY)
    zsign=both&(out==0)&(cr==0)&(np.signbit(out)!=np.signbit(cr))
    ue=np.where(both,M.ulp_err(out,ref),0.0)
    steps=np.where(both,np.abs(M.ordint(out)-M.ordint(cr)),0)
    i=int(np.argmax(ue))
    r=dict(n=int(x.size),finite_inputs=int(fin_in.sum()),max_ulp=float(ue.max()),argmax_x=float(x.flat[i]),argmax_gate=float(g.flat[i]),
           argmax_out=float(out.flat[i]),argmax_ref=float(ref.flat[i]),max_steps_from_correctly_rounded=int(steps.max()),
           spurious_nonfinite=int(spurious.sum()),wrong_sign=int(wrongsign.sum()),zero_but_true_normal=int(lost.sum()),
           zero_but_true_subnormal=int(lost_sub.sum()),zero_sign_mismatch=int(zsign.sum()))
    R[name]=r
    if not quiet: print(name,json.dumps(r))
    return out,ref,cr,ue,dict(spurious=spurious,wrongsign=wrongsign,lost=lost,lost_sub=lost_sub)
rng=np.random.default_rng(20261226)
print('alpha_f32',repr(float(M.A32)),'true -log2(e)',repr(-math.log2(math.e)),'rel err of alpha',abs(float(M.A32)+math.log2(math.e))/math.log2(math.e))
# ---------- A. dense even sweep x in [-112,112], gate = 1 (2,000,001 points) ----------
xs=np.linspace(-112,112,2000001).astype(f32); g1=np.ones_like(xs)
out,ref,cr,ue,cat=stats('A_sweep_x[-112,112]_gate1_2000001',xs,g1)
edges=[-112,-104,-92,-88.7228,-80,-64,-40,-20,-10,-1,0,1,10,40,80,88.7228,112.0001]
print('  per-bin max ULP error (|out-ref|/ulp32(ref)) and worst x:')
bins=[]
for lo,hi in zip(edges[:-1],edges[1:]):
    m=(xs>=lo)&(xs<hi)
    if not m.any(): continue
    j=np.argmax(np.where(m,ue,-1)); st=np.abs(M.ordint(out[m])-M.ordint(cr[m])).max()
    b=dict(lo=lo,hi=hi,n=int(m.sum()),max_ulp=float(ue[j]),worst_x=float(xs[j]),out=float(out[j]),ref=float(ref[j]),max_steps=int(st),zeros_true_normal=int(cat['lost'][m].sum()),zeros_true_subnormal=int(cat['lost_sub'][m].sum()))
    bins.append(b); print('   x in [%9.4f,%9.4f) n=%7d max_ulp=%14.4f at x=%-12.6g out=%-14.7g ref=%-14.7g steps=%d zero-but-normal=%d zero-but-subnormal=%d'%(lo,hi,b['n'],b['max_ulp'],b['worst_x'],b['out'],b['ref'],b['max_steps'],b['zeros_true_normal'],b['zeros_true_subnormal']))
R['A_bins']=bins
# first x (most negative side) where the kernel returns exact zero although the true result is a normal float32
lostx=xs[cat['lost']]
if lostx.size: print('  kernel returns -0 while true result is a NORMAL float32 for x in [%.6f, %.6f] (count %d); true magnitudes up to %.6g'%(lostx.min(),lostx.max(),lostx.size,np.abs(ref[cat['lost']]).max()))
# exact threshold: largest float32 x with ex2 overflow
lo_,hi_=f32(-89.0),f32(-88.0)
while np.nextafter(lo_,hi_)<hi_:
    mid=f32((f64(lo_)+f64(hi_))/2)
    if np.isinf(M.ex2_cr(M.mul32(mid,M.A32))): lo_=mid
    else: hi_=mid
print('  largest float32 x with EX2 overflow (kernel output exactly 0): x=%r ; next x=%r gives out=%r ref=%r'%(float(lo_),float(hi_),float(M.kernel(hi_,ONE:=f32(1))),float(M.ref64(hi_,f32(1)))))
print('  at that x the true SwiGLU(gate=1) = %r (float32 min normal 1.1754944e-38)'%float(M.ref64(lo_,f32(1))))
R['overflow_threshold_x']=float(lo_)
# ---------- B. 400k uniform x in [-100,100], gate ~ 3*N(0,1) ----------
xb=rng.uniform(-100,100,400000).astype(f32); gb=(3*rng.standard_normal(400000)).astype(f32)
stats('B_uniform_x[-100,100]_gate3N_400000',xb,gb)
m=(xb>=-80)&(xb<=80); stats('B2_same_restricted_|x|<=80_n=%d'%m.sum(),xb[m],gb[m])
m=(xb>=0); stats('B3_same_x>=0_n=%d'%m.sum(),xb[m],gb[m])
# ---------- C. authors' random distribution (numpy RNG, NOT their CUDA streams) ----------
sizes=[1,2,31,32,33,127,128,129,255,256,257,1023,1024,1025,4093,65537]
trial=[]
for t in range(30):
    r=np.random.default_rng(1000+t); ma=mr=0.0; npass=0; ntot=0; mu=0.0
    for s in range(3):
        for n in sizes:
            x=(r.standard_normal(n)*8).astype(f32); z=(r.standard_normal(n)*3).astype(f32)
            o=M.kernel(x,z).astype(f64); rf=M.ref64(x,z)
            ma=max(ma,float(np.abs(o-rf).max())); mr=max(mr,float((np.abs(o-rf)/np.maximum(np.abs(rf),1e-30)).max()))
            mu=max(mu,float(M.ulp_err(o.astype(f32),rf).max()))
            npass+=int((np.abs(o-rf)<=3e-7+8e-6*np.abs(rf)).sum()); ntot+=n
    trial.append((ma,mr,mu,npass,ntot))
ta=np.array(trial)
print('C authors-distribution x~8N,z~3N, 30 independent trials of %d values each (same sizes x 3 seeds):'%int(ta[0,4]))
print('   model max_abs  : min %.4e median %.4e max %.4e   (published 1.9831e-05)'%(ta[:,0].min(),np.median(ta[:,0]),ta[:,0].max()))
print('   model max_rel  : min %.4e median %.4e max %.4e   (published 1.7088e-06)'%(ta[:,1].min(),np.median(ta[:,1]),ta[:,1].max()))
print('   model max_ulp  : min %.2f median %.2f max %.2f'%(ta[:,2].min(),np.median(ta[:,2]),ta[:,2].max()))
print('   values inside atol=3e-7,rtol=8e-6 : %d of %d'%(int(ta[:,3].sum()),int(ta[:,4].sum())))
R['C_trials']=dict(n_each=int(ta[0,4]),max_abs=[float(ta[:,0].min()),float(np.median(ta[:,0])),float(ta[:,0].max())],max_rel=[float(ta[:,1].min()),float(np.median(ta[:,1])),float(ta[:,1].max())],max_ulp=[float(ta[:,2].min()),float(np.median(ta[:,2])),float(ta[:,2].max())],all_within_tol=bool(ta[:,3].sum()==ta[:,4].sum()))
# ---------- D. authors' 16 fixed values x 4 gates: exact same inputs ----------
vals=np.array([-80.,-64.,-40.,-20.,-10.,-1.,-1e-20,-0.,0.,1e-20,1.,10.,20.,40.,64.,80.],f32)
pub={-3.0:(1.2366922419460025e-07,7.306732248855856e-07),0.0:(0.0,0.0),1.0:(4.1223074731533416e-08,7.807084762291424e-07),3.0:(1.2366922419460025e-07,7.306732248855856e-07)}
D={}
for gate in (-3.,0.,1.,3.):
    z=np.full_like(vals,gate); o=M.kernel(vals,z).astype(f64); rf=M.ref64(vals,z)
    ae=np.abs(o-rf); re=ae/np.maximum(np.abs(rf),1e-30); ia=int(np.argmax(ae)); ir=int(np.argmax(re))
    true_re=np.where(rf!=0,ae/np.abs(np.where(rf!=0,rf,1)),0); it=int(np.argmax(true_re))
    D[gate]=dict(max_abs=float(ae.max()),max_rel_clamped=float(re.max()),pub_max_abs=pub[gate][0],pub_max_rel=pub[gate][1],argmax_abs_x=float(vals[ia]),argmax_rel_x=float(vals[ir]),true_unclamped_max_rel=float(true_re.max()),true_unclamped_at_x=float(vals[it]))
    print('D gate=%+.0f model max_abs=%.16e (pub %.16e) at x=%g ; model max_rel(clamp1e-30)=%.16e (pub %.16e) at x=%g ; UNclamped max rel=%.4e at x=%g'%(gate,ae.max(),pub[gate][0],vals[ia],re.max(),pub[gate][1],vals[ir],true_re.max(),vals[it]))
R['D_fixed']={str(k):v for k,v in D.items()}
z=np.ones_like(vals); o=M.kernel(vals,z); rf=M.ref64(vals,z)
print('D per-x (gate=1): x, model out, ref64, ulp err, |ref|<atol(3e-7)?')
for i in range(len(vals)): print('    %-8g %-16.9g %-22.15g %8.3f  %s'%(vals[i],o[i],rf[i],M.ulp_err(o[i:i+1],rf[i:i+1])[0],'allclose vacuous (|ref|<3e-7)' if abs(rf[i])<3e-7 else ''))
# ---------- E. special values / denormals / extremes grid ----------
sp=np.array([0.0,-0.0,1e-45,-1e-45,1e-40,-1e-40,1.17549435e-38,-1.17549435e-38,1e-30,-1e-30,1e-20,-1e-20,1.0,-1.0,20,-20,88,-88,88.7,-88.7,88.73,-88.73,90,-90,92,-92,104,-104,110,-110,1000,-1000,1e30,-1e30,3.4028235e38,-3.4028235e38,np.inf,-np.inf,np.nan],f32)
gs=np.array([0.0,-0.0,1.0,-1.0,3.0,1e-45,1e-30,1e30,-1e30,3.4028235e38,np.inf,-np.inf,np.nan],f32)
X,G=np.meshgrid(sp,gs,indexing='ij'); X=X.ravel(); G=G.ravel()
out,ref,cr,ue,cat=stats('E_special_grid_%dx%d'%(len(sp),len(gs)),X,G)
def show(mask,title,limit=14):
    idx=np.flatnonzero(mask); print('  %s: %d'%(title,idx.size))
    for i in idx[:limit]: print('      x=%-14.8g gate=%-14.8g kernel=%-14.8g correctly-rounded-ref=%-14.8g'%(X[i],G[i],out[i],cr[i]))
show(cat['spurious'],'finite inputs, finite true result, kernel NON-FINITE')
show(cat['lost'],'finite inputs, kernel 0 but true result a normal float32')
show(cat['wrongsign'],'wrong sign')
print('  gate=1 column: '+' ; '.join('x=%g->%g'%(sp[i],M.kernel(sp[i:i+1],np.ones(1,f32))[0]) for i in range(len(sp))))
# ---------- F. random bit patterns for x and gate (all exponents, denormals, inf, nan) ----------
xb=rng.integers(0,2**32,300000,dtype=np.uint64).astype(np.uint32).view(f32); gb=rng.integers(0,2**32,300000,dtype=np.uint64).astype(np.uint32).view(f32)
stats('F_random_bit_patterns_300000',xb,gb)
# moderately sized |x|<=100 with random-bit gates (so overflow of x*gate is exercised)
xm=rng.uniform(-100,100,300000).astype(f32)
out,ref,cr,ue,cat=stats('F2_x_uniform[-100,100]_gate_random_bits_300000',xm,gb)
X,G=xm,gb; show(cat['spurious'],'finite inputs, finite true result, kernel NON-FINITE',6)
# ---------- G. FTZ / hardware-approximation sensitivity on |x|<=80 ----------
xg=np.linspace(-80,80,400001).astype(f32); gg=(3*rng.standard_normal(xg.size)).astype(f32); rf=M.ref64(xg,gg)
base=M.kernel(xg,gg)
for nm,kw in [('ftz_add',dict(ftz_add=True)),('ftz_add+ftz_mufu',dict(ftz_add=True,ftz_mufu=True))]:
    o=M.kernel(xg,gg,**kw); print('G variant %-18s bitwise-identical to IEEE model on |x|<=80: %s (differing %d)'%(nm,bool((o.view(np.int32)==base.view(np.int32)).all()),int((o.view(np.int32)!=base.view(np.int32)).sum())))
S={}
for dex in (-2,-1,0,1,2):
    for drc in (-1,0,1):
        o=M.kernel(xg,gg,dex=dex,drc=drc); u=M.ulp_err(o,rf); pos=xg>=0
        S[(dex,drc)]=(float(u.max()),float(u[pos].max()))
print('G max ULP error on |x|<=80 when MUFU.EX2 is off by dex ULP and MUFU.RCP by drc ULP (all x / x>=0 only):')
for k,v in S.items(): print('    dex=%+d drc=%+d : %8.3f / %6.3f'%(k[0],k[1],v[0],v[1]))
R['G_sensitivity']={'%+d,%+d'%k:v for k,v in S.items()}
# ---------- H. fused vs existing three-kernel composition (model) ----------
x=(rng.standard_normal(221859)*8).astype(f32); z=(rng.standard_normal(221859)*3).astype(f32)
a=M.kernel(x,z); b=M.composition(x,z)
print('H fused vs three-kernel composition on 221,859 authors-distribution values: numerically unequal %d, bit mismatches %d'%(int((a!=b).sum()),int((a.view(np.int32)!=b.view(np.int32)).sum())))
xz=np.array([0.0,-0.0,0.0,-0.0,1e-30,-1e-30,1e-25,-88.0,5.0,-5.0],f32); zz=np.array([2.0,2.0,-2.0,-2.0,1e-10,1e-10,1e-25,1.0,0.0,0.0],f32)
a=M.kernel(xz,zz); b=M.composition(xz,zz)
for i in range(len(xz)): print('    x=%-8g z=%-8g fused=%-14.8g (0x%08x) composition=%-14.8g (0x%08x) %s'%(xz[i],zz[i],a[i],a[i:i+1].view(np.uint32)[0],b[i],b[i:i+1].view(np.uint32)[0],'' if a[i:i+1].view(np.uint32)[0]==b[i:i+1].view(np.uint32)[0] else '<-- differ'))
# ---------- I. double-rounding demonstration for FFMA modelling ----------
aa=f32(4097.0); bb=f32(4097.0); cc=f32(2.0**-40)
naive=f32(f64(aa)*f64(bb)+f64(cc)); exact=M.fma32(np.array([aa]),np.array([bb]),cc)[0]
print('I fma(4097,4097,2^-40): exact single rounding -> %r ; float64(a*b+c) then float32 -> %r (double rounding differs: %s)'%(float(exact),float(naive),bool(exact!=naive)))
json.dump(R,open('own/model_results.json','w'),indent=1)
