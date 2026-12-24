#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One-device CPU NumPy versus exact sm75 Rattle-generated cuda dense kernel.
Synthetic FP32 only. Preregister fit on [4096,16384,65536,262144] and hold out 131072.
No allocator/fixture creation in timed intervals. Synchronize every GPU update.
"""
import array,json,math,os,pathlib,statistics,time
import numpy as np
import harness as h
P=pathlib.Path
TRAIN=[4096,16384,65536,262144]
HOLD=131072
SIZES=TRAIN[:3]+[HOLD,TRAIN[-1]]
REPS=5
def cpu_update(a):
    p,g,m,v=[np.frombuffer(x,dtype=np.float32) for x in a]
    lr,d,b1,b2,c1,c2,eps=[np.float32(x) for x in h.sc]
    one=np.float32(1)
    mm=b1*m+(one-b1)*g
    vv=b2*v+(one-b2)*(g*g)
    den=np.sqrt(vv/c2)+eps
    p[:]=p*(one-lr*d)-(lr*(mm/c1))/den
    m[:]=mm;v[:]=vv
def exact(a,b):
    rows=[]
    for x,y in zip(a,b):
        xx=np.frombuffer(x,dtype=np.float32);yy=np.frombuffer(y,dtype=np.float32)
        k=int(np.count_nonzero(xx.view(np.uint32)==yy.view(np.uint32)))
        assert k==xx.size and np.isfinite(xx).all()
        rows.append({'n':int(xx.size),'exact':k})
    return rows
def fit(rows,kind):
    x=TRAIN;y=[statistics.median(rows[n][kind]) for n in x]
    xb=statistics.mean(x);yb=statistics.mean(y)
    beta=sum((a-xb)*(b-yb) for a,b in zip(x,y))/sum((a-xb)**2 for a in x)
    alpha=yb-beta*xb
    r=[v-(alpha+beta*n) for n,v in zip(x,y)]
    obs=statistics.median(rows[HOLD][kind]);pred=alpha+beta*HOLD
    return {'intercept_ns':alpha,'slope_ns_per_parameter':beta,'training_residual_ns':r,'held_out_ns':obs,'held_out_pred_ns':pred,'held_out_abs_relative_error':abs(obs-pred)/obs,'physical_nonnegative':bool(alpha>=0 and beta>=0)}
def main():
    root=P(__file__).resolve().parent
    m=json.loads((root/'GPU-MANIFEST.json').read_text())
    fixtures={n:h.dense_fixture(n) for n in SIZES}
    expected={};correct={}
    for n,z in fixtures.items():
        cpu=h.clone(z);cpu_update(cpu);expected[n]=cpu
        if n in (4096,65536):
            independent=h.clone(z);h.dense_ref(independent)
            correct[str(n)]={'numpy_scalar':exact(cpu,independent)}
    rows={n:{'cpu_numpy_ns':[],'gpu_resident_ns':[],'gpu_transfer_ns':[]} for n in SIZES}
    # warm CPU all sizes, rotate order for timing; CPU timing includes temporary NumPy arrays.
    for n in SIZES:cpu_update(h.clone(fixtures[n]))
    for j in range(REPS):
        for n in SIZES[j:]+SIZES[:j]:
            z=h.clone(fixtures[n]);t=time.perf_counter_ns();cpu_update(z);rows[n]['cpu_numpy_ns'].append(time.perf_counter_ns()-t)
            exact(z,expected[n])
    if h.process_peak_rss_bytes()>200*1024**2:raise RuntimeError('insufficient host context headroom')
    before=h.gpu_query();h.safe(before)
    assert before['cc']=='7.5'
    t=time.perf_counter_ns();g=h.GPU(root,m,before);startup=time.perf_counter_ns()-t
    start=time.monotonic()
    try:
        # Warm all shapes and verify all four arrays, separately from timed samples.
        for n in SIZES:
            z=fixtures[n];ptr=g.allocate(z);g.upload(ptr,z);g.step(256,'dense',ptr,n)
            correct.setdefault(str(n),{})['gpu_numpy']=exact(g.download(ptr,z),expected[n]);g.free()
        for j in range(REPS):
            for n in SIZES[j:]+SIZES[:j]:
                z=fixtures[n];ptr=g.allocate(z);g.upload(ptr,z)
                t=time.perf_counter_ns();g.step(256,'dense',ptr,n);rows[n]['gpu_resident_ns'].append(time.perf_counter_ns()-t)
                t=time.perf_counter_ns();g.upload(ptr,z);g.step(256,'dense',ptr,n);actual=g.download(ptr,z);rows[n]['gpu_transfer_ns'].append(time.perf_counter_ns()-t)
                g.free()
                # Every timed transfer numerically checked outside timed interval.
                exact(actual,expected[n])
    finally:g.close()
    after=h.gpu_query()
    fits={kind:fit(rows,kind) for kind in ('cpu_numpy_ns','gpu_resident_ns','gpu_transfer_ns')}
    out={'status':'pass','training_n':TRAIN,'heldout_n':HOLD,'repeats':REPS,'cpu':'NumPy FP32 vectorized; includes temporary arrays','numpy_version':np.__version__,'gpu':'Rattle generated native sm75 cubin, block256','driver':g.driver,'context_startup_ns':startup,'gpu_after_init_wall_s':time.monotonic()-start,'before':before,'after':after,'gpu_context_initial':g.inside,'peak_host_rss_bytes':h.process_peak_rss_bytes(),'correctness':correct,'measurements':rows,'fits':fits}
    (root/'boundary-result.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
if __name__=='__main__':main()
