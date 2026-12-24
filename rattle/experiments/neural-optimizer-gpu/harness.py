#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Strict synthetic validation, two ordered FP32 reductions; no external GPU packages.
No caller data, no arbitrary kernel dispatch, no parameter file or production writes.
"""
import array,ctypes as C,hashlib,json,math,os,pathlib,statistics,struct,subprocess,sys,time
P=pathlib.Path
F=struct.Struct('<f')
def f(x):return F.unpack(F.pack(x))[0]
def add(a,b):return f(a+b)
def sub(a,b):return f(a-b)
def mul(a,b):return f(a*b)
def div(a,b):return f(a/b)
sc=tuple(map(f,(.006,.01,.9,.999,1-.9**8,1-.999**8,1e-8)))
def new(n,which):
    # Exactly representable, finite, varied signs; second moment nonnegative.
    if which=='p':x=((i*17)%257-128 for i in range(n));s=128
    elif which=='g':x=((i*31)%1021-510 for i in range(n));s=4096
    elif which=='m':x=((i*7)%31-15 for i in range(n));s=1024
    elif which in ('v','row','col'):x=(1+(i*13)%127 for i in range(n));s=131072
    else:return array.array('f',[0])*n
    return array.array('f',(v/s for v in x))
def dense_ref(a):
    p,g,m,v=a;lr,decay,b1,b2,c1,c2,eps=sc;w=sub(1,mul(lr,decay));ob1=sub(1,b1);ob2=sub(1,b2)
    for i,x in enumerate(g):
        mm=add(mul(b1,m[i]),mul(ob1,x))
        vv=add(mul(b2,v[i]),mul(ob2,mul(x,x)))
        denom=add(f(math.sqrt(div(vv,c2))),eps)
        p[i]=sub(mul(p[i],w),div(mul(lr,div(mm,c1)),denom))
        m[i]=mm;v[i]=vv
def red(vals,w):
    a=[0.]*w
    for i,x in enumerate(vals):
        a[i%w]=add(a[i%w],x)
    h=w//2
    while h:
        for i in range(h):a[i]=add(a[i],a[i+h])
        h//=2
    return a[0]
def factor_ref(a,r,c,w,first):
    p,g,m,rv,cv,mean=a;lr,decay,b1,b2,c1,c2,eps=sc
    ob2=sub(1,b2);om1=sub(1,b1);wd=sub(1,mul(lr,decay))
    for j in range(r):
        s=div(red((mul(g[j*c+k],g[j*c+k]) for k in range(c)),w),f(c))
        rv[j]=add(mul(rv[j],b2),mul(s,ob2))
    for k in range(c):
        s=div(red((mul(g[j*c+k],g[j*c+k]) for j in range(r)),w),f(r))
        cv[k]=add(mul(cv[k],b2),mul(s,ob2))
    mean[0]=div(red(rv,w),f(r))
    for i,x in enumerate(g):
        if first:
            m[i]=add(mul(b1,m[i]),mul(om1,x));step=div(m[i],c1)
        else:step=x
        moment=div(mul(rv[i//c],cv[i%c]),mean[0]) if mean[0] else 0.
        denom=add(f(math.sqrt(div(moment,c2))),eps)
        p[i]=sub(mul(p[i],wd),div(mul(lr,step),denom))
def clone(a):return [array.array('f',x) for x in a]
def dense_fixture(n):return [new(n,k) for k in ('p','g','m','v')]
def fact_fixture(r,c,first):
    n=r*c;return [new(n,'p'),new(n,'g'),new(n,'m') if first else array.array('f'),new(r,'row'),new(c,'col'),new(1,'mean')]
def gpu_query():
    cmd='nvidia-smi.exe' if os.name=='nt' else 'nvidia-smi'
    opt={'creationflags':0x08000000} if os.name=='nt' else {}
    s=subprocess.check_output([cmd,'--query-gpu=compute_cap,memory.used,memory.total,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],timeout=4,text=True,**opt).strip().splitlines()
    assert len(s)==1
    a,b,c,d,e=[x.strip() for x in s[0].split(',')]
    return {'cc':a,'used_mib':int(b),'total_mib':int(c),'util':int(d),'temp':int(e)}
def safe(b):
    if b['used_mib']>128 or b['util']>5 or b['temp']>=65:raise RuntimeError('GPU not freshly idle/cool')
def process_peak_rss_bytes():
    if os.name=='nt':
        class PMC(C.Structure):
            _fields_=[('cb',C.c_ulong),('PageFaultCount',C.c_ulong)]+[(k,C.c_size_t) for k in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        z=PMC();z.cb=C.sizeof(z)
        k=C.WinDLL('kernel32.dll');k.GetCurrentProcess.restype=C.c_void_p
        ps=C.WinDLL('psapi.dll');ps.GetProcessMemoryInfo.argtypes=[C.c_void_p,C.POINTER(PMC),C.c_ulong]
        if not ps.GetProcessMemoryInfo(k.GetCurrentProcess(),C.byref(z),z.cb):raise RuntimeError('RSS query failed')
        return z.PeakWorkingSetSize
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
class GPU:
    I=C.c_int;U=C.c_uint;V=C.c_void_p;Q=C.c_uint64;S=C.c_size_t
    def __init__(self,root,manifest,before):
        self.root=root;self.manifest=manifest;self.before=before;self.until=time.monotonic()+8.5
        self.cuda=C.WinDLL('nvcuda.dll') if os.name=='nt' else C.CDLL('libcuda.so.1')
        I,U,V=self.I,self.U,self.V
        dev=I();self.ctx=V();driver=I();major=I();minor=I()
        self.call('cuInit',[U],0);self.call('cuDeviceGet',[C.POINTER(I),I],C.byref(dev),0)
        self.call('cuDriverGetVersion',[C.POINTER(I)],C.byref(driver))
        for k,z in [(75,major),(76,minor)]:self.call('cuDeviceGetAttribute',[C.POINTER(I),I,I],C.byref(z),k,dev)
        self.target=f'sm_{major.value}{minor.value}';assert self.target in ('sm_61','sm_75','sm_80','sm_86')
        assert before['cc']==f'{major.value}.{minor.value}'
        self.driver=driver.value;self.call('cuCtxCreate_v2',[C.POINTER(V),U,I],C.byref(self.ctx),0,dev)
        self.mods={};self.live=[];self.peak_host=process_peak_rss_bytes()
        if self.peak_host>256*1024**2:
            self.call('cuCtxDestroy_v2',[self.V],self.ctx);raise RuntimeError('host peak exceeds 256MiB')
        self.inside=gpu_query()
        if self.inside['used_mib']-before['used_mib']>128 or self.inside['temp']>=65:
            self.call('cuCtxDestroy_v2',[self.V],self.ctx);raise RuntimeError('GPU context budget exceeded')
    def check(self):
        if time.monotonic()>self.until:raise TimeoutError('GPU qualification time budget')
        self.peak_host=max(self.peak_host,process_peak_rss_bytes())
        if self.peak_host>256*1024**2:raise RuntimeError('host peak >256MiB')
    def call(self,k,types,*args):
        g=getattr(self.cuda,k);g.argtypes=types;g.restype=self.I;rc=g(*args)
        if rc:raise RuntimeError(f'{k}: {rc}')
    def mod(self,w):
        self.check()
        if w not in self.mods:
            name=f'{self.target}-{w}.cubin';expected=self.manifest['files'][name]
            data=(self.root/name).read_bytes();assert len(data)==expected['bytes'] and hashlib.sha256(data).hexdigest()==expected['sha256']
            m=self.V();self.call('cuModuleLoadData',[C.POINTER(self.V),self.V],C.byref(m),C.create_string_buffer(data));self.mods[w]=m
        return self.mods[w]
    def allocate(self,arrays):
        self.check();q=self.S();total=self.S();self.call('cuMemGetInfo_v2',[C.POINTER(self.S),C.POINTER(self.S)],C.byref(q),C.byref(total))
        count=sum(4*len(x) for x in arrays)
        assert count<=min(64*1024**2,max(0,128-(self.inside['used_mib']-self.before['used_mib']))*1024**2) and count+256*1024**2<=q.value and not self.live
        ptr=[]
        for a in arrays:
            p=self.Q()
            if a:
                self.call('cuMemAlloc_v2',[C.POINTER(self.Q),self.S],C.byref(p),4*len(a));self.live.append(p)
                assert p.value and p.value%4==0 and p.value+4*len(a)<=2**64-1
            ptr.append(p)
        ranges=[(p.value,p.value+4*len(a)) for p,a in zip(ptr,arrays) if len(a)]
        assert all(max(a,c)>=min(b,d) for i,(a,b) in enumerate(ranges) for c,d in ranges[i+1:])
        return ptr
    def free(self):
        for p in self.live:self.call('cuMemFree_v2',[self.Q],p)
        self.live=[]
    def upload(self,ptr,arrays):
        for p,a in zip(ptr,arrays):
            if a:self.call('cuMemcpyHtoD_v2',[self.Q,self.V,self.S],p,C.create_string_buffer(a.tobytes()),len(a)*4)
    def download(self,ptr,arrays):
        out=[]
        for p,a in zip(ptr,arrays):
            z=array.array('f')
            if a:
                b=C.create_string_buffer(len(a)*4);self.call('cuMemcpyDtoH_v2',[self.V,self.Q,self.S],b,p,len(a)*4);z.frombytes(b.raw)
            out.append(z)
        return out
    def launch(self,w,name,blocks,args):
        self.check();assert w in (128,256) and 1<=blocks<=8388608
        fn=self.V();self.call('cuModuleGetFunction',[C.POINTER(self.V),self.V,C.c_char_p],C.byref(fn),self.mod(w),name.encode())
        pp=(self.V*len(args))(*[C.cast(C.byref(x),self.V) for x in args])
        U,V=self.U,self.V
        self.call('cuLaunchKernel',[V,U,U,U,U,U,U,U,V,C.POINTER(V),C.POINTER(V)],fn,blocks,1,1,w,1,1,0,None,pp,None)
    def sync(self):self.call('cuCtxSynchronize',[]);self.check()
    def step(self,w,kind,ptr,n,r=0,c=0):
        ss=[C.c_float(x) for x in sc];U=self.U
        if kind=='dense':self.launch(w,f'adamw_dense_{w}',(n+w-1)//w,[*ptr,U(n),*ss])
        else:
            assert r*c==n and 0<r<=65536 and 0<c<=65536
            self.launch(w,f'moment_row_{w}',r,[ptr[1],ptr[3],U(r),U(c),ss[3]])
            self.launch(w,f'moment_col_{w}',c,[ptr[1],ptr[4],U(r),U(c),ss[3]])
            self.launch(w,f'moment_mean_{w}',1,[ptr[3],ptr[5],U(r)])
            self.launch(w,f'adamw_factored_{kind[-1]}_{w}',(n+w-1)//w,[*ptr,U(n),U(r),U(c),*ss])
        self.sync()
    def close(self):
        self.free()
        for m in self.mods.values():self.call('cuModuleUnload',[self.V],m)
        self.call('cuCtxDestroy_v2',[self.V],self.ctx)
def compare(actual,expected):
    rows=[]
    for i,(a,b) in enumerate(zip(actual,expected)):
        assert len(a)==len(b)
        ba,bb=a.tobytes(),b.tobytes()
        exact=sum(ba[j:j+4]==bb[j:j+4] for j in range(0,len(ba),4))
        maxerr=max((abs(x-y) for x,y in zip(a,b)),default=0.)
        rows.append({'array':i,'n':len(a),'exact':exact,'max_abs':maxerr})
        assert all(math.isfinite(x) for x in a)
        assert exact==len(a),rows
    return rows
def main():
    root=P(__file__).resolve().parent;m=json.loads((root/'GPU-MANIFEST.json').read_text())
    # CPU oracle prepared before opening any device context.
    cases=[]
    for w in (128,256):
        for kind,r,c,n,steps in [('dense',0,0,1,8),('dense',0,0,17,8),('dense',0,0,4096,8),('fact_m',11,17,187,8),('fact_n',11,17,187,8),('fact_m',31,131,4061,1),('fact_n',31,131,4061,1)]:
            initial=dense_fixture(n) if kind=='dense' else fact_fixture(r,c,kind=='fact_m')
            exp=clone(initial)
            for _ in range(steps):
                if kind=='dense':dense_ref(exp)
                else:factor_ref(exp,r,c,w,kind=='fact_m')
            cases.append((w,kind,r,c,n,steps,initial,exp))
    # Large timing fixture preallocated; correctness loops above are independent.
    n=65536;r=256;c=256
    perf={'dense':dense_fixture(n),'fact_m':fact_fixture(r,c,True),'fact_n':fact_fixture(r,c,False)}
    before=gpu_query();safe(before);gpu=GPU(root,m,before);rows=[];timings=[];start=time.monotonic()
    try:
        for w,kind,r0,c0,n0,steps,initial,exp in cases:
            ptr=gpu.allocate(initial);gpu.upload(ptr,initial)
            for _ in range(steps):gpu.step(w,kind,ptr,n0,r0,c0)
            rows.append({'w':w,'kind':kind,'n':n0,'steps':steps,'arrays':compare(gpu.download(ptr,initial),exp)})
            gpu.free()
        for w in (128,256):
            for kind,a in perf.items():
                ptr=gpu.allocate(a);gpu.upload(ptr,a);gpu.step(w,kind,ptr,n,r,c)
                resident=[];transfer=[]
                for _ in range(5):
                    gpu.upload(ptr,a);t=time.perf_counter_ns();gpu.step(w,kind,ptr,n,r,c);resident.append(time.perf_counter_ns()-t)
                    t=time.perf_counter_ns();gpu.upload(ptr,a);gpu.step(w,kind,ptr,n,r,c);gpu.download(ptr,a);transfer.append(time.perf_counter_ns()-t)
                timings.append({'width':w,'kind':kind,'n':n,'resident_ns':resident,'transfer_inclusive_ns':transfer,'resident_median_ns':statistics.median(resident),'transfer_median_ns':statistics.median(transfer),'explicit_alloc_bytes':sum(len(x)*4 for x in a)})
                gpu.free()
    finally:gpu.close()
    ctx_wall=time.monotonic()-start
    after=gpu_query()
    out={'status':'pass','target':gpu.target,'driver':gpu.driver,'before':before,'after':after,'gpu_context_wall_s':ctx_wall,'context_initial_gpu':gpu.inside,'peak_host_rss_bytes':process_peak_rss_bytes(),'post_gpu_idle':after['used_mib']<=128 and after['util']<=5 and after['temp']<65,'correctness':rows,'timing':timings}
    (root/'result.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
if __name__=='__main__':main()
