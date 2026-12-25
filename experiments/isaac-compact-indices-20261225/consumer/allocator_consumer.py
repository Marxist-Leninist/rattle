"""Actual isolated CPU Warp allocation comparison, synthetic repeated geometry.
Not an entire solver or GPU memory estimate. Both kernels warmed identically.
"""
import os,sys,json,hashlib,gc,resource
import numpy as np
import warp as wp
from compact_consumer import rebuild_compact,rebuild_authored,bytes_of

def rss():return int(open('/proc/self/statm').read().split()[1])*os.sysconf('SC_PAGE_SIZE')

def run(mode,e,f):
    dev='cpu';variant=wp.array(np.arange(e,dtype=np.int32),device=dev);dirty=wp.zeros(e,dtype=wp.int32,device=dev);dirty.fill_(1)
    active=wp.zeros((e,1),dtype=wp.int32,device=dev);active.fill_(1)
    if mode=='compact':
        tri=wp.empty((e,f,3),dtype=wp.uint16,device=dev);tri.fill_(3)
        owner=wp.empty((e,f),dtype=wp.uint16,device=dev);owner.fill_(65535);kernel=rebuild_compact
    else:
        tri=wp.empty((e,f),dtype=wp.vec3i,device=dev);tri.fill_(wp.vec3i(3,3,3))
        owner=wp.empty((e,f),dtype=wp.int32,device=dev);owner.fill_(-1);kernel=rebuild_authored
    out=wp.empty((e,f),dtype=wp.vec3i,device=dev);own=wp.empty((e,f),dtype=wp.int32,device=dev);counts=wp.empty((e,1),dtype=wp.int32,device=dev)
    wp.launch(kernel,dim=(e,f),inputs=[dirty,variant,active,tri,owner],outputs=[out,own,counts],device=dev)
    wp.synchronize()
    return tri,owner,dirty,variant,active,out,own,counts

def main():
    mode=sys.argv[1];assert mode in ('wide','compact')
    wp.config.kernel_cache_dir=os.path.abspath('.warp-cache')
    for m in ('wide','compact'):
        x=run(m,1,1);del x
    gc.collect();before=rss()
    items=run(mode,2048,384);after=rss()
    a,b=items[:2];out,own,counts=items[-3:]
    assert np.all(out.numpy()==3) and np.all(own.numpy()==-1) and np.all(counts.numpy()==0)
    h=hashlib.sha256();h.update(out.numpy().tobytes());h.update(own.numpy().tobytes());h.update(counts.numpy().tobytes())
    print('ALLOC_RECEIPT='+json.dumps(dict(mode=mode,rows=2048*384,input_logical_bytes=bytes_of(a)+bytes_of(b),input_capacity_bytes=int(a.capacity)+int(b.capacity),all_buffer_logical_bytes=sum(bytes_of(x) for x in items),rss_before_bytes=before,rss_after_bytes=after,rss_delta_bytes=after-before,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,output_sha256=h.hexdigest()),sort_keys=True))

if __name__=='__main__':main()
