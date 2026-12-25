"""Synthetic numerical-simulator storage probe only. No clinical use or deployment.
Read-only baseline solver; candidate lossless sidecar, not a changed solver.
Run from pinned upstream/numerical_sim, with its isolated venv.
"""
import os,sys,json,hashlib,resource,math
import numpy as np
import warp as wp
from i4h_surgical import load_case,read_case

fields=('rec_tri','rec_tet','rec_verts')
float_fields=('rec_bary','rec_pen','rec_t','rec_normal')

def pack(array):
    if array.dtype!=np.int32:raise ValueError('dtype')
    if np.any(array < -1) or np.any(array > 65534):raise ValueError('u16 range')
    return np.where(array==-1,65535,array).astype(np.uint16)

def unpack(array):
    if array.dtype!=np.uint16:raise ValueError('dtype')
    x=array.astype(np.int32);x[x==65535]=-1;return x

def bytes_of(x):return int(x.size)*int(wp.types.type_size_in_bytes(x.dtype))

def arrays(obj):
    """Direct arrays exposed on systems and scene; unique addresses, no full heap traversal."""
    result={}
    for name,x in vars(obj).items():
        if isinstance(x,wp.array):result[name]=x
    return result

def sample(sim):
    by_id={};components={}
    for name,obj in [('scene',sim.scene),*(('system:'+s.id,s) for s in sim.systems)]:
        owned=arrays(obj);components[name]=sum(bytes_of(x) for x in owned.values())
        for field,x in owned.items():
            if not x.ptr:continue
            # Exact starting pointer only; some slices can overlap. This is an
            # inventory of visible arrays, NOT allocator total or disjointness proof.
            key=(str(x.device),int(x.ptr))
            n=bytes_of(x)
            if key not in by_id or by_id[key][0]<n:by_id[key]=(n,name+'.'+field)
    return {'component_logical_bytes':components,'same_start_deduplicated_logical_bytes':sum(v[0] for v in by_id.values()),'distinct_starts':len(by_id),'largest':sorted(by_id.values(),reverse=True)[:12]}

def main():
    wp.config.kernel_cache_dir=os.path.abspath('.warp-cache')
    cfg=read_case('coupled_poke_block',data=os.path.abspath('data'))
    cfg['instruments']['probe']['initial']['position']=[0,0,.015]
    sim=load_case(cfg,device='cpu',envs=1,data=os.path.abspath('data'));sim.prepare()
    ic=next(s for s in sim.systems if s.id=='instrument_control')
    con=next(s for s in sim.systems if hasattr(s,'rec_verts'))
    force=next(s for s in sim.systems if s.id=='tool_force')
    block=sim.scene.body('block')
    a=ic.actions.numpy().copy();a[0,0,3:7]=[0,0,0,1];a[0,0,7:]=0
    baseline={n:bytes_of(getattr(con,n)) for n in fields+float_fields+('record_count','record_overflow')}
    selected=sum(baseline[n] for n in fields);other=sum(baseline.values())-selected
    checks=0;active=0;invalid=0;contact_steps=0;overflows=0;max_count=0;values=[];statehash=hashlib.sha256();contacthash=hashlib.sha256()
    shape=con.rec_tri.shape;cap=shape[2]
    # Topology buffers whose consumers need integers; no material or FP state
    # is narrowed. Treat mutable live surface records as snapshots, not static.
    surface=next(s for s in sim.systems if s.id=='surface')
    names=('tets','tet_edges','face_tri','face_neighbor','tris0','tris','edges','tri_tet','tri_tet0')
    topo={name:getattr(surface,name) for name in names if hasattr(surface,name)}
    assert len(topo)>=7
    assert len({int(x.ptr) for x in topo.values()})==len(topo), 'alias among selected arrays'
    topology_baseline={name:bytes_of(x) for name,x in topo.items()}
    topo_ranges={name:[2147483647,-2147483648] for name in topo};topo_checks=0;topo_hash=hashlib.sha256();positions=[]
    for i,z in enumerate(np.r_[np.full(8,.015),np.linspace(.015,.066,35),np.full(8,.066),np.linspace(.066,.015,35),np.full(8,.015)]):
        a[0,0,:3]=[0,0,z];ic.actions.assign(a);sim.step()
        p=sim.scene.field('q',block).numpy()[0].copy();f=force.force.numpy()[0,0].copy();n=int(force.count.numpy()[0,0]);assert np.isfinite(p).all() and np.isfinite(f).all()
        positions.append(p)
        statehash.update(p.tobytes());statehash.update(f.tobytes());statehash.update(np.int32(n).tobytes());contact_steps+=int(n>0)
        counts=con.record_count.numpy().copy();overflows+=int(con.record_overflow.numpy().sum());max_count=max(max_count,int(counts.max()))
        valid=(np.arange(cap)[None,None,:]<np.minimum(counts[:,:,None],cap));active+=int(valid.sum())
        for name in fields:
            arr=getattr(con,name).numpy().copy();compact=pack(arr);re=unpack(compact)
            assert arr.tobytes()==re.tobytes(),name
            assert compact.nbytes*2==arr.nbytes
            # Actual allocated records including inactive/stale entries preserved.
            assert np.array_equal(arr[valid],re[valid]);checks+=arr.size
            values.append((int(arr.min()),int(arr.max())))
            contacthash.update(arr.tobytes());contacthash.update(re.tobytes())
        for name in float_fields:
            arr=getattr(con,name).numpy().copy();assert arr.dtype==np.float32
            assert arr.tobytes()==arr.copy().tobytes();contacthash.update(arr.tobytes())
        for name,x in topo.items():
            arr=x.numpy().copy();compact=pack(arr);re=unpack(compact)
            assert arr.tobytes()==re.tobytes() and compact.nbytes*2==arr.nbytes
            topo_checks+=arr.size;topo_hash.update(arr.tobytes());topo_hash.update(re.tobytes())
            rng=topo_ranges[name];rng[0]=min(rng[0],int(arr.min()));rng[1]=max(rng[1],int(arr.max()))
    for bad in (-2,65535,2147483647):
        try:pack(np.array([bad],dtype=np.int32));raise AssertionError('accepted invalid')
        except ValueError:invalid+=1
    edge=np.array([-1,0,1,65534],dtype=np.int32);assert np.array_equal(unpack(pack(edge)),edge)
    result=dict(scope='actual CPU synthetic baseline plus lossless candidate representation comparison; not integrated solver',steps=94,contact_steps=contact_steps,active_records=active,overflow_counter_sum=overflows,max_unclipped_count=max_count,record_capacity=cap,physical_state_sha256=statehash.hexdigest(),contact_receipt_sha256=contacthash.hexdigest(),index_words_roundtrip=checks,index_min=min(x[0] for x in values),index_max=max(x[1] for x in values),negative_rejected=invalid,field_baseline_bytes=baseline,selected_index_bytes=selected,selected_candidate_bytes=selected//2,whole_record_and_counts_baseline_bytes=selected+other,whole_record_and_counts_candidate_bytes=selected//2+other,visible_inventory=sample(sim),peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    old=np.load('../../probe_trace_live.npz')['positions']
    now=np.stack(positions);assert old.shape==now.shape
    result.update(topology_field_baseline_bytes=topology_baseline,topology_baseline_bytes=sum(topology_baseline.values()),topology_candidate_bytes=sum(topology_baseline.values())//2,topology_words_roundtrip=topo_checks,topology_ranges=topo_ranges,topology_receipt_sha256=topo_hash.hexdigest(),independent_prior_trace_bit_exact=old.tobytes()==now.tobytes(),independent_prior_trace_max_abs=float(np.max(np.abs(old-now))))
    print('COMPACT_RECEIPT='+json.dumps(result,sort_keys=True),flush=True)

if __name__=='__main__':main()
