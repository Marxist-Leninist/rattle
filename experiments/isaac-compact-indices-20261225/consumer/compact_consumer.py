"""Independent synthetic CPU Warp consumer test of compact topology inputs.
Derived from NVIDIA Isaac for Healthcare surface rebuild kernel (Apache-2.0),
pin fbbf6cf84f4babd663cae0b77aa2d46e5d02acaf. No clinical use.
"""
import os,json,hashlib,resource
import numpy as np
import warp as wp
from i4h_surgical import read_case,load_case
from i4h_physics.systems.mechanics.surface import rebuild_authored
import i4h_physics.systems.mechanics.surface as surface_module
from compact_probe import pack,unpack,bytes_of

@wp.kernel
def rebuild_compact(dirty:wp.array(dtype=wp.int32),variant:wp.array(dtype=wp.int32),active:wp.array2d(dtype=wp.int32),
                    authored:wp.array3d(dtype=wp.uint16),owners:wp.array2d(dtype=wp.uint16),
                    out:wp.array2d(dtype=wp.vec3i),outowners:wp.array2d(dtype=wp.int32),counts:wp.array2d(dtype=wp.int32)):
    env,f=wp.tid()
    if dirty[env]==0:return
    if f<counts.shape[1]:counts[env,f]=0
    v=variant[env]
    a=wp.int32(authored[v,f,0]);b=wp.int32(authored[v,f,1]);c=wp.int32(authored[v,f,2]);raw=wp.int32(owners[v,f])
    owner=raw
    if raw==65535:owner=-1
    if owner>=0 and active[env,owner]==0:b=a;c=a;owner=-1
    out[env,f]=wp.vec3i(a,b,c);outowners[env,f]=owner

def select(tris,owners,particle_count,tet_count):
    """Source-binding: triangle indices never negative; ownership -1 sentinel.
    Wide path preserves exact values if a valid index exceeds compact domain.
    Invalid geometry rejects, not merely falls back.
    """
    if tris.dtype!=np.int32 or owners.dtype!=np.int32 or tris.ndim!=3 or tris.shape[-1]!=3 or tris.shape[:2]!=owners.shape:raise ValueError('geometry')
    if particle_count<=0 or tet_count<=0 or np.any(tris<0) or np.any(tris>=particle_count) or np.any(owners < -1) or np.any(owners>=tet_count):raise ValueError('domain')
    if particle_count>65535 or tet_count>65535 or np.any(tris>65534) or np.any(owners>65534):return 'wide',tris,owners
    return 'compact',pack(tris),pack(owners)

def launch(kernel,dirty,variant,active,tri,owner,seed_out,seed_owners,seed_counts):
    out=wp.array(seed_out,dtype=wp.vec3i,device='cpu');own=wp.array(seed_owners,dtype=wp.int32,device='cpu');counts=wp.array(seed_counts,dtype=wp.int32,device='cpu')
    wp.launch(kernel,dim=seed_owners.shape,inputs=[dirty,variant,active,tri,owner],outputs=[out,own,counts],device='cpu')
    return out.numpy(),own.numpy(),counts.numpy()

def verify_outputs(a,b):
    for x,y in zip(a,b):assert x.tobytes()==y.tobytes()
    return sum(x.size for x in a)

def main():
    wp.config.kernel_cache_dir=os.path.abspath('.warp-cache')
    cfg=read_case('coupled_poke_block',data=os.path.abspath('data'));cfg['instruments']['probe']['initial']['position']=[0,0,.015]
    sim=load_case(cfg,device='cpu',envs=1,data=os.path.abspath('data'))
    sf=next(s for s in sim.systems if s.id=='surface');ta=sf.tris0.numpy().copy();oa=sf.tri_tet0.numpy().copy()
    mode,ct,co=select(ta,oa,sf.body.count,sf.active.shape[1]);assert mode=='compact'
    ctri=wp.array(ct,dtype=wp.uint16,device='cpu');cown=wp.array(co,dtype=wp.uint16,device='cpu')
    assert ctri.shape==ta.shape and cown.shape==oa.shape
    assert np.array_equal(unpack(ctri.numpy()),ta) and np.array_equal(unpack(cown.numpy()),oa)
    # Direct actual original-vs-compact kernel, independent dirty/active masks.
    rng=np.random.default_rng(20261225);words=0;fixtures=0;original=sf.active.numpy().copy();v=sf.variant.numpy().copy()
    so=sf.tris.numpy().copy();sown=sf.tri_tet.numpy().copy();sc=sf.cut_count.numpy().copy()
    for i in range(48):
        mask=np.ones_like(original) if i==0 else np.zeros_like(original) if i==1 else rng.integers(0,2,original.shape,dtype=np.int32)
        di=wp.array(np.array([i%3!=2],dtype=np.int32),device='cpu');va=wp.array(v,dtype=wp.int32,device='cpu');ac=wp.array(mask,dtype=wp.int32,device='cpu')
        a=launch(rebuild_authored,di,va,ac,sf.tris0,sf.tri_tet0,so,sown,sc);b=launch(rebuild_compact,di,va,ac,ctri,cown,so,sown,sc)
        words+=verify_outputs(a,b);fixtures+=1
    # Valid large-domain wide fallback and invalid-domain rejection; never allocate large mesh.
    wide,t,o=select(np.array([[[1,2,65535]]],dtype=np.int32),np.array([[65535]],dtype=np.int32),65536,65536)
    assert wide=='wide' and t.dtype==np.int32 and o.dtype==np.int32
    invalid=0
    for t,o in ((np.array([[[-1,1,2]]],np.int32),np.array([[0]],np.int32)),(np.array([[[1,2,3]]],np.int32),np.array([[-2]],np.int32)),(np.array([[[1,2,5]]],np.int32),np.array([[0]],np.int32))):
        try:select(t,o,5,5);raise AssertionError('invalid accepted')
        except ValueError:invalid+=1
    # Real simulator: intercept this single consumer only, without replacing
    # Newton storage or changing other kernel ABI. Force a normal refresh when
    # no topology change; equivalent reference is separately checked above.
    original_step=surface_module.Surface.step_end;calls=0
    def compact_step(self,scene,dt):
        nonlocal calls
        assert self is sf
        # Keep original model identity and arrays for all other consumers.
        assert self.tris0.numpy().tobytes()==ta.tobytes() and self.tri_tet0.numpy().tobytes()==oa.tobytes()
        E,F=self.tris.shape;T=self.tets.shape[1]
        self.dirty.fill_(1) # synthetic no-cut refresh, independently validated
        wp.launch(rebuild_compact,dim=(E,F),inputs=[self.dirty,self.variant,self.active,ctri,cown],outputs=[self.tris,self.tri_tet,self.cut_count],device=scene.device)
        if T:wp.launch(surface_module.emit_cut_faces,dim=(E,T,4),inputs=[self.dirty,self.variant,self.active,self.tets,self.tet_part,self.face_neighbor,self.face_tri,self.tri_tet0,self.cut_start,self.cut_capacity],outputs=[self.tris,self.tri_tet,self.cut_count,self.overflow],device=scene.device)
        self.dirty.zero_();calls+=1
    surface_module.Surface.step_end=compact_step
    try:
        sim.prepare();ic=next(s for s in sim.systems if s.id=='instrument_control');force=next(s for s in sim.systems if s.id=='tool_force');block=sim.scene.body('block')
        a=ic.actions.numpy().copy();a[0,0,3:7]=[0,0,0,1];a[0,0,7:]=0;rows=[];contacts=[];forces=[];zs=[]
        for z in np.r_[np.full(8,.015),np.linspace(.015,.066,35),np.full(8,.066),np.linspace(.066,.015,35),np.full(8,.015)]:
            a[0,0,:3]=[0,0,z];ic.actions.assign(a);sim.step()
            rows.append(sim.scene.field('q',block).numpy()[0].copy());contacts.append(int(force.count.numpy()[0,0]));forces.append(float(np.linalg.norm(force.force.numpy()[0,0])));zs.append(float(ic.root.numpy()[0,0,2]))
    finally:surface_module.Surface.step_end=original_step
    old=np.load('../../probe_trace_live.npz');positions=np.stack(rows)
    assert positions.tobytes()==old['positions'].tobytes()
    assert np.array_equal(contacts,old['contacts']) and np.array_equal(forces,old['force']) and np.array_equal(zs,old['probe_z'])
    assert calls==94
    print('CONSUMER_RECEIPT='+json.dumps(dict(scope='actual compact Warp read consumer in synthetic CPU solver; original storage retained',fixtures=fixtures,fixture_words=words,refresh_calls=calls,trace_positions=positions.size,trace_all_exact=True,wide_fallback=True,invalid_rejected=invalid,compact_alloc_bytes=bytes_of(ctri)+bytes_of(cown),wide_input_alloc_bytes=bytes_of(sf.tris0)+bytes_of(sf.tri_tet0),peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,trace_sha256=hashlib.sha256(positions.tobytes()).hexdigest()),sort_keys=True))

if __name__=='__main__':main()
