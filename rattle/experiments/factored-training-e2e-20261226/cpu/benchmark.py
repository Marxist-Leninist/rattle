#!/usr/bin/env python3
"""Matched complete training-loop benchmark; native FFI remains --unproved."""
import os, sys, time, argparse, ctypes as C, hashlib, json, math
import resource, platform, statistics, traceback, io, contextlib
from pathlib import Path
START=time.perf_counter(); CPU_START=time.process_time()
ROOT=Path(__file__).resolve().parent
ARMS=("numpy_rattle","numpy_c","native_rattle","native_c")
THREADS=("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS",
         "BLIS_NUM_THREADS","GOTO_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS")
for key in THREADS: os.environ[key]="1"
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--steps",type=int,default=768)
parser.add_argument("--block",type=int,default=64)
parser.add_argument("--seeds",type=int,nargs="+",default=[26321,26322,26323])
parser.add_argument("--out",type=Path,required=True)
parser.add_argument("--cpu",type=int,default=12)
args=parser.parse_args()
if args.steps<2 or args.block<1 or len(set(args.seeds))!=len(args.seeds):
    parser.error("Need steps>=2, block>=1, and unique seeds.")
initial_affinity=sorted(os.sched_getaffinity(0))
if args.cpu not in initial_affinity: raise RuntimeError(("CPU unavailable",args.cpu,initial_affinity))
os.sched_setaffinity(0,{args.cpu})
OUT=args.out.expanduser().resolve(); OUT.mkdir(parents=True,exist_ok=False)
os.chdir(OUT)
import numpy as np
import base as b
assert (b.B,b.T,b.W,b.V)==(8,64,256,256)
F32=C.POINTER(C.c_float); I32=C.POINTER(C.c_int32); F=np.float32
fp=lambda x:x.ctypes.data_as(F32); ip=lambda x:x.ctypes.data_as(I32)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
LR=.003; WARMUP=4
SPECS={
 "factor_rattle":(Path(os.environ.get("RATTLE_FACTOR_LIBRARY",str(ROOT/"runtime/librattle_factor.so"))),"factor_update","917999be042799979b08123f19df3bb44a8ae898d9d75c48d24b45d9eb1d1321"),
 "factor_c":(ROOT/"control/libc_factor_pairrows.so","factor_c_pairrows","73edcd38451b1be1b752148709e5b5c740ae49e40c34e7b33ba416db1832169c"),
 "scatter_rattle":(ROOT/"native/librattle_scatter.so","embedding_scatter","a42b5933ca2dbce25e1e43dc9151774acba1d7db88940d9be2b3e6b74cf6a258"),
 "scatter_c":(ROOT/"native/libc_scatter.so","embedding_scatter","2428999d409748e56c56b476ac8ed0ebf5aec652953761cbdadde620d2637558"),
 "bias_rattle":(Path(os.environ.get("RATTLE_BIAS_LIBRARY",str(ROOT/"runtime/librattle_adamw.so"))),"rattle_adamw_fused","bb6460b3c0eb5b22e3fcfe6d4f72562ee84fa7f39f9a59c5cb4c373f6616b731"),
}
handles={}; FUN={}
for name,(path,symbol,expected) in SPECS.items():
    assert sha(path)==expected,(name,"hash")
    handles[name]=C.CDLL(str(path.resolve())); fun=getattr(handles[name],symbol)
    if name.startswith("factor"): fun.argtypes=[F32]*6+[C.c_uint64]*2+[C.c_float]*7
    elif name.startswith("scatter"): fun.argtypes=[F32,F32,I32]+[C.c_uint64]*3
    else: fun.argtypes=[F32]*4+[C.c_uint64]+[C.c_float]*7
    fun.restype=C.c_uint64; FUN[name]=fun
def make_scatter(fun):
    def scatter(dst,ids,values):
        ii=np.ascontiguousarray(ids,dtype=np.int32)
        vv=np.ascontiguousarray(values,dtype=np.float32)
        assert dst.ndim==2 and dst.dtype==F and dst.flags.c_contiguous
        assert ii.ndim==1 and vv.shape==(ii.size,dst.shape[1])
        assert np.isfinite(dst).all() and np.isfinite(vv).all()
        assert (ii>=0).all() and (ii<dst.shape[0]).all()
        assert not np.shares_memory(dst,vv) and not np.shares_memory(dst,ii)
        if fun is None: np.add.at(dst,ii,vv)
        else: assert fun(fp(dst),fp(vv),ip(ii),ii.size,*dst.shape)==vv.size
    return scatter
SCATTER={a:make_scatter(None if a.startswith("numpy") else FUN["scatter_c" if a.endswith("_c") else "scatter_rattle"]) for a in ARMS}
class State:
    def __init__(self,arm,seed):
        self.arm,self.seed,self.step=arm,seed,0
        self.p=b.init(seed); self.m={k:np.zeros_like(x) for k,x in self.p.items()}
        self.v={}; self.scratch={}
        for k,x in self.p.items():
            if x.ndim==2 and sum(x.shape)<x.size:
                self.v[k+"_row"]=np.zeros(x.shape[0],F); self.v[k+"_col"]=np.zeros(x.shape[1],F)
                self.scratch[k]=np.zeros(x.shape[1],F)
            else: self.v[k]=np.zeros_like(x)
        self.rng=np.random.default_rng(seed+414); self.losses=[]
        self.factor=FUN["factor_c" if arm.endswith("_c") else "factor_rattle"]
    def groups(self): return (("p",self.p),("m",self.m),("v",self.v),("scratch",self.scratch))
    def memory(self):
        return dict(parameters=sum(x.size for x in self.p.values()),
          parameter_bytes=sum(x.nbytes for x in self.p.values()),
          optimizer_state_bytes=sum(x.nbytes for x in [*self.m.values(),*self.v.values()]),
          scratch_bytes=sum(x.nbytes for x in self.scratch.values()))
def update(s,g):
    for k,x in s.p.items():
        gg=np.ascontiguousarray(g[k],dtype=F)
        assert np.isfinite(gg).all() and np.isfinite(x).all()
        sc=[float(F(z)) for z in (LR,.01 if k!="bias" else 0,.9,.999,1-.9**s.step,1-.999**s.step,1e-8)]
        if k in s.scratch:
            row,col,work=s.v[k+"_row"],s.v[k+"_col"],s.scratch[k]
            assert all(np.isfinite(z).all() for z in (row,col,s.m[k]))
            assert (row>=0).all() and (col>=0).all()
            rc=s.factor(fp(x),fp(gg),fp(s.m[k]),fp(row),fp(col),fp(work),*x.shape,*sc)
        else:
            var=s.v[k]; assert np.isfinite(var).all() and (var>=0).all()
            rc=FUN["bias_rattle"](fp(x),fp(gg),fp(s.m[k]),fp(var),x.size,*sc)
        assert rc==x.size,(s.arm,k,rc)
def run_block(s,count):
    b.embedding_scatter_add=SCATTER[s.arm]
    first=s.step; opt=0.; cp=time.process_time(); wall=time.perf_counter()
    for _ in range(count):
        a=b.batch(s.rng); loss,g=b.forward(s.p,a,True); s.step+=1
        st=time.perf_counter(); update(s,g); opt+=time.perf_counter()-st
        assert np.isfinite(loss); s.losses.append(loss)
    seconds=time.perf_counter()-wall; cpu=time.process_time()-cp
    return dict(arm=s.arm,seed=s.seed,start_step=first,end_step=s.step,steps=count,
        target_bytes=count*b.B*b.T,wall_seconds=seconds,cpu_seconds=cpu,optimizer_seconds=opt)
def rng_text(s): return json.dumps(s.rng.bit_generator.state,sort_keys=True,separators=(",",":"))
def equal(ref,got):
    assert ref.seed==got.seed and ref.step==got.step
    words=0
    for (name,a),(name2,z) in zip(ref.groups(),got.groups()):
        assert name==name2 and list(a)==list(z)
        for k,x in a.items():
            y=z[k]; assert x.shape==y.shape and x.dtype==y.dtype
            assert np.array_equal(x.view(np.uint32),y.view(np.uint32)),("state",got.arm,got.seed,got.step,name,k)
            words+=x.size
    x=np.asarray(ref.losses,np.float64); y=np.asarray(got.losses,np.float64)
    assert np.array_equal(x.view(np.uint64),y.view(np.uint64)),("loss trace",got.arm,got.step)
    assert rng_text(ref)==rng_text(got),("RNG",got.arm,got.step)
    return words
def digest(s):
    h=hashlib.sha256()
    for name,group in s.groups():
        for k,x in group.items():
            h.update(json.dumps([name,k,x.shape,x.dtype.str],separators=(",",":")).encode())
            h.update(x.tobytes())
    h.update(rng_text(s).encode()); h.update(str(s.step).encode())
    h.update(np.asarray(s.losses,np.float64).tobytes())
    return h.hexdigest()
def save_checkpoint(path,s):
    arrays={}; keys={}
    for name,group in s.groups():
        keys[name]=list(group)
        for k,x in group.items(): arrays[name+"__"+k]=x
    meta=dict(version=1,source_arm=s.arm,seed=s.seed,step=s.step,lr=LR,
        model=[b.B,b.T,b.W,b.V],group_keys=keys,rng=s.rng.bit_generator.state,
        corpus_sha256=b.sha(b.manifest_bytes))
    with path.open("xb") as out:
        np.savez(out,**arrays,metadata=np.array(json.dumps(meta,sort_keys=True)),
            losses=np.asarray(s.losses,np.float64))
    return sha(path)
def restore_checkpoint(path,arm):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        assert meta["version"]==1 and meta["lr"]==LR and meta["model"]==[b.B,b.T,b.W,b.V]
        assert meta["corpus_sha256"]==b.sha(b.manifest_bytes)
        s=State(arm,meta["seed"])
        for name in ("p","m","v","scratch"):
            setattr(s,name,{k:np.array(z[name+"__"+k],dtype=F,order="C",copy=True)
                for k in meta["group_keys"][name]})
        s.rng=np.random.default_rng(); s.rng.bit_generator.state=meta["rng"]
        s.step=meta["step"]; s.losses=np.array(z["losses"],np.float64,copy=True).tolist()
        return s
def fresh_check(new,old,ref):
    count=0
    for (_,a),(_,z),(_,r) in zip(new.groups(),old.groups(),ref.groups()):
        for k,x in a.items():
            assert x is not z[k] and x is not r[k]
            assert not np.shares_memory(x,z[k]) and not np.shares_memory(x,r[k])
            count+=1
    assert new.rng is not old.rng and new.rng is not ref.rng
    return count
def write_json(path,obj):
    with path.open("x") as out:
        json.dump(obj,out,indent=2,sort_keys=True); out.write("\n")
def append_json(path,obj):
    with path.open("a") as out:
        out.write(json.dumps(obj,sort_keys=True)+"\n"); out.flush()
def emit(obj):
    append_json(OUT/"progress.jsonl",obj); print(json.dumps(obj,sort_keys=True),flush=True)
def cpu_info():
    for block in Path("/proc/cpuinfo").read_text().strip().split("\n\n"):
        item={k.strip():v.strip() for k,v in (l.split(":",1) for l in block.splitlines() if ":" in l)}
        if item.get("processor")==str(args.cpu): return item
    return {}
def make_manifest():
    try:
        from threadpoolctl import threadpool_info
        pools=threadpool_info()
        assert all(p.get("num_threads")==1 for p in pools if p.get("user_api") in ("blas","openmp"))
    except ImportError: pools=[{"status":"threadpoolctl absent; pre-import thread variables are 1"}]
    cfg=io.StringIO()
    with contextlib.redirect_stdout(cfg): np.__config__.show()
    specimen=State("numpy_rattle",args.seeds[0])
    assert specimen.memory()["parameters"]==393472
    files=("benchmark.py","base.py","native/scatter.rt","native/scatter.c",
        "native/build.sh","native/verification.json","control/factor_pairrows.c",
        "control/build_control.sh","control/verification.json")
    return dict(schema=1,steps=args.steps,block=args.block,seeds=args.seeds,lr=LR,
        warmup_steps_per_arm_per_seed=WARMUP,checkpoint_step=args.steps//2,
        arms={
          "numpy_rattle":{"scatter":"numpy.add.at","factor":"Rattle paired rows"},
          "numpy_c":{"scatter":"numpy.add.at","factor":"C paired rows"},
          "native_rattle":{"scatter":"Rattle token-ordered","factor":"Rattle paired rows"},
          "native_c":{"scatter":"C token-ordered","factor":"C paired rows"}},
        common_bias="Pinned Rattle fused AdamW for every arm",
        model=dict(parameters=393472,batch=b.B,sequence=b.T,width=b.W,vocabulary=b.V),
        memory_per_arm=specimen.memory(),cpu=args.cpu,initial_affinity=initial_affinity,
        effective_affinity=sorted(os.sched_getaffinity(0)),cpu_info=cpu_info(),
        thread_environment={k:os.environ[k] for k in THREADS},threadpools=pools,
        numpy_config=cfg.getvalue(),platform=platform.platform(),python=sys.version,numpy=np.__version__,
        source_sha256={p:sha(ROOT/p) for p in files},
        binaries={k:dict(path=str(p.resolve()),symbol=s,sha256=h) for k,(p,s,h) in SPECS.items()},
        corpus_sha256=b.sha(b.manifest_bytes),
        corpus_document_counts={d:{s:len(v) for s,v in splits.items()} for d,splits in b.corpus.items()},
        counterbalance="Four-arm order rotates by (block index + seed index) modulo four",
        timing_scope="Block wall and process CPU from batch preparation through forward, backward, identical Python packing/finite scans and optimizer. Excludes warmup, evaluation, hashing, checkpoints and comparisons.",
        memory_scope="One process holds all four states. Peak RSS is suite-wide, never per-arm.",
        proof_scope="Empirical native and complete-trainer parity. Raw-pointer native links retain --unproved; FFI, compiler, floating-point semantics and whole trainer are not formally proved.",
        quality_scope="Exact implementation substitution for a fixed 393472-parameter byte model; no architecture or production-scale quality claim.",
        loadavg_start=os.getloadavg())
def main():
    manifest=make_manifest(); write_json(OUT/"manifest.json",manifest)
    heldout=b.evset("test"); seed_results=[]; raw_blocks=[]; all_words=0
    emit(dict(event="started",steps=args.steps,seeds=args.seeds,cpu=args.cpu))
    for seed_index,seed in enumerate(args.seeds):
        warm={a:State(a,seed) for a in ARMS}
        for arm in ARMS: run_block(warm[arm],WARMUP)
        for arm in ARMS[1:]: equal(warm[ARMS[0]],warm[arm])
        del warm
        states={a:State(a,seed) for a in ARMS}
        assert all(s.step==0 and not s.losses for s in states.values())
        for arm in ARMS[1:]: equal(states[ARMS[0]],states[arm])
        by_arm={a:[] for a in ARMS}; checkpoint=None; done=0; block_index=0
        resume_step=args.steps//2
        while done<args.steps:
            end=min(done+args.block,args.steps)
            if done<resume_step<end: end=resume_step
            rotation=(block_index+seed_index)%len(ARMS)
            order=ARMS[rotation:]+ARMS[:rotation]; rows=[]
            for position,arm in enumerate(order):
                row=run_block(states[arm],end-done)
                row.update(block_index=block_index,order_position=position)
                by_arm[arm].append(row); raw_blocks.append(row); rows.append(row)
            words=sum(equal(states[ARMS[0]],states[a]) for a in ARMS[1:]); all_words+=words
            common=digest(states[ARMS[0]])
            for row in rows: append_json(OUT/"blocks.jsonl",row)
            emit(dict(event="block_passed",seed=seed,block_index=block_index,start_step=done,
                end_step=end,order=list(order),wall_seconds={r["arm"]:r["wall_seconds"] for r in rows},
                cpu_seconds={r["arm"]:r["cpu_seconds"] for r in rows},exact_state_words=words,
                full_loss_traces_match=True,rng_states_match=True,common_state_sha256=common))
            done=end
            if done==resume_step:
                baseline=states["numpy_rattle"]
                identities={name:{k:id(x) for k,x in g.items()} for name,g in baseline.groups()}
                path=OUT/f"checkpoint-mid-seed-{seed}.npz"; cksha=save_checkpoint(path,baseline)
                fresh={}
                for arm in ARMS[1:]:
                    previous=states[arm]; restored=restore_checkpoint(path,arm)
                    equal(baseline,restored); fresh[arm]=fresh_check(restored,previous,baseline)
                    states[arm]=restored
                del previous,restored
                assert states["numpy_rattle"] is baseline
                assert identities=={name:{k:id(x) for k,x in g.items()} for name,g in baseline.groups()}
                checkpoint=dict(step=done,file=path.name,sha256=cksha,baseline_uninterrupted=True,
                    restored_arms=list(ARMS[1:]),fresh_arrays_per_arm=fresh,
                    state_and_rng_equal_immediately_after_restore=True)
                emit(dict(event="checkpoint_restored",seed=seed,**checkpoint))
            block_index+=1
        assert checkpoint is not None
        scores={a:b.score(states[a].p,heldout) for a in ARMS}
        for arm in ARMS:
            equal(states[ARMS[0]],states[arm])
            assert list(scores[arm])==list(scores[ARMS[0]])
            x=np.asarray(list(scores[arm].values()),np.float64)
            y=np.asarray(list(scores[ARMS[0]].values()),np.float64)
            assert np.isfinite(x).all() and np.array_equal(x.view(np.uint64),y.view(np.uint64))
        final=OUT/f"checkpoint-final-native-rattle-seed-{seed}.npz"
        final_sha=save_checkpoint(final,states["native_rattle"])
        readback=restore_checkpoint(final,"native_rattle")
        equal(states["native_rattle"],readback); del readback
        arms={}
        for arm in ARMS:
            rows=by_arm[arm]; seconds=sum(r["wall_seconds"] for r in rows); state=states[arm]
            arms[arm]=dict(**state.memory(),steps=state.step,target_bytes=state.step*b.B*b.T,
                training_loop_seconds=seconds,training_loop_cpu_seconds=sum(r["cpu_seconds"] for r in rows),
                optimizer_seconds=sum(r["optimizer_seconds"] for r in rows),
                bytes_per_second=state.step*b.B*b.T/seconds,state_sha256=digest(state),
                heldout_bpb=scores[arm],loss_trace_nats=state.losses,blocks=rows)
        result=dict(seed=seed,correctness="pass",arms=arms,
            checkpoint_continuation=dict(**checkpoint,continued_exactly_through_step=args.steps),
            final_native_rattle_checkpoint=dict(file=final.name,sha256=final_sha,fresh_readback_exact=True),
            loadavg_after=os.getloadavg())
        write_json(OUT/f"seed-{seed}.json",result); seed_results.append(result)
        emit(dict(event="seed_passed",seed=seed,
            training_loop_seconds={a:arms[a]["training_loop_seconds"] for a in ARMS},
            heldout_bpb=scores["numpy_rattle"],final_state_sha256=arms["numpy_rattle"]["state_sha256"]))
        del states,baseline,state
    gm={a:math.exp(statistics.fmean(math.log(r["arms"][a]["bytes_per_second"]) for r in seed_results)) for a in ARMS}
    best=max(gm.values()); ordered=sorted(ARMS,key=lambda a:gm[a],reverse=True)
    ranking=[dict(rank=i+1,arm=a,index=100*gm[a]/best,geomean_bytes_per_second=gm[a],
        speedup_vs_numpy_rattle=gm[a]/gm["numpy_rattle"],
        per_seed_training_loop_seconds={str(r["seed"]):r["arms"][a]["training_loop_seconds"] for r in seed_results})
        for i,a in enumerate(ordered)]
    ratios=[]
    for result in seed_results:
        for c,r in zip(result["arms"]["native_c"]["blocks"],result["arms"]["native_rattle"]["blocks"]):
            assert (c["start_step"],c["end_step"])==(r["start_step"],r["end_step"])
            ratios.append(c["wall_seconds"]/r["wall_seconds"])
    median=statistics.median(ratios)
    summary=dict(status="pass",
        correctness_gate="All scored block states, full loss traces, RNG states, held-out scores and checkpoint continuations match bitwise.",
        combined_index_definition="Geometric mean complete-training-loop throughput over seeds; best eligible arm normalized to 100.",
        ranking=ranking,exact_state_words_compared_at_scored_block_boundaries=all_words,
        native_bundle_c_time_over_rattle_time=dict(
            geomean_over_seed_totals=gm["native_rattle"]/gm["native_c"],
            paired_block_ratio_median=median,paired_block_ratio_min=min(ratios),
            paired_block_ratio_max=max(ratios),
            paired_block_ratio_median_absolute_deviation=statistics.median(abs(x-median) for x in ratios),
            interpretation="Above 1 favors Rattle. Raw rank does not establish that a difference exceeds observed timing noise."),
        whole_suite_wall_seconds=time.perf_counter()-START,
        whole_suite_process_cpu_seconds=time.process_time()-CPU_START,
        shared_process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_rss_scope="Shared process suite peak including simultaneous states, imports, warmup, evaluation and checkpoint work; not per-arm.",
        manifest_file="manifest.json",raw_blocks_file="blocks.jsonl",
        seed_result_files=[f"seed-{s}.json" for s in args.seeds],proof_scope=manifest["proof_scope"])
    write_json(OUT/"summary.json",summary)
    write_json(OUT/"results.json",dict(summary=summary,seeds=seed_results,blocks=raw_blocks))
    emit(dict(event="complete",status="pass",ranking=ranking,
        whole_suite_wall_seconds=summary["whole_suite_wall_seconds"]))
try:
    main()
except Exception as exc:
    failure=dict(status="failed",error=repr(exc),traceback=traceback.format_exc())
    if not (OUT/"failure.json").exists(): write_json(OUT/"failure.json",failure)
    print(json.dumps(failure),file=sys.stderr,flush=True)
    raise



