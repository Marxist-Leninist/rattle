#!/usr/bin/env python3
"""Fixed two-proposal native GEMM family. Generates PTX; never executes CUDA."""
import ast, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def ptx(threads):
    assert threads in (128,256)
    return f'''.version 8.0
.target sm_75
.address_size 64
.visible .entry rattle_bgemm_b{threads}(
 .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
 .param .u32 p_batch, .param .u32 p_m, .param .u32 p_k, .param .u32 p_n,
 .param .u32 p_ta, .param .u32 p_tb
)
.reqntid {threads}, 1, 1
{{
 .reg .u32 %ltid,%cta,%i,%batch,%m,%k,%n,%ta,%tb,%mn,%total,%row,%col,%bi,%q,%t,%mk,%kn,%ao,%bo,%a0,%a1,%b0,%b1;
 .reg .u64 %ap,%bp,%cp,%ab,%bb,%cb,%addr_a,%addr_b,%addr_c;
 .reg .f32 %av,%bv,%acc;
 .reg .pred %bad,%pa,%pb,%end;
 ld.param.u32 %batch,[p_batch]; ld.param.u32 %m,[p_m]; ld.param.u32 %k,[p_k]; ld.param.u32 %n,[p_n];
 ld.param.u32 %ta,[p_ta]; ld.param.u32 %tb,[p_tb];
 setp.lt.u32 %bad,%batch,1; @%bad bra EXIT;
 setp.gt.u32 %bad,%batch,8; @%bad bra EXIT;
 setp.lt.u32 %bad,%m,1; @%bad bra EXIT;
 setp.gt.u32 %bad,%m,128; @%bad bra EXIT;
 setp.lt.u32 %bad,%k,1; @%bad bra EXIT;
 setp.gt.u32 %bad,%k,128; @%bad bra EXIT;
 setp.lt.u32 %bad,%n,1; @%bad bra EXIT;
 setp.gt.u32 %bad,%n,128; @%bad bra EXIT;
 setp.gt.u32 %bad,%ta,1; @%bad bra EXIT;
 setp.gt.u32 %bad,%tb,1; @%bad bra EXIT;
 mov.u32 %ltid,%tid.x; mov.u32 %cta,%ctaid.x;
 mad.lo.u32 %i,%cta,{threads},%ltid;
 mul.lo.u32 %mn,%m,%n; mul.lo.u32 %total,%batch,%mn;
 setp.ge.u32 %bad,%i,%total; @%bad bra EXIT;
 rem.u32 %col,%i,%n; div.u32 %q,%i,%n;
 rem.u32 %row,%q,%m; div.u32 %bi,%q,%m;
 mul.lo.u32 %mk,%m,%k; mul.lo.u32 %kn,%k,%n;
 mul.lo.u32 %ao,%bi,%mk; mul.lo.u32 %bo,%bi,%kn;
 ld.param.u64 %ap,[p_a]; ld.param.u64 %bp,[p_b]; ld.param.u64 %cp,[p_c];
 setp.ne.u32 %pa,%ta,0; setp.ne.u32 %pb,%tb,0;
 mov.f32 %acc,0f00000000; mov.u32 %t,0;
LOOP:
 mad.lo.u32 %a0,%row,%k,%t; mad.lo.u32 %a1,%t,%m,%row;
 selp.u32 %a0,%a1,%a0,%pa; add.u32 %a0,%ao,%a0;
 mad.lo.u32 %b0,%t,%n,%col; mad.lo.u32 %b1,%col,%k,%t;
 selp.u32 %b0,%b1,%b0,%pb; add.u32 %b0,%bo,%b0;
 mul.wide.u32 %ab,%a0,4; mul.wide.u32 %bb,%b0,4;
 add.u64 %addr_a,%ap,%ab; add.u64 %addr_b,%bp,%bb;
 ld.global.f32 %av,[%addr_a]; ld.global.f32 %bv,[%addr_b];
 fma.rn.f32 %acc,%av,%bv,%acc;
 add.u32 %t,%t,1; setp.lt.u32 %end,%t,%k; @%end bra LOOP;
 mul.wide.u32 %cb,%i,4; add.u64 %addr_c,%cp,%cb;
 st.global.f32 [%addr_c],%acc;
EXIT: ret;
}}
'''
for t in (128,256): (ROOT/f'gemm{t}.ptx').write_text(ptx(t))
old=Path('/workspace/scratch/7b93f2ef8056/n8192/base/extract_softmax_v2_sass.py').read_text()
tree=ast.parse(old); f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='assemble_one')
fn=ast.get_source_segment(old,f).replace('tsz <= 6400','0 < tsz <= 16384 and tsz % 16 == 0')
fn=fn.replace('    cub = p_cub.read_bytes()',"    (WORK/f'{name}.sass').write_text(dis)\n    (WORK/f'{name}.ptxas.log').write_text(ptxas_log+'\\n')\n    cub = p_cub.read_bytes()")
body='''#!/usr/bin/env python3
"""Offline assembly of two fixed GEMM proposals; no GPU context or launch."""
import hashlib,json,re,subprocess,tarfile,time,traceback
from pathlib import Path
WORK=Path(__file__).resolve().parent
'''+fn+'''
def main():
    receipt={"schema":"rattle-gemm-offline-assembly-v1","gpu_execution":False,"proposals":[128,256],"started_unix":time.time(),"toolchain":{}}
    expected={"/usr/local/cuda/bin/ptxas":"19e72e997567f783361f2b27403689d4254cde5d6ee78757660217126cd1a0e7","/usr/local/cuda/bin/nvdisasm":"6df0054fac801e7ab7d251506cfe52a1171c207de0923d8a3d57fdd5a1f6d982"}
    failed=False
    try:
        for name,digest in expected.items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
            receipt["toolchain"][name]={"sha256":digest,"version":subprocess.check_output([name,"--version"],text=True)}
        kernels=[]
        for kid,threads in enumerate([128,256]):
            source=(WORK/f"gemm{threads}.ptx").read_text()
            k=assemble_one(kid,f"gemm{threads}",kid,"gemm",threads,0,f"rattle_bgemm_b{threads}",source)
            assert "FFMA" in (WORK/f"gemm{threads}.sass").read_text() and k["bar_sync_slots"]==[]
            kernels.append(k)
        (WORK/"gemm_specs.json").write_text(json.dumps({"kernels":kernels,"total_slots":sum(k["n_slots"] for k in kernels)},indent=2)+"\\n")
        receipt.update(ok=True,kernels=[{key:k[key] for key in ["id","name","n_slots","text_bytes","text_sha256","cubin_sha256","ptxas_info"]} for k in kernels])
    except Exception:
        failed=True;receipt.update(ok=False,error=traceback.format_exc())
    receipt["finished_unix"]=time.time()
    (WORK/"assembly_receipt.json").write_text(json.dumps(receipt,indent=2)+"\\n")
    with tarfile.open(WORK/"assembly_output.tar.gz","w:gz") as tf:
        for name in ["gemm_specs.json","assembly_receipt.json"]+[f"gemm{t}.{s}" for t in [128,256] for s in ["cubin","sass","ptxas.log"]]:
            if (WORK/name).is_file():tf.add(WORK/name,arcname=name)
    print(json.dumps(receipt),flush=True)
    if failed:raise SystemExit(1)
if __name__=="__main__":main()
'''
(ROOT/'assemble_gemm.py').write_text(body)
receipt={'schema':'rattle-gemm-proposals-v1','candidate_parameters':[{'id':0,'threads':128},{'id':1,'threads':256}],
 'algorithm':'one output per thread; sequential FP32 FFMA reduction; direct transposed addressing, no packing',
 'domain':{'batch':[1,8],'mkn':[1,128],'dtype':'FP32','device':'sm75','broadcast':False,'alias':False,'value_abs_max':16},
 'original_generator_sha256':hashlib.sha256(old.encode()).hexdigest(),
 'files':{n:{'bytes':(ROOT/n).stat().st_size,'sha256':hashlib.sha256((ROOT/n).read_bytes()).hexdigest()} for n in ['gemm128.ptx','gemm256.ptx','assemble_gemm.py']}}
(ROOT/'proposals.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
