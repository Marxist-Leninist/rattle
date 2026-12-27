#!/usr/bin/env python3
"""CPU checks of the strictly proved ABI and selection negative controls; no CUDA."""
import ctypes as C
import hashlib
import itertools
import json
from pathlib import Path
from test_select_candidate import run_tests
from rattle_native_gemm import geometry,View,LayoutError

P=Path(__file__).resolve().parent


def main():
    lib=C.CDLL(str(P/'out/rattle_gemm_native_proved.so'))
    for name,n in [('admit',7),('index',6),('grid',2)]:
        f=getattr(lib,'rattle_gemm_'+name);f.argtypes=[C.c_int64]*n;f.restype=C.c_int64
    counts={'admission':0,'index':0,'grid':0};negative=[]
    lib.rattle_gemm_emit_text.argtypes=[C.c_int64,C.c_void_p]
    lib.rattle_gemm_emit_text.restype=C.c_uint64
    spec=json.loads((P/'gemm_specs.json').read_text())
    for kernel in spec['kernels']:
        guarded=(C.c_uint8*(3328+64))(*([165]*(3328+64)))
        n=lib.rattle_gemm_emit_text(kernel['id'],C.byref(guarded,32))
        assert n==3328 and bytes(guarded[:32])==bytes([165])*32 and bytes(guarded[-32:])==bytes([165])*32
        assert hashlib.sha256(bytes(guarded[32:-32])).hexdigest()==kernel['text_sha256']
    for invalid in (-1,2,3,9223372036854775807):
        out=(C.c_uint8*3328)(*([165]*3328));before=bytes(out)
        assert lib.rattle_gemm_emit_text(invalid,out)==0 and bytes(out)==before
        negative.append({'kind':'invalid_emitter_id','id':invalid,'rejected':True})
    for b,m,k,n,ta,tb,t in itertools.product([1,8],[1,3,127,128],[1,5,127,128],[1,7,127,128],[0,1],[0,1],[128,256]):
        assert lib.rattle_gemm_admit(b,m,k,n,ta,tb,t)==1;counts['admission']+=1
    for field,bad in [(0,0),(0,9),(1,0),(1,129),(2,-1),(2,129),(3,0),(3,129),(4,-1),(4,2),(5,-1),(5,2),(6,0),(6,127),(6,257)]:
        args=[2,3,5,7,0,0,128];args[field]=bad
        assert lib.rattle_gemm_admit(*args)==0;negative.append({'kind':'admission','field':field,'value':bad,'rejected':True})
    for b,rows,cols,tr in itertools.product([0,1,7],[1,2,3,17,127,128],[1,2,5,19,127,128],[0,1]):
        for r,c in itertools.product(sorted({0,rows//2,rows-1}),sorted({0,cols//2,cols-1})):
            expected=b*rows*cols+(c*rows+r if tr else r*cols+c)
            got=lib.rattle_gemm_index(b,r,c,rows,cols,tr)
            assert got==expected and 0<=got<8*rows*cols;counts['index']+=1
    for count,t in itertools.product(range(1,131073),[128,256]):
        g=lib.rattle_gemm_grid(count,t)
        assert g==(count+t-1)//t and (g-1)*t<count<=g*t;counts['grid']+=1
    for count,t in [(0,128),(131073,128),(1,127),(1,257),(-1,256)]:
        assert lib.rattle_gemm_grid(count,t)==-1;negative.append({'kind':'grid','count':count,'threads':t,'rejected':True})
    class Fake:
        def __init__(self,shape,ptr=4096):
            import math
            self.size=math.prod(shape);self.ptr=ptr;self.driver=object()
    def view(shape,ptr):return View(Fake(shape,ptr),shape)
    def reject(name,fn):
        try:fn()
        except (ValueError,TypeError):negative.append({'kind':name,'rejected':True})
        else:raise AssertionError('Failed to reject '+name)
    a=view((2,3,5),4096);b=view((2,5,7),8192);c=view((2,3,7),12288)
    assert geometry(a,b,c)==(2,3,5,7)
    reject('output_alias',lambda:geometry(a,b,view((2,3,7),4096)))
    reject('short_allocation',lambda:geometry(View(Fake((2,3,4)),(2,3,5)),b,c))
    reject('broadcast',lambda:geometry(a,view((1,5,7),8192),c))
    reject('bad_transpose',lambda:geometry(a,b,c,2,0))
    reject('boolean_transpose',lambda:geometry(a,b,c,True,0))
    reject('domain',lambda:geometry(view((9,3,5),4096),view((9,5,7),8192),view((9,3,7),12288)))
    protocol=json.loads((P/'optimization_protocol.json').read_text())
    selector_controls=run_tests(protocol)
    result={'schema':'gemm-cpu-contract-check-v1','passed':True,'counts':counts,'negative_controls':negative,
            'cuda_contexts_created':0,'gpu_launches':0,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'protocol_sha256':hashlib.sha256((P/'optimization_protocol.json').read_bytes()).hexdigest(),
            'adapter_sha256':hashlib.sha256((P/'rattle_native_gemm.py').read_bytes()).hexdigest(),
            'selector_sha256':hashlib.sha256((P/'select_candidate.py').read_bytes()).hexdigest(),
            'selector_controls':selector_controls,
            'proved_so_sha256':hashlib.sha256((P/'out/rattle_gemm_native_proved.so').read_bytes()).hexdigest(),
            'scope':'Executed CPU ABI checks and selector controls; strict build supplies scalar proofs. Not NVIDIA execution proof.'}
    (P/'cpu_contract_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'passed':True,'counts':counts,'negative_controls':len(negative),'selector_controls':len(selector_controls)}))

if __name__=='__main__':main()
