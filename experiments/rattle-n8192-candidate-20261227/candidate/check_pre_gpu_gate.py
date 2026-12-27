#!/usr/bin/env python3
"""CPU-only admission, exact-emission and negative-control checks."""
import ctypes as C
import hashlib, itertools, json
from pathlib import Path
BASE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
specs=json.loads((BASE/'extracted_sass_v2_specs.json').read_text())
receipt=json.loads((BASE/'out/build_receipt.json').read_text())
assert [s['stage'] for s in receipt['steps']]==['bodies','object','imports','shared-image','theorem','typing','verdict']
assert all(s['returncode']==0 for s in receipt['steps'])
assert receipt['zero_unproved'] and receipt['zero_fallback'] and receipt['zero_global_axioms']
so=BASE/'out/rattle_gpu_fp32_softmax_v2_proved.so'
assert sha(so)==receipt['proved_so_sha256']
lib=C.CDLL(str(so))
lib.rattle_sm75_emit_softmax_v2_text.argtypes=[C.c_int64,C.c_void_p]
lib.rattle_sm75_emit_softmax_v2_text.restype=C.c_uint64
lib.rattle_sm75_n8192_admit.argtypes=[C.c_int64]*7
lib.rattle_sm75_n8192_admit.restype=C.c_int64
lib.rattle_sm75_dispatch_regime.argtypes=[C.c_int64,C.c_int64]
lib.rattle_sm75_dispatch_regime.restype=C.c_int64
lib.rattle_sm75_verify_bar_schedule.argtypes=[C.c_void_p,C.c_int64,C.c_int64]
lib.rattle_sm75_verify_bar_schedule.restype=C.c_int64
def validate(k,text):
    if len(text)!=k['text_bytes'] or hashlib.sha256(text).hexdigest()!=k['text_sha256']: raise ValueError('text identity')
    sc=bytearray.fromhex(k['scaffold_hex']); off=k['text_offset']
    if sc[off:off+len(text)]!=bytes(len(text)): raise ValueError('nonzero scaffold')
    sc[off:off+len(text)]=text
    if hashlib.sha256(sc).hexdigest()!=k['cubin_sha256']: raise ValueError('cubin identity')
    return bytes(sc)
emitted=[]
for k in specs['kernels']:
    buf=(C.c_uint8*(10240+128))(*([0xa5]*(10240+128)))
    n=lib.rattle_sm75_emit_softmax_v2_text(k['id'],C.byref(buf,64))
    assert bytes(buf[:64])==b'\xa5'*64 and bytes(buf[64+n:])==b'\xa5'*(10240+64-n)
    text=bytes(buf[64:64+n]); cub=validate(k,text)
    file=BASE/'out/cubins'/f"rattle_v2_{k['name']}.cubin"
    assert file.read_bytes()==cub
    emitted.append({'id':k['id'],'text_bytes':n,'text_sha256':k['text_sha256'],'cubin_sha256':sha(file),'canaries_intact':True})
for kid in [-1,13,999]:
    buf=(C.c_uint8*10240)(*([0x5a]*10240))
    assert lib.rattle_sm75_emit_softmax_v2_text(kid,buf)==0 and bytes(buf)==b'\x5a'*10240
guard_cases=0
for values in itertools.product([-1,8191,8192,8193],[-1,0,1,17,128,129],[-1,0,1],[-1,0,1],[-1,0,1],[-1,0,1],[-1,0,1]):
    n,b,ai,ao,c,cont,alias=values
    expected=int(n==8192 and 1<=b<=128 and ai==ao==cont==alias==1 and c==0)
    assert lib.rattle_sm75_n8192_admit(*values)==expected
    guard_cases+=1
selector_cases=0
for n,aligned in itertools.product([1,31,32,33,128,256,512,1024,4096,8191,8192,8193,16777216],[0,1]):
    expected=5
    if aligned and n%4==0:
        expected=next((i for i,cap in enumerate([32,128,256,512,4096]) if n<=cap),5)
    assert lib.rattle_sm75_dispatch_regime(n,aligned)==expected
    selector_cases+=1
k=specs['kernels'][-1]; text=bytes.fromhex(k['scaffold_hex'])
actual=(BASE/'out/cubins'/f"rattle_v2_{k['name']}.cubin").read_bytes()[k['text_offset']:k['text_offset']+k['text_bytes']]
controls=[]
for name,mut,changed in [
    ('changed_text',k,bytes([actual[0]^1])+actual[1:]),
    ('truncated_text',k,actual[:-16]),
    ('nonzero_scaffold',{**k,'scaffold_hex':((bytes.fromhex(k['scaffold_hex'])[:k['text_offset']])+b'\x01'+bytes.fromhex(k['scaffold_hex'])[k['text_offset']+1:]).hex()},actual),
]:
    try: validate(mut,changed)
    except ValueError: controls.append(name)
    else: raise AssertionError('missed negative control: '+name)
for name,bars,nbars in [('bar_zero',[0,293,497,515],4),('bar_collision',[276,277,497,515],4),('bar_past_text',[276,293,497,640],4),('bar_count',[276,293,497,515],9)]:
    arr=(C.c_int64*8)(*(bars+[0]*(8-len(bars))))
    assert lib.rattle_sm75_verify_bar_schedule(arr,nbars,640)==0
    controls.append(name)
arr=(C.c_int64*8)(276,293,497,515,0,0,0,0)
assert lib.rattle_sm75_verify_bar_schedule(arr,4,640)==1
files={'out/rattle_gpu_fp32_softmax_v2_proved.so':sha(so),'out/rattle_emitted_v2_meta.json':sha(BASE/'out/rattle_emitted_v2_meta.json')}
for k in specs['kernels']:
    files['out/cubins/rattle_v2_'+k['name']+'.cubin']=k['cubin_sha256']
out={'schema':'n8192-pre-gpu-gate-v1','passed':True,'gpu_execution':False,'strict_stages_passed':7,'emission_identity_checks':emitted,'scalar_guard_cases':guard_cases,'original_selector_cases':selector_cases,'negative_controls_detected':controls,'original_twelve_kernel_bytes_preserved':True,'input_manifest_sha256':sha(BASE/'proof_inputs.json'),'files':files,'proof_scope':'Strict Rattle scalar admission/emitter bounds and lengths plus AnTT coverage, offset and inherited numerical lemmas. No unproved/fallback build. Exact emitted-byte identity is checked. This does not constitute universal hardware execution proof or full refinement of every SASS instruction to softmax. Tensor-property flags still require a correct host adapter.','compiler_stderr':{s['stage']:s['stderr_tail'] for s in receipt['steps'] if s['stderr_tail']}}
(BASE/'pre_gpu_gate.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ['files','emission_identity_checks','compiler_stderr']}))
