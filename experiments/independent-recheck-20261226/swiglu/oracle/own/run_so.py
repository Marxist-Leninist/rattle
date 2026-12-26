import ctypes,hashlib,json,sys
lib=ctypes.CDLL(sys.argv[1])
lib.rattle_emit_sm75_swiglu_cubin.argtypes=[ctypes.c_void_p]; lib.rattle_emit_sm75_swiglu_cubin.restype=ctypes.c_uint64
lib.rattle_emit_sm75_cubin_v3.argtypes=[ctypes.c_uint64,ctypes.c_void_p]; lib.rattle_emit_sm75_cubin_v3.restype=ctypes.c_uint64
lib.rattle_self_test_all_13_cubins.restype=ctypes.c_uint64
lib.rattle_parallel_launch_allowed.argtypes=[ctypes.c_uint64]*6; lib.rattle_parallel_launch_allowed.restype=ctypes.c_int64
own=json.load(open('own/own_emit.json'))
print('self_test_all_13',lib.rattle_self_test_all_13_cubins())
ok=True
buf=(ctypes.c_uint8*2984)()
n=lib.rattle_emit_sm75_swiglu_cubin(buf); raw=bytes(buf)
same=raw==open('own/own_swiglu.cubin','rb').read()
print('swiglu ret',n,hashlib.sha256(raw).hexdigest(),'== own bytes',same); ok&=same and n==2984
for m in range(13):
    for i in range(2984): buf[i]=0xAA
    n=lib.rattle_emit_sm75_cubin_v3(m,buf); raw=bytes(buf)
    same=raw==open('own/own_mode%d.cubin'%m,'rb').read(); ok&=same and n==2984
    print('mode',m,'ret',n,hashlib.sha256(raw).hexdigest()[:16],'== own bytes',same)
for i in range(2984): buf[i]=0xAA
print('mode13 ret',lib.rattle_emit_sm75_cubin_v3(13,buf),'buffer untouched',all(b==0xAA for b in bytes(buf)))
print('mode 2**63 ret',lib.rattle_emit_sm75_cubin_v3(2**63,buf))
# launch predicate spot checks (same 10 invalid cases as the harness + valid)
bad=[('zero_blocks',(0,256,1,4096,8192,12288)),('too_many_blocks',(65536,256,1,4096,8192,12288)),('too_few_threads',(1,16,1,4096,8192,12288)),('unaligned_threads',(1,33,1,4096,8192,12288)),('insufficient_coverage',(1,256,257,4096,8192,12288)),('null_out',(1,256,1,0,8192,12288)),('misaligned_input',(1,256,1,4096,8193,12288)),('overflow_address',(1,256,1,2**64-4,8192,12288)),('zero_elements',(1,256,0,4096,8192,12288)),('count_too_large',(65535,1024,2**30+1,4096,8192,12288))]
print('valid',lib.rattle_parallel_launch_allowed(1,256,1,4096,8192,12288),'invalid rejected',sum(lib.rattle_parallel_launch_allowed(*a)==0 for _,a in bad),'of',len(bad))
print('ALL SAME',ok)
