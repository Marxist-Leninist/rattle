"""Reproduce CPU-only checks on the exact existing Rattle emitter artifact.
No GPU: only the verified emitter hash is allowed to load.
"""
from pathlib import Path
import ctypes as C,hashlib,random,json,sys
p=Path(sys.argv[1])
libpath=p/'libemit_v2.so'; ptpath=p/'db_kernels_v2.ptx'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert libpath.stat().st_size<1024*1024
assert digest(libpath)=='51963f08c3ded4cc1125faff8e77d43884096c888a76b069298b680668b4f059'
pt=ptpath.read_bytes();assert digest(ptpath)=='491f5bf165b86fc026f16b411d1105de2f4134842ea1ba19a03cb5a5d78ef839'
lib=C.CDLL(str(libpath.resolve()));f=lib.db_emit_ptx_v2;f.argtypes=[C.c_void_p,C.c_size_t];f.restype=C.c_int64
rng=random.Random(906)
caps=[0,1,2,len(pt)-2,len(pt)-1,len(pt),len(pt)+1,len(pt)+2,32768,65535]+[rng.randrange(65536) for _ in range(256)]
reject=ok=0
for i,cap in enumerate(caps):
 pre=32+i%8;post=32;size=pre+cap+post
 buf=(C.c_ubyte*size)();C.memset(C.addressof(buf),0xa5,size)
 before=bytes(buf);result=f(C.addressof(buf)+pre,cap);actual=bytes(buf)
 if cap<len(pt):assert result==-1 and actual==before,(cap,result);reject+=1
 else:assert result==len(pt) and actual==before[:pre]+pt+before[pre+len(pt):],(cap,result);ok+=1
print(json.dumps({'emitter_sha256':digest(libpath),'ptx_bytes':len(pt),'ptx_sha256':digest(ptpath),'ffi_cases':len(caps),'undersized_rejected':reject,'sufficient_exact':ok,'canaries_all_unchanged':True,'offset_alignments':8,'gpu_used':False},sort_keys=True,indent=2))
