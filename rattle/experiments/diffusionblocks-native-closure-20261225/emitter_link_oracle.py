"""Exact pinned ELF/trampoline/adapter call and actual binary canary checks.
Only this hash is allowed to load. Does not prove ELF loader or general x86.
"""
from pathlib import Path
import hashlib,struct,json,ctypes as C,sys
p=Path(sys.argv[1]);libp=p/'libemit_v2.so'
assert libp.stat().st_size<1024*1024
b=libp.read_bytes();assert hashlib.sha256(b).hexdigest()=='51963f08c3ded4cc1125faff8e77d43884096c888a76b069298b680668b4f059'
pt=(p/'db_kernels_v2.ptx').read_bytes();assert hashlib.sha256(pt).hexdigest()=='491f5bf165b86fc026f16b411d1105de2f4134842ea1ba19a03cb5a5d78ef839'
assert b[0x8000:0x8000+len(pt)]==pt
# Exact observed program header mapping/permissions of this shared object.
assert b[:6]==b'\x7fELF\x02\x01'
hdr=struct.unpack_from('<16sHHIQQQIHHHHHH',b)
assert hdr[1]==3 and hdr[2]==62; phoff,phentsz,phnum=hdr[5],hdr[9],hdr[10]
assert phentsz==56
loads=[]; stack=False
for j in range(phnum):
 typ,flags,off,va,pa,fs,ms,align=struct.unpack_from('<IIQQQQQQ',b,phoff+j*phentsz)
 if typ==1:
  assert fs<=ms and off+fs<=len(b) and not ((flags&2) and (flags&1))
  loads.append((off,va,fs,flags))
 if typ==0x6474e551:stack=True;assert not flags&1
assert stack
for va,n,perm in ((0x111d,20,1),(0xc260,5,1),(0xc0c0,113,1),(0xc000,179,1),(0x8000,len(pt),4)):
 assert any(off+va-sva==va and sva<=va and va+n<=sva+fs and flags&perm for off,sva,fs,flags in loads)
assert b[0x111d:0x1129]==bytes.fromhex('488d0505000000480300ffe0')
trampoline=0x1129+struct.unpack_from('<q',b,0x1129)[0]
assert trampoline==0xc260 and b[trampoline]==0xe9
export=trampoline+5+struct.unpack_from('<i',b,trampoline+1)[0]
assert export==0xc0c0 and b[0xc117]==0xe8
body=0xc117+5+struct.unpack_from('<i',b,0xc118)[0]
assert body==0xc000 and b[body:body+7]==bytes.fromhex('4881fe5b380000')
lib=C.CDLL(str(libp.resolve()));f=lib.db_emit_ptx_v2;f.argtypes=[C.c_void_p,C.c_size_t];f.restype=C.c_int64
seen=set();ok=reject=0
for align in range(32):
 for n in (len(pt)-1,len(pt),len(pt)+1,65536):
  buf=(C.c_ubyte*(n+192))();base=C.addressof(buf);pre=64+((align-(base+64))&31)
  assert (base+pre)&31==align;seen.add(align);C.memset(base,90,len(buf));old=bytes(buf);v=f(base+pre,n);a=bytes(buf)
  if n<len(pt):assert v==-1 and old==a;reject+=1
  else:assert v==len(pt) and a==old[:pre]+pt+old[pre+len(pt):];ok+=1
print(json.dumps({'trampoline_sha256':hashlib.sha256(b[0x111d:0x1131]).hexdigest(),'export_sha256':hashlib.sha256(b[0xc260:0xc265]).hexdigest(),'adapter_sha256':hashlib.sha256(b[0xc0c0:0xc131]).hexdigest(),'body_sha256':hashlib.sha256(b[0xc000:0xc0b3]).hexdigest(),'trampoline_target':hex(trampoline),'export_target':hex(export),'adapter_call_body':hex(body),'rodata_ptx_exact':True,'actual_alignments':len(seen),'ffi_cases':ok+reject,'undersized_rejected':reject,'sufficient_exact':ok,'all_canaries_unchanged':True,'mapped_permissions_checked':True},sort_keys=True,indent=2))
