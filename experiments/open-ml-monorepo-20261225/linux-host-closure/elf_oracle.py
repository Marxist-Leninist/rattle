"""Pinned ELF64 little-endian x86-64 PIE fixture; static policy, not kernel behavior."""
import hashlib, pathlib, struct, sys, json
P=pathlib.Path
U=2**48; PAGE=4096; ELF=struct.Struct('<16sHHIQQQIHHHHHH')
PH=struct.Struct('<IIQQQQQQ'); DY=struct.Struct('<qQ'); RE=struct.Struct('<QQq')
def check(f):
 h=ELF.unpack_from(f); _,ty,mach,vers,entry,phoff,_,_,ehsz,phsz,n,*_=h
 assert h[0][:7]==b'\x7fELF\x02\x01\x01'
 assert (ty,mach,vers,ehsz,phsz)==(3,62,1,64,56)
 assert 0<n<=32 and phoff<=len(f) and n*phsz<=len(f)-phoff
 ph=[PH.unpack_from(f,phoff+i*phsz) for i in range(n)]
 assert not any(p[0]==3 for p in ph) # no external interpreter
 loads=[p for p in ph if p[0]==1]
 assert loads and len(loads)<=8
 extents=[]
 for _,fl,o,va,pa,sz,mem,align in loads:
  assert align==PAGE and va%PAGE==0 and o%PAGE==0 and va%PAGE==o%PAGE
  assert o<=len(f) and sz<=len(f)-o and sz<=mem
  assert va<U and mem<=U-va and mem>0
  assert fl in [4,5,6] # fixture permits R, RX, RW only
  extents.append((va,va+mem))
 extents.sort();assert all(a[1]<=b[0] for a,b in zip(extents,extents[1:]))
 assert sum(1 for p in loads if p[1]==5 and p[3]<=entry<p[3]+p[5])==1
 dyn=[p for p in ph if p[0]==2];assert len(dyn)==1
 _,_,o,va,_,sz,mem,_=dyn[0]
 assert o<=len(f) and sz<=len(f)-o and sz%DY.size==0
 rows=dict(DY.unpack_from(f,j) for j in range(o,o+sz,DY.size))
 assert rows[9]==RE.size and rows[8]%RE.size==0 and 0<rows[8]<=RE.size*100
 raddr,rsize=rows[7],rows[8]
 backed=[p for p in loads if p[1]==4 and p[3]<=raddr and rsize<=p[5] and raddr-p[3]<=p[5]-rsize]
 assert len(backed)==1
 p=backed[0];start=p[2]+raddr-p[3]
 targets=set()
 for j in range(start,start+rsize,RE.size):
  off,info,addend=RE.unpack_from(f,j)
  assert info==8 and 0<=addend<U
  assert off%8==0 and off not in targets
  assert sum(1 for p in loads if p[1]==6 and p[3]<=off and p[6]>=8 and off-p[3]<=p[6]-8)==1
  assert sum(1 for p in loads if p[3]<=addend<p[3]+p[6])==1
  targets.add(off)
 return {'program_headers':n,'load_segments':len(loads),'relative_relocations':len(targets),'zero_fill':sum(p[6]-p[5] for p in loads),'entry':entry}
def patch(f,off,fmt,n):
 b=bytearray(f);struct.pack_into(fmt,b,off,n);return bytes(b)
if __name__=='__main__':
 f=P(sys.argv[1]).read_bytes();assert hashlib.sha256(f).hexdigest()=='ca41c7b4d6ea78069f14e685e5ad8e6ba5c091857c7d08242bf20e868bc56b60'
 out=check(f)
 # Exact fixture PHDR offsets (second/third/fourth entries are PT_LOAD).
 p=64+3*56; rx=64+2*56
 bad={
  'entry-not-executable':patch(f,24,'<Q',0),
  'phdr-table-overflow':patch(f,32,'<Q',2**64-1),
  'unmapped-virtual-segment':patch(f,p+16,'<Q',U),
  'file-range-too-long':patch(f,p+32,'<Q',len(f)),
  'memsz-smaller-filesz':patch(f,p+40,'<Q',1),
  'unaligned-segment':patch(f,p+16,'<Q',118785),
  'non-wx-policy':patch(f,rx+4,'<I',7),
  'segment-overlap':patch(f,p+16,'<Q',20480),
  'wrong-relocation-type':patch(f,4096+8,'<Q',1),
  'relocations-readonly-destination':patch(f,4096,'<Q',20480),
  'unmapped-addend':patch(f,4096+16,'<q',U-1),
  'duplicate-relocation':patch(f,4096+24,'<Q',118784),
 }
 for name,fixture in bad.items():
  try:check(fixture)
  except (AssertionError,struct.error,KeyError):continue
  raise AssertionError('mutation accepted: '+name)
 print(json.dumps({'scope':'source-bound static fixture only, not actual kernel implementation correctness','sha256':hashlib.sha256(f).hexdigest(),'original':out,'false_mutants_rejected':list(bad)},sort_keys=True))
