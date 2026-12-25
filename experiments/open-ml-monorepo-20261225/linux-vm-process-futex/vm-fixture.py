"""Bounded direct x86-64 mmap, mremap, munmap, mincore tests in own anonymous process."""
import ctypes as C,os,errno,platform,resource,json,hashlib
assert platform.machine()=='x86_64' and os.sysconf('SC_PAGE_SIZE')==4096
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));resource.setrlimit(resource.RLIMIT_CPU,(10,10));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
P=4096;lib=C.CDLL(None,use_errno=True);lib.syscall.restype=C.c_long
def sc(no,*args):
 C.set_errno(0);r=lib.syscall(C.c_long(no),*[C.c_ulong(a) for a in args]);return -C.get_errno() if r==-1 else r
def mmap(n,addr=0,flags=0x22,fd=-1,off=0):
 return sc(9,addr,n,3,flags,fd,off)
def unmap(a,n):return sc(11,a,n)
def remap(a,on,nn,flags=1,new=0):return sc(25,a,on,nn,flags,new)
def ceil(n):return ((n+P-1)//P)*P
def bytepattern(n,seed):return bytes(((i*67+seed)%254)+1 for i in range(n))
def sha(x):return hashlib.sha256(x).hexdigest()
def get(a,n):return C.string_at(a,n)
def put(a,b):C.memmove(a,b,len(b))
rows=[]
for i,n in enumerate([1,4095,4096,4097,8193]):
 a=mmap(n);assert a>0 and a%P==0
 sz=ceil(n)
 try:
  assert get(a,sz)==bytes(sz);payload=bytepattern(sz,i+1);put(a,payload)
  rows.append({'op':'anonymous_zero','requested':n,'rounded':sz,'sha256':sha(bytes(sz))})
  nn=sz+P+1;b=remap(a,n,nn)
  assert b>0 and b%P==0,(n,b)
  a=b;sz2=ceil(nn);sz=sz2
  assert get(a,len(payload))==payload and get(a+len(payload),sz-len(payload))==bytes(sz-len(payload))
  rows.append({'op':'grow','old':n,'new':nn,'preserved':len(payload),'zero_added':sz-len(payload),'sha256':sha(get(a,sz))})
  b=remap(a,nn,1);assert b>0 and b%P==0
  a=b;sz=P;assert get(a,sz)==payload[:P]
  rows.append({'op':'shrink','new':1,'rounded':sz,'sha256':sha(get(a,sz))})
 finally:assert unmap(a,sz)==0
# mmap byte-offset and zero length gates, both without mappings created.
for name,r in [('mmap_zero',mmap(0)),('mmap_unaligned_offset',mmap(P,off=1))]:
 assert r==-errno.EINVAL,(name,r);rows.append({'op':name,'rc':r})
# Actual aligned file byte offset through a synthetic anonymous memfd.
fd=os.memfd_create('rattle-vm-fixture',flags=os.MFD_CLOEXEC)
try:
 f=bytepattern(P*2,31);assert os.write(fd,f)==len(f)
 a=mmap(P,flags=2,fd=fd,off=P);assert a>0
 try:
  assert get(a,P)==f[P:];rows.append({'op':'file_offset_page','sha256':sha(get(a,P))})
 finally:assert unmap(a,P)==0
finally:os.close(fd)
# Deterministic invalid operations on an isolated own two-page mapping.
a=mmap(P*2);assert a>0;original=bytepattern(P*2,71);put(a,original)
try:
 # MAP_FIXED_NOREPLACE must reject the existing own mapping without overwriting.
 r=mmap(P,addr=a,flags=0x22|0x100000)
 assert r==-errno.EEXIST,(r,);assert get(a,P*2)==original;rows.append({'op':'mmap_noreplace_occupied','rc':r})
 cases=[('munmap_unaligned',lambda:unmap(a+1,P)),('munmap_zero',lambda:unmap(a,0)),('remap_unknown_flag',lambda:remap(a,P*2,P*2,8)),('remap_zero_newlen',lambda:remap(a,P*2,0)),('remap_unaligned_old',lambda:remap(a+1,P,P)),('remap_fixed_without_maymove',lambda:remap(a,P*2,P,2,a+P)),('remap_overlap',lambda:remap(a,P*2,P,3,a+P)),('remap_dontunmap_resize',lambda:remap(a,P*2,P,5,0))]
 for name,call in cases:
  r=call();assert r==-errno.EINVAL,(name,r)
  assert get(a,P*2)==original;rows.append({'op':name,'rc':r,'unchanged_sha256':sha(original)})
finally:assert unmap(a,P*2)==0
# Partial unmap rounds a one-byte request to one page; mincore independently reports gap.
a=mmap(P*3);assert a>0
left=bytepattern(P,83);right=bytepattern(P,97);put(a,left);put(a+2*P,right)
try:
 assert unmap(a+P,1)==0
 assert get(a,P)==left and get(a+2*P,P)==right
 vec=C.c_ubyte(0)
 assert sc(27,a+P,P,C.addressof(vec))==-errno.ENOMEM
 assert unmap(a+P,P)==0 # no overlapping VMA is a successful no-op
 rows.append({'op':'munmap_partial_gap','rc':0,'gap_mincore':-errno.ENOMEM,'left_sha256':sha(left),'right_sha256':sha(right)})
finally:assert unmap(a,P)==0 and unmap(a+2*P,P)==0
print(json.dumps({'scope':'actual unprivileged x86-64 VM syscalls on isolated owned mappings; no mapping implementation proof or source-build identity','kernel_release':platform.release(),'cases':len(rows),'results':rows},sort_keys=True))
