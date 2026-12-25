"""Direct x86-64 Linux SYS_read/SYS_write via libc syscall, controlled anonymous file/pipe only."""
import ctypes as C,os,errno,hashlib,json,resource,platform
assert platform.machine()=='x86_64'
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20))
resource.setrlimit(resource.RLIMIT_CPU,(10,10))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
lib=C.CDLL(None,use_errno=True);lib.syscall.restype=C.c_long
def call(no,fd,p,n):
 C.set_errno(0);r=lib.syscall(C.c_long(no),C.c_uint(fd),C.c_void_p(p),C.c_size_t(n))
 return -C.get_errno() if r==-1 else r
def mk(data):
 fd=os.memfd_create('rattle-rw-fixture',flags=os.MFD_CLOEXEC);assert os.write(fd,data)==len(data);os.lseek(fd,0,os.SEEK_SET);return fd
def sha(x):return hashlib.sha256(x).hexdigest()
def data(n,seed):return bytes((i*67+seed)%256 for i in range(n))
def read_into(fd,n):
 buf=(C.c_ubyte*272)(*[0xa5]*272);rc=call(0,fd,C.addressof(buf)+8,n);return rc,bytes(buf)
rows=[]
for size in [0,1,7,64,127]:
 for requested in [0,1,4,128]:
  initial=data(size,19);fd=mk(initial)
  try:
   pos=0
   for step,n in enumerate([requested,128]):
    rc,buf=read_into(fd,n);expect=initial[pos:pos+n];assert rc==len(expect)
    assert buf[:8]==b'\xa5'*8 and buf[8:8+rc]==expect and buf[8+rc:]==b'\xa5'*(264-rc)
    pos+=rc;assert os.lseek(fd,0,os.SEEK_CUR)==pos
    rows.append({'op':'read','size':size,'requested':n,'step':step,'returned':rc,'pos':pos,'sha256':sha(expect)})
  finally:os.close(fd)
for start in [0,1,32,64,90]:
 for n in [0,1,7,16]:
  initial=data(64,71);payload=data(n,233);fd=mk(initial)
  try:
   os.lseek(fd,start,os.SEEK_SET);b=C.create_string_buffer(payload);rc=call(1,fd,C.addressof(b),n);assert rc==n
   expect=initial if n==0 else initial[:start]+bytes(max(0,start-len(initial)))+payload+initial[start+n:]
   assert os.lseek(fd,0,os.SEEK_CUR)==start+n and os.pread(fd,256,0)==expect
   rows.append({'op':'write','start':start,'requested':n,'returned':rc,'sha256':sha(expect)})
  finally:os.close(fd)
# Both access directions must reject an invalid fd before touching the invalid pointer.
for no in [0,1]:
 for n in [0,1]:
  rc=call(no,-1,0,n);assert rc==-errno.EBADF
  rows.append({'op':'invalid_fd','syscall':no,'requested':n,'rc':rc})
# Null-copy error on existing regular anonymous file leaves f_pos unchanged.
for no in [0,1]:
 fd=mk(b'ABCDEFG')
 try:
  os.lseek(fd,2,os.SEEK_SET);rc=call(no,fd,0,1)
  assert rc==-errno.EFAULT and os.lseek(fd,0,os.SEEK_CUR)==2 and os.pread(fd,64,0)==b'ABCDEFG'
  rows.append({'op':'null_copy','syscall':no,'rc':rc,'position':2})
 finally:os.close(fd)
r,w=os.pipe()
try:
 for no,fd in [(0,w),(1,r)]:
  rc=call(no,fd,0,1);assert rc==-errno.EBADF;rows.append({'op':'wrong_pipe_direction','syscall':no,'rc':rc})
 payload=b'kernel-pipe';assert os.write(w,payload)==len(payload);os.close(w);w=-1
 rc,buf=read_into(r,128);assert rc==len(payload) and buf[8:8+rc]==payload and buf[8+rc:]==b'\xa5'*(264-rc)
 rows.append({'op':'pipe_short','ret':rc,'sha256':sha(payload)})
 rc,buf=read_into(r,128);assert rc==0 and buf==b'\xa5'*272;rows.append({'op':'pipe_eof','ret':rc})
finally:
 os.close(r)
 if w>=0:os.close(w)
print(json.dumps({'scope':'actual unprivileged x86-64 read/write syscalls on isolated anonymous files and pipe; no arbitrary VFS or source-machine identity claim','kernel_release':platform.release(),'cases':len(rows),'results':rows},sort_keys=True))
