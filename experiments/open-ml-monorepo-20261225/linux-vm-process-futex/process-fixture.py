"""Single-threaded bounded x86-64 clone/exit/wait probe; own child only, no namespaces/thread sharing."""
import ctypes as C,os,errno,signal,resource,platform,json
assert platform.machine()=='x86_64'
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));resource.setrlimit(resource.RLIMIT_CPU,(10,10));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
lib=C.CDLL(None,use_errno=True);lib.syscall.restype=C.c_long
def sc(no,*args):
 C.set_errno(0);r=lib.syscall(C.c_long(no),*[C.c_ulong(a) for a in args]);return -C.get_errno() if r==-1 else r
SIGCHLD=int(signal.SIGCHLD);PTID=0x00100000;PIDFD=0x1000;SIGHAND=0x800
out=[]
def probe(code,exit_no,tidflag):
 tid=C.c_int(-1);cow=C.c_int(0x1234)
 # clone with SIGCHLD and optional parent_tid, no CLONE_VM/thread/namespace flags,
 # no child stack override. Child executes only own literal mutation and exit.
 pid=sc(56,SIGCHLD|tidflag,0,C.addressof(tid),0,0)
 if pid==0:
  cow.value=0x5678
  sc(exit_no,code & 0xffffffff)
  os._exit(250)
 assert pid>0,('clone refused',pid)
 got,status=os.waitpid(pid,0)
 assert got==pid and status==((code & 255)<<8) and cow.value==0x1234
 assert tid.value==(pid if tidflag else -1)
 out.append({'op':'clone_exit_wait','exit_syscall':exit_no,'code':code,'wait_status':status,'parent_tid_set':bool(tidflag),'parent_cow_unchanged':True})
for j,code in enumerate([0,1,127,255,256,511,-1,-256]):
 probe(code,60 if j%2 else 231,PTID if j%2 else 0)
# Mutually exclusive legacy pidfd/parent_tid share same ABI pointer. Any unexpected
# separate child is immediately exited and waited before reporting failure.
for name,flags in [('alias_tid_pidfd',SIGCHLD|PTID|PIDFD),('sighand_without_vm',SIGCHLD|SIGHAND)]:
 tid=C.c_int(-1);pid=sc(56,flags,0,C.addressof(tid),0,0)
 if pid==0:os._exit(250)
 if pid>0:os.waitpid(pid,0);raise AssertionError('unexpected child '+name)
 assert pid==-errno.EINVAL and tid.value==-1,(name,pid,tid.value)
 out.append({'op':name,'rc':pid,'parent_tid_unchanged':True})
print(json.dumps({'scope':'actual direct x86-64 process clone/exit and wait status on own isolated child; no actual shared-thread, namespace or scheduler proof','kernel_release':platform.release(),'cases':len(out),'results':out},sort_keys=True))
