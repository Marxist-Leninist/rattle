"""Actual direct Linux private futex calls on owned aligned u32 plus sched_yield.
Two ordinary threads maximum; every wait has timeout, every thread joined.
"""
import ctypes as C,os,errno,threading,time,resource,json,platform
assert platform.machine()=='x86_64'
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));resource.setrlimit(resource.RLIMIT_CPU,(10,10));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
threading.stack_size(256<<10)
lib=C.CDLL(None,use_errno=True);lib.syscall.restype=C.c_long
def sc(no,*args):
 C.set_errno(0);r=lib.syscall(C.c_long(no),*[C.c_ulong(a) for a in args]);return -C.get_errno() if r==-1 else r
class Ts(C.Structure):_fields_=[('sec',C.c_long),('nsec',C.c_long)]
word=C.c_uint32(7);addr=C.addressof(word);assert addr%4==0
def wait(expected,ns):
 ts=Ts(ns//1000000000,ns%1000000000)
 return sc(202,addr,128,expected,C.addressof(ts),0,0)
def wake(n):return sc(202,addr,129,n,0,0,0)
out=[]
for name,rc,want in [('wait_mismatch',wait(8,1000000),-errno.EAGAIN),('wait_matching_zero_timeout',wait(7,0),-errno.ETIMEDOUT),('wake_no_waiters',wake(1),0)]:
 assert rc==want,(name,rc,want);out.append({'op':name,'rc':rc})
unaligned=(C.c_ubyte*8)();ts=Ts(0,0)
rc=sc(202,C.addressof(unaligned)+1,128,0,C.addressof(ts),0,0);assert rc==-errno.EINVAL;out.append({'op':'unaligned','rc':rc})
# Test actual wake count only when a waiter is observed by positive kernel return.
def paired(nwaiters,nr):
 ready=[threading.Event() for _ in range(nwaiters)];result=[None]*nwaiters
 def worker(i):
  ready[i].set();result[i]=wait(7,1000000000)
 th=[threading.Thread(target=worker,args=(i,),daemon=False) for i in range(nwaiters)]
 for t in th:t.start()
 try:
  assert all(ev.wait(0.2) for ev in ready)
  counts=[];deadline=time.monotonic()+0.7
  for i in range(nwaiters):
   rc=0
   while time.monotonic()<deadline and rc==0:
    rc=wake(nr)
    if rc==0:time.sleep(.001)
   assert rc==1,(nwaiters,nr,rc,result)
   counts.append(rc)
  for t in th:t.join(1.1)
  assert not any(t.is_alive() for t in th) and result==[0]*nwaiters and word.value==7
  out.append({'op':'legacy_queued_wake','requested':nr,'waiters':nwaiters,'wake_returns':counts,'wait_returns':result,'word_unchanged':True})
 finally:
  wake(2)
  for t in th:t.join(1.1)
  assert not any(t.is_alive() for t in th)
paired(1,1);paired(1,0);paired(2,1)
for i in range(8):assert sc(24)==0
out.append({'op':'sched_yield','calls':8,'return':0,'fairness_proved':False})
print(json.dumps({'scope':'actual own private futex wait/wake and scheduler yield returns under bounded ordinary thread concurrency; no memory-order/scheduler proof','kernel_release':platform.release(),'categories':len(out),'results':out},sort_keys=True))
