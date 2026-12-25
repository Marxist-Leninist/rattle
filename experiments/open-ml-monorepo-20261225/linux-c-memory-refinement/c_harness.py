"""Compile the exact extracted C function fragments in an isolated user-space harness.
Linux GPL source is read from pinned checkout, not embedded/redistributed here.
No actual kernel build or modification. External exit targets are explicit noreturn stubs.
"""
import ctypes as C,hashlib,itertools,json,pathlib,random,resource,subprocess,sys,tempfile
from extract_ast import vrm,ex,expected,ex_expected,span,vrm_eval,ev,U
P=pathlib.Path
def getsource(root):
 m=json.load(open('SOURCE-BINDINGS.json'))
 data={}
 for f in ['mm/mremap.c','kernel/exit.c']:
  b=(root/f).read_bytes();assert hashlib.sha256(b).hexdigest()==m['files'][f]['file_sha256'];data[f]=b
 body=span(data['mm/mremap.c'],904,925)
 xp=span(data['kernel/exit.c'],1091,1094);xg=span(data['kernel/exit.c'],1135,1140)
 assert vrm(body)==expected and ex(xp,'exit')==ex_expected['exit'] and ex(xg,'exit_group')==ex_expected['exit_group']
 return body,xp,xg
def c_source(body,xp,xg):
 return r'''
#include <stdint.h>
#include <stdbool.h>
#include <limits.h>
#include <setjmp.h>
#include <string.h>
_Static_assert(sizeof(unsigned long)==8,"LP64 unsigned long");
_Static_assert(sizeof(int)==4 && INT_MIN==(-2147483647-1),"two's complement 32bit int");
struct vma_remap_struct { unsigned long addr, old_len, new_len; const unsigned long flags; unsigned long new_addr; };
static jmp_buf capture_jmp;
static int captured;
static _Noreturn void do_exit(int x){captured=x;longjmp(capture_jmp,1);}
static _Noreturn void do_group_exit(int x){captured=x;longjmp(capture_jmp,1);}
#define SYSCALL_DEFINE1(name,t,arg) static long sys_##name(t arg)
''' + body + '\n' + xp + '\n' + xg + r'''
uint64_t harness_vrm(uint64_t a,uint64_t an,uint64_t b,uint64_t bn){
 struct vma_remap_struct v={a,an,bn,0,b};
 return vrm_overlaps(&v)?1:0;
}
uint64_t harness_exit(uint32_t raw,int group){
 int code;memcpy(&code,&raw,sizeof(code));
 if(setjmp(capture_jmp)==0){if(group)sys_exit_group(code);else sys_exit(code);}
 return (uint64_t)captured;
}
'''
def build(d,name,src):
 path=d/(name+'.c');path.write_text(src);so=d/(name+'.so')
 subprocess.run(['cc','-std=c11','-O2','-fPIC','-shared','-o',str(so),str(path)],check=True,capture_output=True,timeout=20)
 lib=C.CDLL(str(so));lib.harness_vrm.argtypes=[C.c_uint64]*4;lib.harness_vrm.restype=C.c_uint64
 lib.harness_exit.argtypes=[C.c_uint32,C.c_int];lib.harness_exit.restype=C.c_uint64
 return lib,hashlib.sha256(so.read_bytes()).hexdigest(),hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 resource.setrlimit(resource.RLIMIT_AS,(256<<20,256<<20));resource.setrlimit(resource.RLIMIT_CPU,(20,20));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 body,xp,xg=getsource(P(sys.argv[1]));rnd=random.Random(20261225)
 ed=[0,1,2,4096,2**48-1,2**63,U-2,U-1]
 samples=list(itertools.product(ed,repeat=4))+[tuple(rnd.getrandbits(64) for _ in range(4)) for _ in range(4096)]
 raw=[0,1,127,255,256,511,2**31-1,2**31,2**32-1]+[rnd.getrandbits(32) for _ in range(4096)]
 with tempfile.TemporaryDirectory(prefix='linux-c-refine-',dir='.') as t:
  d=P(t).resolve();lib,sh,ch=build(d,'original',c_source(body,xp,xg));h=hashlib.sha256()
  for a,an,b,bn in samples:
   expect=int(vrm_eval(expected,a,an,b,bn));actual=lib.harness_vrm(a,an,b,bn);assert actual==expect
   h.update(bytes([actual]))
  for r in raw:
   for mode in [0,1]:
    actual=lib.harness_exit(r,mode);assert actual==(r%256)*256;h.update(actual.to_bytes(2,'little'))
  mutant,_,_=build(d,'overlap_touch',c_source(body.replace('end_old > start_new','end_old >= start_new'),xp,xg))
  rejected=sum(mutant.harness_vrm(*x)!=lib.harness_vrm(*x) for x in samples);assert rejected>0
  mutant2,_,_=build(d,'exit_mask',c_source(body,xp.replace('0xff','0x7f'),xg))
  rejected2=sum(mutant2.harness_exit(r,0)!=lib.harness_exit(r,0) for r in raw);assert rejected2>0
  out={'scope':'actual independently compiled isolated C harness of exact pinned excerpts; actual kernel compiler/link/machine code/ABI/side effects not proved','original_object_sha256':sh,'generated_source_sha256':ch,'overlap_inputs':len(samples),'exit_inputs_each':len(raw),'output_sha256':h.hexdigest(),'compiled_mutants':{'overlap_touch_mismatches':rejected,'exit_mask_mismatches':rejected2},'compiler_version':subprocess.check_output(['cc','--version'],text=True).splitlines()[0]}
  print(json.dumps(out,sort_keys=True))
if __name__=='__main__':main()
