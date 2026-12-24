#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/ptrace.h>
#include <sys/user.h>
#include <dlfcn.h>
#include <errno.h>
typedef uint64_t(*native_fn)(const uint8_t*,uint64_t,uint8_t*,uint64_t,uint64_t);
static __attribute__((noinline)) uint64_t scalar(const uint8_t*s,uint64_t n,uint8_t*out,uint64_t outn,uint64_t kind){
 if(kind||outn!=n*8)return 0;
 uint32_t*t=(uint32_t*)out;
 for(uint64_t i=0;i<n;i++){uint8_t q=s[i];t[2*i]=(q&8)?0x3f800000u:0xbf800000u;t[2*i+1]=(q&128)?0x3f800000u:0xbf800000u;}
 return n;
}
static volatile uint64_t sink;
static __attribute__((noinline)) void bracket(native_fn f,uint8_t*s,uint64_t n,uint8_t*d){
 asm volatile("int3":::"memory");sink=f(s,n,d,n*8,0);asm volatile("int3":::"memory");
}
static int count(native_fn f,uint64_t n,const char*name){
 uint8_t*s=malloc(n);uint8_t*d=aligned_alloc(8,n*8);if(!s||!d)return 1;
 for(uint64_t i=0;i<n;i++)s[i]=(uint8_t)(i*73+19);
 pid_t p=fork();if(p<0)return 1;
 if(p==0){if(ptrace(PTRACE_TRACEME,0,0,0)){perror("traceme");_exit(3);}raise(SIGSTOP);bracket(f,s,n,d);_exit(sink==n?0:2);}
 int status;waitpid(p,&status,0);if(!WIFSTOPPED(status)){fprintf(stderr,"ptrace start refused\n");return 2;}
 ptrace(PTRACE_CONT,p,0,0);waitpid(p,&status,0);if(!WIFSTOPPED(status)||WSTOPSIG(status)!=SIGTRAP){fprintf(stderr,"first marker failed\n");return 2;}
 uint64_t steps=0;
 for(;;){
  struct user_regs_struct regs;if(ptrace(PTRACE_GETREGS,p,0,&regs)){perror("regs");return 2;}
  errno=0;long word=ptrace(PTRACE_PEEKTEXT,p,(void*)regs.rip,0);if(word==-1&&errno){perror("peek");return 2;}
  if((word&255)==0xcc)break;
  if(ptrace(PTRACE_SINGLESTEP,p,0,0)){perror("step");return 2;}
  waitpid(p,&status,0);if(!WIFSTOPPED(status)||WSTOPSIG(status)!=SIGTRAP){fprintf(stderr,"trace signal\n");return 2;}
  if(++steps>3000000){fprintf(stderr,"count bound\n");return 2;}
 }
 // Skip the second int3 by continuing and suppressing its SIGTRAP.
 ptrace(PTRACE_CONT,p,0,0);waitpid(p,&status,0);
 if(WIFSTOPPED(status)&&WSTOPSIG(status)==SIGTRAP){ptrace(PTRACE_CONT,p,0,0);waitpid(p,&status,0);}
 if(!WIFEXITED(status)||WEXITSTATUS(status))return 3;
 printf("%s n=%llu bracket_dynamic_instructions=%llu\n",name,(unsigned long long)n,(unsigned long long)steps);
 free(s);free(d);return 0;
}
int main(){
 const char* paths[]={"./prior_lut.so","./librattle_pair.so","./librattle_pair.so","./libopt_native.so","./libopt_ivy.so"};
 const char* symbols[]={"rattle_bink_sign4","rattle_bink_sign4_direct","rattle_bink_sign4_arith","optimized_c","optimized_c"};
 const char* labels[]={"rattle_lut","rattle_direct","rattle_arith","c_native","c_ivy"};
 native_fn fs[5];
 for(int a=0;a<5;a++){void*h=dlopen(paths[a],RTLD_NOW|RTLD_LOCAL);if(!h){puts(dlerror());return 1;}fs[a]=(native_fn)dlsym(h,symbols[a]);if(!fs[a])return 1;}
 for(int n=16;n<=4096;n*=16){if(count(scalar,n,"scalar_c"))return 2;for(int a=0;a<5;a++)if(count(fs[a],n,labels[a]))return 2;}return 0;
}
