#define _GNU_SOURCE
#include <sys/ptrace.h>
#include <sys/wait.h>
#include <sys/user.h>
#include <unistd.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
extern int64_t traced(void *,const uint64_t *,size_t,uint64_t *,size_t,uint64_t);
extern char trace_after;
__asm__(".text\n.globl traced\n.type traced,@function\ntraced:\n mov %rdi,%rax\n mov %rsi,%rdi\n mov %rdx,%rsi\n mov %rcx,%rdx\n mov %r8,%rcx\n mov %r9,%r8\n sub $8,%rsp\n int3\n call *%rax\n.globl trace_after\ntrace_after:\n add $8,%rsp\n ret\n.size traced,.-traced\n");
static void die(const char *s){perror(s);exit(2);}
static uint64_t count(const char *lib,int n,int pattern,int offset){
 void *h=dlopen(lib,RTLD_NOW|RTLD_LOCAL);if(!h){fprintf(stderr,"%s\n",dlerror());exit(2);}void *fn=dlsym(h,"sg_mul3");if(!fn)exit(2);
 size_t len=6u*n;uint64_t *buf=aligned_alloc(64,(len*8+128+63)&~63ul),*dest=aligned_alloc(64,(len*8+128+63)&~63ul);if(!buf||!dest)exit(2);uint64_t *x=buf+offset,*y=dest+offset;for(size_t i=0;i<len;i++)x[i]=(pattern==0?0:pattern==1?999999999:(i*1234567891ull+31)%1000000000);
 pid_t pid=fork();if(pid<0)die("fork");if(pid==0){if(ptrace(PTRACE_TRACEME,0,0,0)<0)_exit(3);raise(SIGSTOP);int64_t rc=traced(fn,x,len,y,len,n);if(rc)_exit(4);for(size_t i=0;i<len;i+=6){uint64_t t0=x[i]*x[i+3],t1=x[i]*x[i+4]+x[i+1]*x[i+3]+t0/1000000000,t2=x[i]*x[i+5]+x[i+1]*x[i+4]+x[i+2]*x[i+3]+t1/1000000000,t3=x[i+1]*x[i+5]+x[i+2]*x[i+4]+t2/1000000000,t4=x[i+2]*x[i+5]+t3/1000000000;uint64_t e[]={t0%1000000000,t1%1000000000,t2%1000000000,t3%1000000000,t4%1000000000,t4/1000000000};for(int j=0;j<6;j++)if(y[i+j]!=e[j])_exit(5);}_exit(0);}
 int st;if(waitpid(pid,&st,0)!=pid||!WIFSTOPPED(st)||WSTOPSIG(st)!=SIGSTOP)die("initial stop");if(ptrace(PTRACE_SETOPTIONS,pid,0,PTRACE_O_EXITKILL)<0)die("setoptions");if(ptrace(PTRACE_CONT,pid,0,0)<0)die("continue");if(waitpid(pid,&st,0)!=pid||!WIFSTOPPED(st)||WSTOPSIG(st)!=SIGTRAP)die("breakpoint");
 uint64_t k=0;struct user_regs_struct regs;for(;;){if(ptrace(PTRACE_GETREGS,pid,0,&regs)<0)die("getregs");if(regs.rip==(uintptr_t)&trace_after)break;if(k>=2000000){fprintf(stderr,"step limit\n");exit(2);}if(ptrace(PTRACE_SINGLESTEP,pid,0,0)<0)die("step");if(waitpid(pid,&st,0)!=pid||!WIFSTOPPED(st)||WSTOPSIG(st)!=SIGTRAP)die("step stop");k++;}
 if(ptrace(PTRACE_CONT,pid,0,0)<0)die("finish");if(waitpid(pid,&st,0)!=pid||!WIFEXITED(st)||WEXITSTATUS(st)){fprintf(stderr,"child result %d\n",st);exit(2);}free(buf);free(dest);dlclose(h);return k;
}
int main(int argc,char **argv){if(argc!=3)return 2;int rows[]={1,2,4,8,16,32};for(int i=0;i<6;i++)for(int p=0;p<3;p++)for(int off=0;off<2;off++)printf("%d,%d,%d,%" PRIu64 ",%" PRIu64 "\n",rows[i],p,off,count(argv[1],rows[i],p,off),count(argv[2],rows[i],p,off));return 0;}
