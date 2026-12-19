#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
extern char **environ;
static double ms(struct timespec t){return 1000.*t.tv_sec+t.tv_nsec*1.e-6;}
static double tm(struct timeval t){return 1000.*t.tv_sec+t.tv_usec*1.e-3;}
int main(int argc,char **argv){
 if(argc<5)return 2;
 int cpu=atoi(argv[3]), p[2], status; pid_t pid; struct rusage r;
 cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu,&set);
 if(sched_setaffinity(0,sizeof set,&set)||pipe(p))return 3;
 posix_spawn_file_actions_t a;
 if(posix_spawn_file_actions_init(&a)||posix_spawn_file_actions_addopen(&a,0,argv[1],O_RDONLY,0)||
   posix_spawn_file_actions_adddup2(&a,p[1],1)||posix_spawn_file_actions_addclose(&a,p[0])||
   posix_spawn_file_actions_addclose(&a,p[1]))return 4;
 struct timespec t0,t1;clock_gettime(CLOCK_MONOTONIC,&t0);
 int e=posix_spawn(&pid,argv[4],&a,NULL,&argv[4],environ);close(p[1]);
 if(e)return 5;
 while(wait4(pid,&status,0,&r)<0)if(errno!=EINTR)return 6;
 clock_gettime(CLOCK_MONOTONIC,&t1);
 if(!WIFEXITED(status)||WEXITSTATUS(status))return 7;
 char buf[96]={0};ssize_t n=read(p[0],buf,sizeof(buf)-1);close(p[0]);
 if(n<=0)return 8;
 char *end;unsigned long long got=strtoull(buf,&end,10);if(end==buf||(*end!='\n'&&*end))return 9;
 if(got!=strtoull(argv[2],0,10))return 10;
 printf("%.6f %ld %.6f %.6f\n",ms(t1)-ms(t0),r.ru_maxrss,tm(r.ru_utime),tm(r.ru_stime));
}
