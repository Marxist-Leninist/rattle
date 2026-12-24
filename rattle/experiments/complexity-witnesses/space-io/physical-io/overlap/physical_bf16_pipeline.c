#define _GNU_SOURCE
#include <errno.h>
#include <dlfcn.h>
#include <pthread.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#define INPUT (4u*1024u*1024u)
#define CHUNK (64u*1024u)
#define ALIGN 4096u
typedef struct {uint64_t read_bytes,write_bytes,cancelled_write_bytes,rchar,wchar;} io_t;
typedef struct {long rss,pss,hwm;} mem_t;
static void fail(const char *s){perror(s);exit(2);}
static io_t io(void){
 io_t r={0}; FILE*f=fopen("/proc/self/io","r");if(!f)fail("proc/io");
 char key[64];uint64_t v;int seen=0;
 while(fscanf(f,"%63s %"SCNu64,key,&v)==2){
  if(!strcmp(key,"read_bytes:")){r.read_bytes=v;seen|=1;}
  if(!strcmp(key,"write_bytes:")){r.write_bytes=v;seen|=2;}
  if(!strcmp(key,"cancelled_write_bytes:")){r.cancelled_write_bytes=v;seen|=4;}
  if(!strcmp(key,"rchar:"))r.rchar=v;
  if(!strcmp(key,"wchar:"))r.wchar=v;
 }
 fclose(f);if(seen!=7){fprintf(stderr,"missing proc io counters\n");exit(2);}return r;
}
static mem_t memory(void){
 mem_t m={-1,-1,-1};char line[256];long q;
 FILE*f=fopen("/proc/self/smaps_rollup","r");if(!f)fail("smaps_rollup");
 while(fgets(line,sizeof line,f)){if(sscanf(line,"Rss: %ld kB",&q)==1)m.rss=q;if(sscanf(line,"Pss: %ld kB",&q)==1)m.pss=q;}fclose(f);
 f=fopen("/proc/self/status","r");if(!f)fail("status");while(fgets(line,sizeof line,f))if(sscanf(line,"VmHWM: %ld kB",&q)==1)m.hwm=q;fclose(f);
 if(m.rss<0||m.pss<0||m.hwm<0){fprintf(stderr,"missing memory counters\n");exit(2);}return m;
}
static void sample(mem_t*peak){mem_t m=memory();if(m.rss>peak->rss)peak->rss=m.rss;if(m.pss>peak->pss)peak->pss=m.pss;if(m.hwm>peak->hwm)peak->hwm=m.hwm;}
static void *alloc_aligned(size_t n){void*p=NULL;int e=posix_memalign(&p,ALIGN,n);if(e){errno=e;fail("alloc");}return p;}
static uint64_t nanos(void){struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))fail("clock");return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
typedef uint64_t(*sign_pair_fn)(const uint8_t*,uint64_t,uint8_t*,uint64_t,uint64_t);
typedef struct {int in,out;size_t block;unsigned index,workers;uint8_t*x,*y;sign_pair_fn fn;uint64_t read_ns,write_ns,compute_ns,read_calls,write_calls,compute_calls;} worker_t;
static void pread_exact(worker_t*w,size_t n,off_t off){
 uint8_t*p=w->x;while(n){uint64_t a=nanos();ssize_t v=pread(w->in,p,n,off);w->read_ns+=nanos()-a;w->read_calls++;
 if(v<0&&errno==EINTR)continue;
 if(v<=0||v%ALIGN){if(!v)errno=EIO;fail("pread");}
 p+=v;off+=v;n-=v;}
}
static void pwrite_exact(worker_t*w,size_t n,off_t off){
 uint8_t*p=w->y;while(n){uint64_t a=nanos();ssize_t v=pwrite(w->out,p,n,off);w->write_ns+=nanos()-a;w->write_calls++;
 if(v<0&&errno==EINTR)continue;
 if(v<=0||v%ALIGN){if(!v)errno=EIO;fail("pwrite");}
 p+=v;off+=v;n-=v;}
}
static void *worker(void*arg){
 worker_t*w=arg;for(size_t off=w->index*w->block;off<INPUT;off+=w->workers*w->block){
  pread_exact(w,w->block,(off_t)off);
  uint64_t a=nanos();uint64_t r=w->fn(w->x,w->block,w->y,4*w->block,1);w->compute_ns+=nanos()-a;w->compute_calls++;
  if(r!=w->block){fprintf(stderr,"Rattle kernel extent rejected\n");exit(2);}
  pwrite_exact(w,w->block*4,(off_t)(off*4));
 }return NULL;
}
int main(int argc,char **argv){
 if(argc!=5){fprintf(stderr,"usage: pipeline workers input output /absolute/trusted/library.so\n");return 2;}
 unsigned workers=!strcmp(argv[1],"1")?1:!strcmp(argv[1],"2")?2:0;if(!workers)return 2;
 // Same 256KiB total input-payload capacity, 1MiB output capacity.
 size_t block=256u*1024u/workers;
 void*h=dlopen(argv[4],RTLD_NOW|RTLD_LOCAL);if(!h){fprintf(stderr,"%s\n",dlerror());return 2;}
 sign_pair_fn fn=(sign_pair_fn)dlsym(h,"rattle_bink_sign4");if(!fn)return 2;
 int in=open(argv[2],O_RDONLY|O_DIRECT|O_CLOEXEC);if(in<0)fail("direct input");
 struct stat st;if(fstat(in,&st)||st.st_size!=INPUT||!S_ISREG(st.st_mode))return 2;
 int out=open(argv[3],O_RDWR|O_CREAT|O_EXCL|O_DIRECT|O_CLOEXEC,0600);if(out<0)fail("exclusive direct output");
 mem_t baseline=memory(),peak=baseline;io_t before=io();uint64_t begin=nanos();
 worker_t ws[2]={0};pthread_t ids[2];pthread_attr_t attr;uint64_t setup_ns,worker_wall_ns;
 for(unsigned i=0;i<workers;i++){
  ws[i].in=in;ws[i].out=out;ws[i].workers=workers;ws[i].index=i;ws[i].block=block;ws[i].fn=fn;
  ws[i].x=alloc_aligned(block);ws[i].y=alloc_aligned(4*block);
  memset(ws[i].x,0,block);memset(ws[i].y,0,4*block); // matched touch both payloads
 }
 sample(&peak);setup_ns=nanos()-begin;uint64_t work_start=nanos();
 if(workers==1){worker(&ws[0]);}
 else{
  int e=pthread_attr_init(&attr);if(e){errno=e;fail("attr");}
  e=pthread_attr_setstacksize(&attr,256u*1024u);if(e){errno=e;fail("stack size");}
  for(unsigned i=0;i<workers;i++){e=pthread_create(&ids[i],&attr,worker,&ws[i]);if(e){errno=e;fail("create");}}
  sample(&peak); // sample stacks while workers may be alive
  for(unsigned i=0;i<workers;i++){e=pthread_join(ids[i],NULL);if(e){errno=e;fail("join");}}
  pthread_attr_destroy(&attr);
 }
 worker_wall_ns=nanos()-work_start;uint64_t a=nanos();if(fsync(out))fail("fsync");uint64_t sync_ns=nanos()-a;uint64_t elapsed=nanos()-begin;
 sample(&peak);io_t after=io();struct stat ost;if(fstat(out,&ost)||ost.st_size!=4*INPUT)return 2;
 uint64_t rn=0,wn=0,cn=0,rc=0,wc=0,cc=0;
 for(unsigned i=0;i<workers;i++){rn+=ws[i].read_ns;wn+=ws[i].write_ns;cn+=ws[i].compute_ns;rc+=ws[i].read_calls;wc+=ws[i].write_calls;cc+=ws[i].compute_calls;}
 if(close(in)||close(out))fail("close");
 for(unsigned i=0;i<workers;i++){free(ws[i].x);free(ws[i].y);}dlclose(h);
 printf("{\"workers\":%u,\"block_bytes\":%zu,\"buffer_capacity_bytes\":%zu,\"stack_reserve_per_worker_bytes\":%u,\"elapsed_ns\":%"PRIu64",\"setup_ns\":%"PRIu64",\"worker_wall_ns\":%"PRIu64",\"sync_ns\":%"PRIu64",\"read_sum_ns\":%"PRIu64",\"write_sum_ns\":%"PRIu64",\"compute_sum_ns\":%"PRIu64",\"read_calls\":%"PRIu64",\"write_calls\":%"PRIu64",\"compute_calls\":%"PRIu64",\"input_bytes\":%u,\"output_bytes\":%u,\"rss_baseline_kib\":%ld,\"rss_sampled_peak_kib\":%ld,\"pss_baseline_kib\":%ld,\"pss_sampled_peak_kib\":%ld,\"vmhwm_kib\":%ld,\"read_bytes\":%"PRIu64",\"write_bytes\":%"PRIu64",\"cancelled_write_bytes\":%"PRIu64"}\n",workers,block,workers*block*5,workers==2?256u*1024u:0u,elapsed,setup_ns,worker_wall_ns,sync_ns,rn,wn,cn,rc,wc,cc,INPUT,4*INPUT,baseline.rss,peak.rss,baseline.pss,peak.pss,peak.hwm,after.read_bytes-before.read_bytes,after.write_bytes-before.write_bytes,after.cancelled_write_bytes-before.cancelled_write_bytes);
 return 0;
}
