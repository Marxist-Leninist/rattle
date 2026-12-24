#define _GNU_SOURCE
#include <errno.h>
#include <dlfcn.h>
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
static uint64_t nanos(void);
static uint64_t read_ns,write_ns,compute_ns,sync_ns,read_calls,write_calls,compute_calls,sync_calls;
static void full_read(int fd,void*p,size_t n){while(n){uint64_t a=nanos();ssize_t r=read(fd,p,n);read_ns+=nanos()-a;read_calls++;if(r<0&&errno==EINTR)continue;if(r<=0||r%ALIGN){if(!r)errno=EIO;fail("direct read");}p=(char*)p+r;n-=r;}}
static void full_write(int fd,const void*p,size_t n){while(n){uint64_t a=nanos();ssize_t r=write(fd,p,n);write_ns+=nanos()-a;write_calls++;if(r<0&&errno==EINTR)continue;if(r<=0||r%ALIGN){if(!r)errno=EIO;fail("direct write");}p=(const char*)p+r;n-=r;}}
static int new_file(const char*p){int fd=open(p,O_RDWR|O_CREAT|O_EXCL|O_DIRECT|O_CLOEXEC,0600);if(fd<0)fail("exclusive O_DIRECT output");return fd;}
static void exact_sync(int fd){uint64_t a=nanos();int rc=fsync(fd);sync_ns+=nanos()-a;sync_calls++;if(rc<0)fail("fsync");}
static void exact_close(int fd){if(close(fd)<0)fail("close");}
typedef uint64_t(*sign_pair_fn)(const uint8_t*,uint64_t,uint8_t*,uint64_t,uint64_t);
static sign_pair_fn sign_pair;
static void transform(const uint8_t*x,uint8_t*y,size_t n){if(sign_pair(x,n,y,4*n,1)!=n){fprintf(stderr,"Rattle sign pair rejected extent\n");exit(2);}}
static uint64_t nanos(void){struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))fail("clock");return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
int main(int argc,char**argv){
 if(argc!=7){fprintf(stderr,"usage: physical materialized|streamed|spilled input output spill /absolute/trusted/library.so\n");return 2;}
 int mode=!strcmp(argv[1],"materialized")?0:!strcmp(argv[1],"streamed")?1:!strcmp(argv[1],"spilled")?2:-1;
 if(mode<0)return 2;
 void*h=dlopen(argv[5],RTLD_NOW|RTLD_LOCAL);if(!h){fprintf(stderr,"%s\n",dlerror());return 2;}sign_pair=(sign_pair_fn)dlsym(h,"rattle_bink_sign4");if(!sign_pair){fprintf(stderr,"symbol missing\n");return 2;}
 int in=open(argv[2],O_RDONLY|O_DIRECT|O_CLOEXEC);if(in<0)fail("O_DIRECT input");
 struct stat st;if(fstat(in,&st)||st.st_size!=INPUT||!S_ISREG(st.st_mode)){fprintf(stderr,"input shape invalid\n");return 2;}
 int out=new_file(argv[3]); int spill=-1;if(mode==2)spill=new_file(argv[4]);
 char*end=NULL;unsigned long q=strtoul(argv[6],&end,10);if(!end||*end||((mode==0&&q!=0)||(mode!=0&&q!=64&&q!=256&&q!=1024&&q!=4096))||mode==2)return 2;
 size_t cap=mode==0?INPUT:q*1024;
 if(INPUT%cap)return 2;
 mem_t baseline=memory(),peak=baseline;io_t before=io();uint64_t begin=nanos();
 uint8_t*x=alloc_aligned(cap);uint8_t*y=alloc_aligned(cap*4);
 for(size_t off=0;off<INPUT;off+=cap){
  full_read(in,x,cap);uint64_t a=nanos();transform(x,y,cap);compute_ns+=nanos()-a;compute_calls++;
  if(!off)sample(&peak); // capture both buffers live and touched
  full_write(mode==2?spill:out,y,cap*4);
 }
 if(mode==2){exact_sync(spill);if(lseek(spill,0,SEEK_SET)!=0)fail("seek spill");
  for(size_t off=0;off<4*INPUT;off+=cap*4){full_read(spill,y,cap*4);full_write(out,y,cap*4);}
  exact_close(spill);
 }
 exact_sync(out);uint64_t elapsed=nanos()-begin;
 sample(&peak);io_t after=io();
 struct stat ost;if(fstat(out,&ost)||ost.st_size!=4*INPUT){fprintf(stderr,"output shape invalid\n");return 2;}
 struct rusage ru;if(getrusage(RUSAGE_SELF,&ru))fail("rusage");
 exact_close(in);exact_close(out);free(x);free(y);dlclose(h);
 printf("{\"mode\":\"%s\",\"elapsed_ns\":%"PRIu64",\"input_bytes\":%u,\"output_bytes\":%u,\"buffer_capacity_bytes\":%zu,\"rss_baseline_kib\":%ld,\"rss_sampled_peak_kib\":%ld,\"pss_baseline_kib\":%ld,\"pss_sampled_peak_kib\":%ld,\"vmhwm_kib\":%ld,\"ru_maxrss_kib\":%ld,\"read_bytes\":%"PRIu64",\"write_bytes\":%"PRIu64",\"cancelled_write_bytes\":%"PRIu64",\"rchar\":%"PRIu64",\"wchar\":%"PRIu64",\"read_ns\":%"PRIu64",\"write_ns\":%"PRIu64",\"compute_ns\":%"PRIu64",\"sync_ns\":%"PRIu64",\"read_calls\":%"PRIu64",\"write_calls\":%"PRIu64",\"compute_calls\":%"PRIu64",\"sync_calls\":%"PRIu64",\"direct\":true}\n",argv[1],elapsed,INPUT,4*INPUT,cap*5,baseline.rss,peak.rss,baseline.pss,peak.pss,peak.hwm,ru.ru_maxrss,after.read_bytes-before.read_bytes,after.write_bytes-before.write_bytes,after.cancelled_write_bytes-before.cancelled_write_bytes,after.rchar-before.rchar,after.wchar-before.wchar,read_ns,write_ns,compute_ns,sync_ns,read_calls,write_calls,compute_calls,sync_calls);
 return 0;
}
