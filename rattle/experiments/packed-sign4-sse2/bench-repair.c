#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>
#include <sys/resource.h>
#include <cpuid.h>
typedef uint64_t(*fn)(const uint8_t*,uint64_t,uint8_t*,uint64_t,uint64_t);
extern uint64_t optimized_c(const uint8_t*,uint64_t,uint8_t*,uint64_t,uint64_t);
static double now(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC_RAW,&ts);return ts.tv_sec+ts.tv_nsec/1e9;}
static int cmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static void ref(const uint8_t*s,size_t n,uint8_t*out,int kind){
 for(size_t i=0;i<n;i++){uint8_t b=s[i];if(kind==0){uint32_t w[2]={(b&8)?0x3f800000u:0xbf800000u,(b&128)?0x3f800000u:0xbf800000u};memcpy(out+8*i,w,8);}
 else{uint16_t pos=kind==1?0x3f80:0x3c00;uint16_t w[2]={(uint16_t)(pos|((b&8)?0:0x8000)),(uint16_t)(pos|((b&128)?0:0x8000))};memcpy(out+4*i,w,4);}}
}
int main(void){
 unsigned a,b,c,d,avx=0,avx2=0;
 if(__get_cpuid(1,&a,&b,&c,&d))avx=(c>>28)&1;
 if(__get_cpuid_max(0,0)>=7){__cpuid_count(7,0,a,b,c,d);avx2=(b>>5)&1;}
 printf("CPUID AVX=%u AVX2=%u\n",avx,avx2);fflush(stdout);if(!avx)return 10;
 void*h=dlopen("../librattle_pair.so",RTLD_NOW|RTLD_LOCAL);if(!h){puts(dlerror());return 1;}
 void*h2=dlopen("./librattle_bitloop.so",RTLD_NOW|RTLD_LOCAL);if(!h2){puts(dlerror());return 1;}
 void*h3=dlopen("./libsign_sse2.so",RTLD_NOW|RTLD_LOCAL);if(!h3){puts(dlerror());return 1;}
 fn f[5]={(fn)dlsym(h,"rattle_bink_sign4_direct"),(fn)dlsym(h,"rattle_bink_sign4_arith"),(fn)dlsym(h2,"rattle_bink_sign4_bitloop"),(fn)dlsym(h3,"rattle_bink_sign4_sse2"),optimized_c};for(int m=0;m<5;m++)if(!f[m])return 2;
 const char*names[]={"baseline_direct","baseline_arith","rattle_bitloop","rattle_emitted_sse2","c_ivy_o3"};
 const size_t sizes[]={4096,65536,262144};double start=now();
 for(int j=0;j<3;j++){size_t n=sizes[j];uint8_t*s=malloc(n);if(!s)return 3;uint32_t r=9064;for(size_t i=0;i<n;i++){r=r*1664525u+1013904223u;s[i]=(uint8_t)(r>>24);}
 for(int k=0;k<3;k++){size_t bytes=n*(k==0?8:4);uint8_t*out=aligned_alloc(64,bytes),*expected=aligned_alloc(64,bytes);if(!out||!expected)return 4;
 memset(out,0,bytes);ref(s,n,expected,k);
 for(int m=0;m<5;m++){if(f[m](s,n,out,bytes,k)!=n||memcmp(out,expected,bytes))return 5;}
 double t[5][7];int repeat=j==0?16:j==1?4:2;
 for(int round=0;round<7;round++)for(int p=0;p<5;p++){int m=(p+round)%5;double a=now();for(int q=0;q<repeat;q++)if(f[m](s,n,out,bytes,k)!=n)return 6;double elapsed=now()-a;t[m][round]=elapsed/repeat;
 if(memcmp(out,expected,bytes))return 7;
 if(now()-start>12.0)return 8;
 }
 for(int m=0;m<5;m++){qsort(t[m],7,sizeof(double),cmp);printf("n=%zu kind=%d arm=%s seconds=%.9f logical_GB_s=%.6f\n",n,k,names[m],t[m][3],(n+bytes)/t[m][3]/1e9);}
 free(out);free(expected);
 }free(s);}
 struct rusage u;getrusage(RUSAGE_SELF,&u);printf("ALL_EXACT_GETH_BENCH_PASS peak_rss_kib=%ld total_sec=%.6f\n",u.ru_maxrss,now()-start);
 return 0;
}
