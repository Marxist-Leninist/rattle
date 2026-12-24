// Independent same-NTT C comparator; no C code used in Rattle native implementation.
#include <stdint.h>
#include <stddef.h>
#define P0 2013265921ULL
#define P1 1811939329ULL
#define MAXN 67108864ULL
#define MAXL 33554432ULL
static inline uint64_t mm(uint64_t a,uint64_t b,int p){return p?(a*b)%P1:(a*b)%P0;}
static inline uint64_t modp(int p){return p?P1:P0;}
static uint64_t pw(uint64_t a,uint64_t e,int p){uint64_t r=1;while(e){if(e&1)r=mm(r,a,p);e>>=1;if(e)a=mm(a,a,p);}return r;}
static int valid(const uint32_t*a,uint64_t n){uintptr_t x=(uintptr_t)a;return x&&x<=281474976710656ULL&&!(x&3)&&n&&n<=MAXN;}
static int sep(const uint32_t*a,uint64_t an,const uint32_t*b,uint64_t bn){uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x+4*an<=y||y+4*bn<=x;}
static int tr(uint32_t*a,uint64_t n,int prime,int inv){
 uint64_t p=modp(prime),g=prime?13:31,j=0;
 for(uint64_t i=1;i<n;i++){uint64_t bit=n>>1;while(bit&&(j&bit)){j^=bit;bit>>=1;}if(!bit)return 0;j^=bit;if(j>=n)return 0;if(i<j){uint32_t t=a[i];a[i]=a[j];a[j]=t;}}
 for(uint64_t len=2;len<=n;len*=2){
  uint64_t half=len>>1,e=(p-1)/len,root=pw(g,inv?p-1-e:e,prime);
  for(uint64_t block=0;block<n;block+=len){
   if(block+len>n)return 0;uint64_t w=1;
   for(uint64_t k=0;k<half;k++){
    uint64_t u=a[block+k],v=mm(a[block+k+half],w,prime),sum=u+v;
    a[block+k]=(uint32_t)(sum>=p?sum-p:sum);
    a[block+k+half]=(uint32_t)(u>=v?u-v:u+p-v);
    w=mm(w,root,prime);
   }
  }
 }
 if(inv){uint64_t ni=pw(n,p-2,prime);for(uint64_t i=0;i<n;i++)a[i]=(uint32_t)mm(a[i],ni,prime);}
 return 1;
}
static void fill(const uint32_t*a,uint64_t la,const uint32_t*b,uint64_t lb,uint32_t*x,uint32_t*y,uint64_t n){for(uint64_t i=0;i<n;i++){x[i]=i<la?a[i]:0;y[i]=i<lb?b[i]:0;}}
static void pwis(uint32_t*x,const uint32_t*y,uint64_t n,int p){for(uint64_t i=0;i<n;i++)x[i]=(uint32_t)mm(x[i],y[i],p);}
uint64_t c_ntt_mul(const uint32_t*a,uint64_t la,const uint32_t*b,uint64_t lb,uint32_t*out,uint64_t outcap,uint32_t*x,uint32_t*y,uint64_t n,uint32_t*r0,uint64_t convcap,uint64_t budget){
 if(!la||!lb||la>MAXL||lb>MAXL||outcap!=la+lb)return 0;
 uint64_t conv=la+lb-1,exact=1;while(exact<conv)exact*=2;
 if(n!=exact||n>MAXN||convcap!=conv||budget<8*n+4*conv)return 0;
 if(!valid(a,la)||!valid(b,lb)||!valid(out,outcap)||!valid(x,n)||!valid(y,n)||!valid(r0,conv))return 0;
 if(!sep(a,la,out,outcap)||!sep(a,la,x,n)||!sep(a,la,y,n)||!sep(a,la,r0,conv)||!sep(b,lb,out,outcap)||!sep(b,lb,x,n)||!sep(b,lb,y,n)||!sep(b,lb,r0,conv)||!sep(out,outcap,x,n)||!sep(out,outcap,y,n)||!sep(out,outcap,r0,conv)||!sep(x,n,y,n)||!sep(x,n,r0,conv)||!sep(y,n,r0,conv))return 0;
 for(uint64_t i=0;i<la;i++)if(a[i]>=10000)return 0;
 for(uint64_t i=0;i<lb;i++)if(b[i]>=10000)return 0;
 fill(a,la,b,lb,x,y,n);if(!tr(x,n,0,0)||!tr(y,n,0,0))return 0;pwis(x,y,n,0);if(!tr(x,n,0,1))return 0;
 for(uint64_t i=0;i<conv;i++)r0[i]=x[i];
 fill(a,la,b,lb,x,y,n);if(!tr(x,n,1,0)||!tr(y,n,1,0))return 0;pwis(x,y,n,1);if(!tr(x,n,1,1))return 0;
 uint64_t bound=(la<lb?la:lb)*99980001ULL,c=0;
 for(uint64_t i=0;i<conv;i++){
  uint64_t u=r0[i],v=x[i];if(u>=P0||v>=P1)return 0;
  uint64_t delta=(v+P1-(u%P1))%P1,t=(P1-(9*delta)%P1)%P1,coef=u+P0*t;
  if(coef>bound||c>335510765568ULL)return 0;
  uint64_t z=coef+c;y[i]=(uint32_t)(z%10000);c=z/10000;
 }
 if(c>=10000)return 0;
 uint64_t used=conv+1;if(!c){used=conv;while(used>1&&!y[used-1])used--;}
 for(uint64_t i=0;i<conv;i++)out[i]=y[i];out[conv]=(uint32_t)c;return used;
}
