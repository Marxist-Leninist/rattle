// Source-only candidate. One thread per token; no atomics.
// Launch wrapper must verify nonaliasing/allocated buffer spans; output unchanged on invalid rows except valid flag.
#include <stdint.h>
#include <math.h>
extern "C" __global__ void stable_router_topk(const float* s,const uint8_t* mask,
 uint32_t* out,uint8_t* valid,uint32_t rows,uint32_t experts,uint32_t k) {
 uint32_t r=blockIdx.x*blockDim.x+threadIdx.x;
 if(r>=rows) return;
 if(experts==0||experts>256||k==0||k>8){valid[r]=0;return;}
 uint32_t n=0; uint32_t best[8]; float value[8];
 for(uint32_t i=0;i<experts;i++){
  uint64_t a=(uint64_t)r*experts+i; uint8_t m=mask[a];
  if(m>1){valid[r]=0;return;} if(!m)continue;
  float x=s[a]; if(!isfinite(x)){valid[r]=0;return;}
  uint32_t p=0;
  while(p<n && (value[p]>x || (value[p]==x && best[p]<i)))p++;
  if(p>=k)continue;
  if(n<k)n++;
  for(uint32_t j=n-1;j>p;j--){best[j]=best[j-1];value[j]=value[j-1];}
  best[p]=i;value[p]=x;
 }
 if(n!=k){valid[r]=0;return;}
 for(uint32_t j=0;j<k;j++)out[(uint64_t)r*k+j]=best[j];
 valid[r]=1;
}
