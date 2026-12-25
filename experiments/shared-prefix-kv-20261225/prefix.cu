// Independent CUDA candidate, no device test yet. Research scope: decode only,
// FP32, B<=8, GQA ratio<=16, D<=128. One block per KV head per ray group.
// Each token's prefix K/V is staged once in shared memory across all query rows.
// The per-row scalar accumulation prioritizes correctness, not Tensor Core speed.
#include <cuda_runtime.h>
#include <math.h>
#define MAX_D 128
struct State { float m,z; float o[MAX_D]; };
__device__ void clear(State& s,int d){s.m=-CUDART_INF_F;s.z=0;for(int i=0;i<d;i++)s.o[i]=0;}
__device__ bool add(State& s,const float* q,const float* k,const float* v,int d,float scale){
  float score=0;
  for(int i=0;i<d;i++){ if(!isfinite(q[i])||!isfinite(k[i])||!isfinite(v[i]))return false;score+=q[i]*k[i]; }
  score*=scale;if(!isfinite(score))return false;
  float m=s.z==0?score:fmaxf(s.m,score);
  float a=s.z==0?0:expf(s.m-m), b=expf(score-m);
  s.z=s.z*a+b;for(int i=0;i<d;i++)s.o[i]=s.o[i]*a+b*v[i];s.m=m;
  return isfinite(s.z);
}
__device__ bool merge(State& a,const State& b,int d){
  if(b.z==0)return true;if(a.z==0){a=b;return true;}
  float m=fmaxf(a.m,b.m),u=expf(a.m-m),v=expf(b.m-m);
  a.z=u*a.z+v*b.z;for(int i=0;i<d;i++)a.o[i]=u*a.o[i]+v*b.o[i];a.m=m;return isfinite(a.z);
}
// Q/Y [ray, query-head, D], prefix [kv-head,P,D], private tail
// [ray, kv-head,Tcap,D], lengths [ray]. Mask is represented only by actual
// valid length. No arbitrary causal mask or paged layout in this scoped kernel.
extern "C" __global__ void shared_prefix_decode(const float* q,const float* pk,const float* pv,
 const float* tk,const float* tv,const int* lengths,float* y,int* status,
 int rays,int groups,int ratio,int d,int p,int tc){
  const int g=blockIdx.x, group=blockIdx.y, row=threadIdx.x,
   ray=group*8+row%8, h=row/8, total_h=groups*ratio;
  if(groups<1||groups>32||ratio<1||ratio>16||d<1||d>MAX_D||rays<1||rays>16||p<0||p>65536||tc<0||tc>65536||blockDim.x!=128)return;
  if(g>=groups)return;
  bool live=(ray<rays && h<ratio), good=live;
  const float *qr=live?q+((size_t)ray*total_h+g*ratio+h)*d:q;
  __shared__ float sk[MAX_D],sv[MAX_D]; State pref,tail;clear(pref,d);clear(tail,d);
  const float scale=rsqrtf((float)d);
  for(int j=0;j<p;j++){
    if(row<d){size_t x=((size_t)g*p+j)*d+row;sk[row]=pk[x];sv[row]=pv[x];}
    __syncthreads();if(good)good=add(pref,qr,sk,sv,d,scale);__syncthreads();
  }
  if(!live)return;
  int len=lengths[ray];if(len<0||len>tc)good=false;
  for(int j=0;good&&j<len;j++){size_t x=(((size_t)ray*groups+g)*tc+j)*d;good=add(tail,qr,tk+x,tv+x,d,scale);}
  if(good)good=merge(pref,tail,d)&&pref.z>0;
  size_t off=(size_t)ray*total_h+g*ratio+h;
  for(int i=0;i<d;i++)if(good&&!isfinite(pref.o[i]/pref.z))good=false;
  status[off]=good?1:0;
  if(good)for(int i=0;i<d;i++)y[off*d+i]=pref.o[i]/pref.z;
}
