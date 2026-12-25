// Independent CUDA candidate, no native compilation/device run yet.
// Launch one kernel per operand; one thread owns one gradient element.
// Host checks all buffer extents/nonalias and entire geometry before launch;
// invalid geometry also fails closed in kernel before writing.
#include <cuda_runtime.h>
#include <stdint.h>
struct Shape4 { uint32_t d[4]; };
__device__ uint32_t product(Shape4 s){return s.d[0]*s.d[1]*s.d[2]*s.d[3];}
__device__ bool geometry(Shape4 a,Shape4 b,Shape4 o){
 for(int k=0;k<4;k++){uint32_t x=a.d[k],y=b.d[k],z=o.d[k];if(!x||!y||!z||x>32||y>32||z>32||(x!=z&&x!=1)||(y!=z&&y!=1)||(x==1&&y==1&&z!=1))return false;}return true;
}
__device__ Shape4 unflatten(uint32_t n,Shape4 s){Shape4 c;for(int k=3;k>=0;k--){c.d[k]=n%s.d[k];n/=s.d[k];}return c;}
__device__ uint32_t flatten(Shape4 c,Shape4 s){return ((c.d[0]*s.d[1]+c.d[1])*s.d[2]+c.d[2])*s.d[3]+c.d[3];}
extern "C" __global__ void broadcast_gather(const float* other,const float* dy,float* dst,Shape4 s,Shape4 os,Shape4 o,uint32_t ns,uint32_t nos,uint32_t no,uint32_t op){
 if(op>1||!geometry(s,os,o)||product(s)!=ns||product(os)!=nos||product(o)!=no)return;
 uint64_t j64=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;if(j64>=ns)return;uint32_t j=(uint32_t)j64;
 Shape4 c=unflatten(j,s),f;for(int k=0;k<4;k++)f.d[k]=s.d[k]==1?o.d[k]:1;
 float sum=0.0f;
 for(uint32_t z=0;z<product(f);z++){
  Shape4 d=unflatten(z,f),x,xc;for(int k=0;k<4;k++){x.d[k]=s.d[k]==1?d.d[k]:c.d[k];xc.d[k]=os.d[k]==1?0:x.d[k];}
  float g=dy[flatten(x,o)];float term=op==0?g:__fmul_rn(g,other[flatten(xc,os)]);sum=__fadd_rn(sum,term);
 }
 dst[j]=sum;
}
