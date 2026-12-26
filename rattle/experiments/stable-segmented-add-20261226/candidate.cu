// Candidate, not compiled. One thread per destination element. Host must validate
// CSR stable unique mapping and allocation/aliasing, dimensions and finite bounded FP32.
// Preserve original scatter sequence for each destination; not claim PyTorch CUDA atomics bit parity.
#include <cuda_runtime.h>
#include <stdint.h>
extern "C" __global__ void stable_segment_add(const uint32_t* offsets,
 const uint32_t* order,const float* src,const float* initial,float* out,
 uint32_t rows,uint32_t width) {
 uint64_t id=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(id>=(uint64_t)rows*width) return;
 uint32_t row=(uint32_t)(id/width), col=(uint32_t)(id%width);
 float sum=initial[id];
 for(uint32_t p=offsets[row];p<offsets[row+1];++p)
  sum=__fadd_rn(sum,src[(uint64_t)order[p]*width+col]);
 out[id]=sum;
}
