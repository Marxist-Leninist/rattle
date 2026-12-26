#include <stdint.h>
/* Candidate only, not compiled. Host must validate plan, extents, nonaliasing,
   positive rows,k,width, uint64 products and launch grid. Copy words exactly.
   source[j] is token-route ordinal, so token = source[j]/k. */
extern "C" __global__ void grouped_pack_words(const uint32_t* tokens,
 const uint32_t* source, uint32_t* packed, uint64_t assignments,
 uint32_t k, uint32_t width) {
 const uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
 const uint64_t count=assignments*(uint64_t)width;
 if(i<count) {
  const uint64_t slot=i/width, c=i%width;
  const uint64_t token=source[slot]/k;
  packed[i]=tokens[token*width+c];
 }
}
