#include <cuda.h>
#include <stddef.h>
#include <stdio.h>
int main(void){printf("%zu %zu %zu %zu %zu\n",sizeof(CUDA_MEMCPY2D),offsetof(CUDA_MEMCPY2D,srcDevice),offsetof(CUDA_MEMCPY2D,dstDevice),offsetof(CUDA_MEMCPY2D,WidthInBytes),offsetof(CUDA_MEMCPY2D,Height));return 0;}
