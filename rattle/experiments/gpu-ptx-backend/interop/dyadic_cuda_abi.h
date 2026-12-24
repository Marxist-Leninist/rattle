/* SPDX-License-Identifier: Apache-2.0
 * CUDA Driver API parameter ABI, not a C/C++ compiler. Caller owns live device allocations.
 * Launch exactly (grid,1,1),(256,1,1), zero dynamic shared memory.
 * Example: cuLaunchKernel(fn,grid,1,1,256,1,1,0,stream,params,NULL).
 */
#ifndef RATTLE_DYADIC_CUDA_ABI_H
#define RATTLE_DYADIC_CUDA_ABI_H
#include <stdint.h>
#include <stddef.h>
typedef struct { uint64_t local, value, mix, out; uint32_t n; } rattle_dyadic_args;
static inline int rattle_dyadic_prepare(rattle_dyadic_args *a, const uint64_t capacities[4], uint32_t *grid, void *params[5]) {
    if (!a || !capacities || !grid || !params || !a->n || a->n>3145728u || a->n%3072u) return 0;
    uint64_t bytes=(uint64_t)a->n*4u;
    uint64_t start[4]={a->local,a->value,a->mix,a->out}, end[4];
    for (size_t i=0;i<4;i++) {
        if (!start[i] || start[i]%4u || capacities[i]<bytes || start[i]>UINT64_MAX-bytes) return 0;
        end[i]=start[i]+bytes;
        for(size_t j=0;j<i;j++) if(start[i]<end[j] && start[j]<end[i]) return 0;
    }
    *grid=a->n/256u;
    params[0]=&a->local; params[1]=&a->value; params[2]=&a->mix; params[3]=&a->out; params[4]=&a->n;
    return 1;
}
#endif
