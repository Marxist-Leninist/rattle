/* SPDX-License-Identifier: Apache-2.0 */
#include "dyadic_cuda_abi.h"
#include <assert.h>
#include <stdio.h>
int main(void){
 rattle_dyadic_args a={4096,1048576,2097152,3145728,49152}; uint64_t sz[4]={196608,196608,196608,196608};uint32_t grid=0;void *p[5];
 assert(rattle_dyadic_prepare(&a,sz,&grid,p));assert(grid==192);assert(p[0]==&a.local&&p[1]==&a.value&&p[2]==&a.mix&&p[3]==&a.out&&p[4]==&a.n);assert(*(uint64_t*)p[2]==2097152&&*(uint32_t*)p[4]==49152);
 rattle_dyadic_args b=a;b.n=0;assert(!rattle_dyadic_prepare(&b,sz,&grid,p));b=a;b.n=49151;assert(!rattle_dyadic_prepare(&b,sz,&grid,p));b=a;b.n=3145729;assert(!rattle_dyadic_prepare(&b,sz,&grid,p));b=a;b.out=b.value+4;assert(!rattle_dyadic_prepare(&b,sz,&grid,p));b=a;b.local++;assert(!rattle_dyadic_prepare(&b,sz,&grid,p));b=a;b.out=UINT64_MAX-3;assert(!rattle_dyadic_prepare(&b,sz,&grid,p));sz[0]--;assert(!rattle_dyadic_prepare(&a,sz,&grid,p));puts("ABI PASS 1 positive and 7 negative controls");
}
