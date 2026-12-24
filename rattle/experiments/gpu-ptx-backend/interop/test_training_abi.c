/* SPDX-License-Identifier: Apache-2.0 */
#include "training_cuda_abi.h"
#include <assert.h>
#include <stdio.h>
int main(void){
 uint64_t cap[7]={196608,196608,196608,196608,196608,196608,196608};uint32_t grid;void* bparams[8];void* aparams[16];rattle_dyadic_backward_args b={1048576,2097152,3145728,4194304,5242880,6291456,7340032,49152};
 assert(rattle_backward_prepare(&b,cap,&grid,bparams)&&grid==192&&bparams[6]==&b.dg&&bparams[7]==&b.n);b.n=49151;assert(!rattle_backward_prepare(&b,cap,&grid,bparams));b.n=49152;b.dg=b.du;assert(!rattle_backward_prepare(&b,cap,&grid,bparams));b.dg=UINT64_MAX-3;assert(!rattle_backward_prepare(&b,cap,&grid,bparams));
 rattle_adamw_args a={1048576,2097152,3145728,4194304,5242880,6291456,7340032,16800,1,.99998f,.999f,.1f,.001f,.02f,.0316227766f,1e-8f};assert(rattle_adamw_prepare(&a,cap,&grid,aparams)&&grid==66&&aparams[6]==&a.vo&&aparams[8]==&a.step&&aparams[15]==&a.eps);a.step=161;assert(!rattle_adamw_prepare(&a,cap,&grid,aparams));a.step=1;a.eps=0;assert(!rattle_adamw_prepare(&a,cap,&grid,aparams));a.eps=1e-8f;a.po=a.p;assert(!rattle_adamw_prepare(&a,cap,&grid,aparams));a.po=5242880;a.m=3;assert(!rattle_adamw_prepare(&a,cap,&grid,aparams));
 static float p[16800],m[16800],v[16800];assert(rattle_adamw_accept_outputs(p,m,v,16800));v[7]=-1.f;assert(!rattle_adamw_accept_outputs(p,m,v,16800));v[7]=0.0f;p[17]=NAN;assert(!rattle_adamw_accept_outputs(p,m,v,16800));puts("training ABI and out-of-place accept controls PASS");
}
