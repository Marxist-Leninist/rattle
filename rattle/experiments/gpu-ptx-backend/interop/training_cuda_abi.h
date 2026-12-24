/* SPDX-License-Identifier: Apache-2.0
 * Fixed CUDA Driver ABI for dyadic backward and out-of-place AdamW kernels.
 * Caller owns live device allocations and must check every sentinel-initialized output before commit.
 */
#ifndef RATTLE_TRAINING_CUDA_ABI_H
#define RATTLE_TRAINING_CUDA_ABI_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>
typedef struct { uint64_t local,value,mix,du,dl,dv,dg; uint32_t n; } rattle_dyadic_backward_args;
typedef struct { uint64_t p,g,m,v,po,mo,vo; uint32_t n,step; float decay,beta2,one_beta1,one_beta2,step_size,bias2sqrt,eps; } rattle_adamw_args;
static inline int rattle_train_ranges(const uint64_t start[7],const uint64_t cap[7],uint32_t n){
 uint64_t bytes=(uint64_t)n*4u,end[7];
 for(size_t i=0;i<7;i++){if(!start[i]||start[i]%4u||cap[i]<bytes||start[i]>UINT64_MAX-bytes)return 0; end[i]=start[i]+bytes; for(size_t j=0;j<i;j++)if(start[i]<end[j]&&start[j]<end[i])return 0;}return 1;
}
static inline int rattle_backward_prepare(rattle_dyadic_backward_args *a,const uint64_t cap[7],uint32_t *grid,void *params[8]){
 if(!a||!cap||!grid||!params||!a->n||a->n>3145728u||a->n%3072u)return 0;
 uint64_t ptr[7]={a->local,a->value,a->mix,a->du,a->dl,a->dv,a->dg};if(!rattle_train_ranges(ptr,cap,a->n))return 0;
 *grid=a->n/256u;params[0]=&a->local;params[1]=&a->value;params[2]=&a->mix;params[3]=&a->du;params[4]=&a->dl;params[5]=&a->dv;params[6]=&a->dg;params[7]=&a->n;return 1;
}
static inline int rattle_adamw_prepare(rattle_adamw_args *a,const uint64_t cap[7],uint32_t *grid,void *params[16]){
 if(!a||!cap||!grid||!params||a->n!=16800u||!a->step||a->step>160u)return 0;
 float q[7]={a->decay,a->beta2,a->one_beta1,a->one_beta2,a->step_size,a->bias2sqrt,a->eps};for(size_t i=0;i<7;i++)if(!isfinite(q[i])||q[i]<=0.f)return 0;
 if(a->decay>1.f||a->beta2>=1.f||a->one_beta1>=1.f||a->one_beta2>=1.f||a->step_size>1.f||a->bias2sqrt>1.f)return 0;
 uint64_t ptr[7]={a->p,a->g,a->m,a->v,a->po,a->mo,a->vo};if(!rattle_train_ranges(ptr,cap,a->n))return 0;
 *grid=66u;params[0]=&a->p;params[1]=&a->g;params[2]=&a->m;params[3]=&a->v;params[4]=&a->po;params[5]=&a->mo;params[6]=&a->vo;params[7]=&a->n;params[8]=&a->step;params[9]=&a->decay;params[10]=&a->beta2;params[11]=&a->one_beta1;params[12]=&a->one_beta2;params[13]=&a->step_size;params[14]=&a->bias2sqrt;params[15]=&a->eps;return 1;
}
/* Host arrays, after synchronizing DtoH. Reject any sentinel (NaN), nonfinite output or negative v. */
static inline int rattle_adamw_accept_outputs(const float *p,const float *m,const float *v,uint32_t n){
 if(!p||!m||!v||n!=16800u)return 0;
 for(uint32_t i=0;i<n;i++){if(!isfinite(p[i])||!isfinite(m[i])||!isfinite(v[i])||v[i]<0.f)return 0;}
 return 1;
}
#endif
