#include <stdint.h>
#include <stddef.h>
static int valid_range(uint64_t a,uint64_t n) {
    return a>0 && a%4==0 && n>0 && n<=UINT64_C(4294967296)
        && a<=UINT64_C(281474976710656)-n;
}
static int separate(uint64_t a,uint64_t n,uint64_t b,uint64_t m) {
    return a+n<=b || b+m<=a;
}
uint64_t embedding_scatter(float *dst,const float *values,const int32_t *ids,
                          uint64_t tokens,uint64_t vocab,uint64_t width) {
    if(tokens==0 || vocab==0 || width==0) return 0;
    if(tokens>1048576 || vocab>65535 || width>65535) return 0;
    const uint64_t words=tokens*width,out_words=vocab*width;
    if(words>1073741824 || out_words>1073741824) return 0;
    const uint64_t da=(uintptr_t)dst,va=(uintptr_t)values,ia=(uintptr_t)ids;
    const uint64_t db=out_words*4,vb=words*4,ib=tokens*4;
    if(!valid_range(da,db)||!valid_range(va,vb)||!valid_range(ia,ib)) return 0;
    if(!separate(da,db,va,vb)||!separate(da,db,ia,ib)||!separate(va,vb,ia,ib)) return 0;
    for(uint64_t t=0;t<tokens;t++) if(ids[t]<0 || (uint64_t)ids[t]>=vocab) return 0;
    for(uint64_t t=0;t<tokens;t++) {
        const uint64_t target=(uint64_t)ids[t]*width,source=t*width;
        for(uint64_t j=0;j<width;j++) dst[target+j]=dst[target+j]+values[source+j];
    }
    return words;
}
