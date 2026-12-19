#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
extern void candidate_copy(void *,const void *,size_t);
extern void candidate_fill(void *,unsigned,size_t);
extern long candidate_compare(const void *,const void *,size_t);
int main(void) {
    unsigned char a[320],b[320];
    unsigned long checked=0;
    for (size_t n=0;n<=192;n++) for (size_t src=0;src<64;src+=3) for(size_t dst=0;dst<64;dst+=3) {
        for(size_t i=0;i<320;i++) a[i]=b[i]=(unsigned char)(i*59+3);
        candidate_copy(a+dst,a+src,n);memmove(b+dst,b+src,n);
        if(memcmp(a,b,320)) return 1;
        checked++;
    }
    printf("copy %lu reference comparisons passed\n",checked);checked=0;
    for(size_t n=0;n<=192;n++) for(unsigned val=0;val<256;val++) {
        memset(a,42,320);memset(b,42,320);
        candidate_fill(a+31,val,n);memset(b+31,(int)val,n);
        if(memcmp(a,b,320)) return 2;
        checked++;
    }
    printf("fill %lu reference comparisons passed\n",checked);checked=0;
    for(size_t n=0;n<=192;n++) {
        for(size_t i=0;i<320;i++) a[i]=b[i]=(unsigned char)(i*73+9);
        if (candidate_compare(a,b,n)!=0) return 3;
        checked++;
        for(size_t m=0;m<n;m++) {
            const unsigned char old=b[m]; b[m]^=0x80;
            const int d=memcmp(a,b,n);
            if(candidate_compare(a,b,n)!=(d>0?1:-1)) return 4;
            if(candidate_compare(b,a,n)!=(d>0?-1:1)) return 5;
            b[m]=old;checked+=2;
        }
    }
    printf("compare %lu reference comparisons passed\n",checked);
    return 0;
}
