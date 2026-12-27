// SPDX-License-Identifier: Apache-2.0
// Input: positive float encodings of |x|, x <= 0. Output: RN-even(2^x)
// with subnormal outputs flushed. Only the softmax interval [-150,0].
#include <stdint.h>
typedef __uint128_t wide;
#define ONE (UINT64_C(1)<<62)
static inline uint32_t round24(uint64_t q) {
    uint32_t n = q >> 38;
    uint64_t r = q & ((UINT64_C(1)<<38)-1);
    uint64_t half = UINT64_C(1)<<37;
    return n + (r>half || (r==half && (n&1)));
}
int oracle(uint32_t first, uint32_t count, const uint64_t *table, uint32_t *out) {
    if ((uint64_t) first + count > 0x43160001ULL) return -1;
    for (uint32_t i=0;i<count;i++) {
        uint32_t u=first+i;
        if (u<0x33000000u) {out[i]=0x3f800000u; continue;}
        if (u>0x42fc0000u) {out[i]=0; continue;}
        uint64_t a=(uint64_t)((u&0x7fffffu)|0x800000u)<<((u>>23)-102);
        uint32_t whole=a>>48;
        uint64_t lo=ONE,hi=ONE;
        for (int j=0;j<4;j++) {
            unsigned idx=4096*j+((a>>(36-12*j))&4095);
            lo=((wide)lo*table[2*idx])>>62;
            hi=((wide)hi*table[2*idx+1]+ONE-1)>>62;
        }
        uint32_t n=round24(lo);
        if (n!=round24(hi) || n<0x800000u || n>0x1000000u) return 1;
        out[i]=((126-whole)<<23)+(n-0x800000u);
    }
    return 0;
}
