// SPDX-License-Identifier: Apache-2.0
#include "bridge.h"
#include <stdio.h>
#include <string.h>
#include <inttypes.h>

// Bias and shift, independent of the Rattle split-and-compare rule.
static uint16_t ref(uint32_t x) {
    if ((x & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    return (uint16_t)((x + 0x7fffU + ((x >> 16) & 1U)) >> 16);
}
int main(int argc,char **argv) {
    int full=argc==2 && !strcmp(argv[1],"--full");
    if (argc>1 && !full) return 2;
    const uint16_t edge[]={0,1,0x7ffe,0x7fff,0x8000,0x8001,0xfffe,0xffff};
    uint64_t calls=0;
    for(uint32_t h=0;h<65536;h++){
        if(rt_bf16_widen_v1((uint16_t)h)!=(h<<16)){
            fprintf(stderr,"widen %04" PRIx32 " failed\n",h);return 1;
        }
        for(uint32_t j=0;j<(full?65536U:8U);j++){
            uint32_t a=(h<<16)|(full?j:edge[j]);
            uint32_t b=~a;
            uint32_t actual=rt_bf16_pair_v1(a,b);
            uint32_t expected=(uint32_t)ref(a)|((uint32_t)ref(b)<<16);
            if(actual!=expected){
                fprintf(stderr,"%08" PRIx32 " / %08" PRIx32 ": %08" PRIx32 " != %08" PRIx32 "\n",
                    a,b,actual,expected); return 1;
            }
            calls++;
        }
    }
    printf("{\"full\":%s,\"inputs_per_lane\":%" PRIu64 ",\"lanes\":2,\"widenings\":65536,\"mismatches\":0}\n",
           full?"true":"false",calls);
    return 0;
}
