#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <cpuid.h>
typedef uint64_t(*fn)(const uint8_t*,uint64_t,uint8_t*,uint64_t,uint64_t);
extern uint64_t optimized_c(const uint8_t*,uint64_t,uint8_t*,uint64_t,uint64_t);
static void ref(const uint8_t*s,size_t n,uint8_t*out,int kind){
 for(size_t i=0;i<n;i++){uint8_t b=s[i];if(kind==0){uint32_t w[2]={(b&8)?0x3f800000u:0xbf800000u,(b&128)?0x3f800000u:0xbf800000u};memcpy(out+8*i,w,8);}
 else{uint16_t pos=kind==1?0x3f80:0x3c00;uint16_t w[2]={(uint16_t)(pos|((b&8)?0:0x8000)),(uint16_t)(pos|((b&128)?0:0x8000))};memcpy(out+4*i,w,4);}}
}
int main(void){
 unsigned a,b,c,d,avx=0,avx2=0,sse2=0;
 if(__get_cpuid(1,&a,&b,&c,&d)){avx=(c>>28)&1;sse2=(d>>26)&1;}
 if(__get_cpuid_max(0,0)>=7){__cpuid_count(7,0,a,b,c,d);avx2=(b>>5)&1;}
 printf("CPUID SSE2=%u AVX=%u AVX2=%u\n",sse2,avx,avx2);
 const char*paths[]={"./librattle_bitloop.so","./libsign_sse2.so"};const char*sym[]={"rattle_bink_sign4_bitloop","rattle_bink_sign4_sse2"};
 fn fs[3];fs[2]=optimized_c;
 for(int m=0;m<2;m++){void*h=dlopen(paths[m],RTLD_NOW|RTLD_LOCAL);if(!h){puts(dlerror());return 2;}fs[m]=(fn)dlsym(h,sym[m]);if(!fs[m])return 3;}
 uint8_t input[258];_Alignas(64) uint8_t output[2304],before[2304],expected[2304];
 for(int i=0;i<258;i++)input[i]=(uint8_t)i;
 size_t valid=0,invalid=0;
 for(int m=0;m<3;m++)for(int k=0;k<3;k++){size_t stride=k==0?8:4;
  for(size_t n=1;n<=257;n++)for(size_t off=0;off<2;off++){
   if(n+off>258)continue;
   memset(output,0xa5,sizeof output);memset(expected,0xa5,sizeof expected);
   ref(input+off,n,expected+64,k);
   if(fs[m](input+off,n,output+64,n*stride,k)!=n||memcmp(output,expected,sizeof output))return 4;
   valid++;
  }
  memset(output,0xa5,sizeof output);memcpy(before,output,sizeof output);
  if(fs[m](input,256,output+64,256*stride-1,k)||fs[m](input,256,output+65,256*stride,k)||fs[m](input,256,output,256*stride,3)||fs[m](input,0,output,0,k)||fs[m](output,16,output,16*stride,k)||fs[m](0,1,output,stride,k)||fs[m](input,1,0,stride,k)||memcmp(output,before,sizeof output))return 5;
  invalid+=7;
 }
 printf("VALID=%zu MALFORMED=%zu EXACT_PASS\n",valid,invalid);return 0;
}
