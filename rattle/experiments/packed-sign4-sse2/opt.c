#include <stdint.h>
#include <stddef.h>
#include <string.h>
uint64_t optimized_c(const uint8_t* restrict s,uint64_t n,uint8_t* restrict out,uint64_t outn,uint64_t kind){
 uint64_t stride=kind==0?8:4;
 if(kind>2||!n||n>134217728||outn!=stride*n||!s||!out||((uintptr_t)out%stride))return 0;
 uintptr_t a=(uintptr_t)s,b=(uintptr_t)out;
 if(a>281474976710656ULL||b>281474976710656ULL||!(a+n<=b||b+outn<=a))return 0;
 if(kind==0){
  uint64_t* restrict dst=(uint64_t*)out;
  for(uint64_t i=0;i<n;i++){uint64_t q=s[i]^0x88;dst[i]=0x3f8000003f800000ULL|((q&8)<<28)|((q&128)<<56);}
 }else{
  uint32_t* restrict dst=(uint32_t*)out;
  uint32_t base=kind==1?0x3f803f80u:0x3c003c00u;
  for(uint64_t i=0;i<n;i++){uint32_t q=s[i]^0x88;dst[i]=base|((q&8)<<12)|((q&128)<<24);}
 }
 return n;
}
