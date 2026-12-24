#include <stdio.h>
#include <cpuid.h>
int main(void){unsigned a,b,c,d;unsigned avx=0,avx2=0;
 if(__get_cpuid(1,&a,&b,&c,&d))avx=(c>>28)&1;
 if(__get_cpuid_max(0,0)>=7){__cpuid_count(7,0,a,b,c,d);avx2=(b>>5)&1;}
 printf("CPUID AVX=%u AVX2=%u\n",avx,avx2);return !(avx&&!avx2);}
