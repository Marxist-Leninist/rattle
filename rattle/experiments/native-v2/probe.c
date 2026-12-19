#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
typedef uint64_t u;
extern u v2_clz(u),v2_ctz(u),v2_shl(u,u),v2_shr(u,u),v2_sar(u,u);
extern u v2_test_flags(u,u,u (*)(u,u));
static unsigned clz_ref(u x){unsigned n=0;for(u m=UINT64_C(1)<<63;m && !(x&m);m>>=1)++n;return n;}
static unsigned ctz_ref(u x){unsigned n=0;for(u m=1;m && !(x&m);m<<=1)++n;return n;}
static int verify(u x,u n){
 unsigned k=n&63;u sar=(x>>k)|((k&&(x>>63))?(UINT64_MAX<<(64-k)):0);
 return v2_clz(x)==clz_ref(x)&&v2_ctz(x)==ctz_ref(x)&&v2_shl(x,n)==(x<<k)&&v2_shr(x,n)==(x>>k)&&v2_sar(x,n)==sar&&
    !(v2_test_flags(x,n,v2_shl)|v2_test_flags(x,n,v2_shr)|v2_test_flags(x,n,v2_sar));
}
int main(void){
 u s=UINT64_C(0x144def0c194a36f7),cases=0;
 for(u n=0;n<=129;n++){
   if(!verify(0,n)||!verify(UINT64_MAX,n)) return 2;
   cases+=2;
   for(unsigned k=0;k<64;k++){u x=UINT64_C(1)<<k;if(!verify(x,n)||!verify(~x,n))return 3; cases+=2;}
 }
 for(u i=0;i<1048576;i++){s^=s<<13;s^=s>>7;s^=s<<17;if(!verify(s,i))return 4; ++cases;}
 printf("v2 lowering checked %"PRIu64" cases, eight checks per case\n",cases);
}
