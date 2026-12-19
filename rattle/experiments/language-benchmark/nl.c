#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <unistd.h>
#include <errno.h>
#ifdef __cplusplus
#include <algorithm>
#endif
#ifdef ASM
extern uint64_t asm_scan(const uint8_t*,size_t);
#endif
static uint64_t scan(const uint8_t* p,size_t n){
#ifdef ASM
 return asm_scan(p,n);
#elif defined(CPPSTD)
 return std::count(p,p+n,10);
#else
 uint64_t cnt=0;for(size_t i=0;i<n;++i)cnt+=(p[i]==10);return cnt;
#endif
}
int main(){
 uint8_t tmp[32768];uint64_t total=0;
 for(;;){ssize_t n=read(0,tmp,sizeof tmp);if(n<0&&errno==EINTR)continue;if(n<0)return 1;if(!n)break;total+=scan(tmp,n);}
 if(printf("%llu\n",(unsigned long long)total)<0||fflush(stdout))return 1;return 0;
}
