#include <stdio.h>
#include <stdint.h>
#include <dlfcn.h>
int main(void){
void*h=dlopen("./emitter.so",RTLD_NOW|RTLD_LOCAL);if(!h){fprintf(stderr,"%s\n",dlerror());return 1;}
const unsigned char*(*p)(void)=(void*)dlsym(h,"rattle_sse2_text");
uint64_t(*n)(void)=(void*)dlsym(h,"rattle_sse2_len");
if(!p||!n)return 2;uint64_t size=n();if(!size||size>65536||!p())return 3;
return fwrite(p(),1,size,stdout)!=size;
}
