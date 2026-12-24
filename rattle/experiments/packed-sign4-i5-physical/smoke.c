#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <dlfcn.h>
typedef uint64_t (*fn)(const uint8_t*,uint64_t,uint8_t*,uint64_t,uint64_t);
int main(void){
 uint8_t input[256],before[2048],expected[2048];_Alignas(8) uint8_t output[2048];
 for(int i=0;i<256;i++)input[i]=(uint8_t)i;
 void*h=dlopen("./librattle_pair.so",RTLD_NOW|RTLD_LOCAL);if(!h){puts(dlerror());return 1;}
 const char*sym[]={"rattle_bink_sign4_direct","rattle_bink_sign4_arith"};
 for(int mode=0;mode<2;mode++){fn f=(fn)dlsym(h,sym[mode]);if(!f)return 2;
 for(int kind=0;kind<3;kind++){unsigned stride=kind==0?8:4;
 for(int i=0;i<256;i++){
  uint8_t b=input[i]; if(kind==0){uint32_t w[2]={(b&8)?0x3f800000:0xbf800000,(b&128)?0x3f800000:0xbf800000};memcpy(expected+i*8,w,8);}
  else{uint16_t pos=kind==1?0x3f80:0x3c00;uint16_t w[2]={(uint16_t)(pos|((b&8)?0:0x8000)),(uint16_t)(pos|((b&128)?0:0x8000))};memcpy(expected+i*4,w,4);}
 }
 memset(output,0xa5,sizeof(output));if(f(input,256,output,256*stride,kind)!=256||memcmp(output,expected,256*stride))return 3;
 memset(output,0xa5,sizeof(output));memcpy(before,output,sizeof(output));
 if(f(input,256,output,256*stride-1,kind)||f(input,256,output+1,256*stride,kind)||f(input,256,output,256*stride,3)||f(input,0,output,0,kind)||f(output,16,output,16*stride,kind)||memcmp(output,before,sizeof(output)))return 4;
 printf("%s kind=%d exact and malformed passed\n",sym[mode],kind);
 }}
 return 0;
}
