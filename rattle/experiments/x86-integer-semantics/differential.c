/* Independent x86-64 arithmetic specification versus actual instructions. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>

enum { CF=1, PF=4, AF=16, ZF=64, SF=128, OF=2048, FM=CF|PF|AF|ZF|SF|OF };
typedef struct { uint64_t value, flags; } State;
enum { ADD, ADC, SUB, SBB };
static uint64_t rng=UINT64_C(0x1132f589ab43a721);
static uint64_t next(void) { rng^=rng<<13; rng^=rng>>7; return rng^=rng<<17; }
static State spec(uint64_t root,uint64_t b,int w,int op,unsigned c) {
    /* u128 used ONLY in independent oracle. */
    __uint128_t M=(__uint128_t)1<<w, mask=M-1;
    __uint128_t a=root&mask,v=b&mask, cin=(op==ADC||op==SBB)?c:0;
    unsigned sub=(op==SUB||op==SBB);
    __uint128_t tmp=sub?M+a-v-cin:a+v+cin, r=tmp&mask;
    unsigned cf=sub?(a<v+cin):(tmp>=M);
    __int128 sa=(a&(M>>1))?(__int128)a-(__int128)M:(__int128)a;
    __int128 sb=(v&(M>>1))?(__int128)v-(__int128)M:(__int128)v;
    __int128 signed_result=sub?sa-sb-cin:sa+sb+cin;
    unsigned of=signed_result < -(__int128)(M>>1) || signed_result >= (__int128)(M>>1);
    unsigned af=sub?((a&15)<(v&15)+cin):((a&15)+(v&15)+cin>=16);
    unsigned p=0; for(unsigned i=0;i<8;i++) p^=(r>>i)&1;
    uint64_t val=w==32?(uint64_t)r:(root&~(uint64_t)mask)|(uint64_t)r;
    return (State){val,cf*CF+(!p)*PF+af*AF+(r==0)*ZF+((r&(M>>1))!=0)*SF+of*OF};
}
#define RUN(OP,SUFFIX,SRC,DST) asm volatile("btq $0, %[cin]; " OP SUFFIX " " SRC ", " DST "; pushfq; popq %[fl]" : "+a"(a), [fl]"=&r"(f) : "c"(b), [cin]"r"((uint64_t)c) : "cc","memory")
#define WIDTH(OP) switch(w){ case 8:RUN(OP,"b","%%cl","%%al");break; case 16:RUN(OP,"w","%%cx","%%ax");break; case 32:RUN(OP,"l","%%ecx","%%eax");break; case 64:RUN(OP,"q","%%rcx","%%rax");break; default:abort(); }
static State hw(uint64_t a,uint64_t b,int w,int op,unsigned c) {
    uint64_t f;
    switch(op) { case ADD: WIDTH("add");break; case ADC: WIDTH("adc");break; case SUB: WIDTH("sub");break; case SBB: WIDTH("sbb");break;default:abort(); }
    return (State){a,f&FM};
}
static uint64_t cases=0, mutant[6]={0};
static void check(uint64_t a,uint64_t b,int w,int op,unsigned c) {
    State s=spec(a,b,w,op,c), h=hw(a,b,w,op,c);
    if(s.value!=h.value||s.flags!=h.flags) {
        fprintf(stderr,"FAIL w=%d op=%d c=%u a=%" PRIx64 " b=%" PRIx64 " spec=%" PRIx64 "/%" PRIx64 " hw=%" PRIx64 "/%" PRIx64 "\n",w,op,c,a,b,s.value,s.flags,h.value,h.flags);exit(1);
    }
    cases++;
    /* Six independently plausible bad lowerings, compare exact observed result. */
    if(w==32 && (h.value | (a&UINT64_C(0xffffffff00000000)))!=h.value)mutant[0]++;
    if((w==8||w==16) && (h.value&((UINT64_C(1)<<w)-1))!=h.value)mutant[1]++;
    if((op==ADC||op==SBB)&&c){State m=spec(a,b,w,op,0);if(m.value!=h.value||m.flags!=h.flags)mutant[2]++;}
    if(!!(h.flags&CF)!=!!(h.flags&OF))mutant[3]++;
    if(h.flags&AF)mutant[4]++;
    if(h.flags&PF)mutant[5]++;
}
int main(void) {
    for(unsigned a=0;a<256;a++)for(unsigned b=0;b<256;b++)for(int op=0;op<4;op++)for(unsigned c=0;c<2;c++)check(UINT64_C(0xabc1234567890000)|a,b,8,op,c);
    for(int w=16;w<=64;w*=2){
        uint64_t m=w==64?UINT64_MAX:((UINT64_C(1)<<w)-1), top=(m>>1)+1;
        uint64_t edge[]={0,1,7,8,15,16,m, m-1, top-1,top,top+1};
        for(unsigned i=0;i<sizeof(edge)/sizeof(*edge);i++)for(unsigned j=0;j<sizeof(edge)/sizeof(*edge);j++)for(int op=0;op<4;op++)for(unsigned c=0;c<2;c++)check((next()&~m)|edge[i],edge[j],w,op,c);
        for(unsigned i=0;i<10000;i++){uint64_t a=next(),b=next();for(int op=0;op<4;op++)for(unsigned c=0;c<2;c++)check(a,b,w,op,c);}
    }
    /* High-byte alias: no REX, only AH mutation, not AL. MOV preserves flags. */
    for(unsigned i=0;i<256;i++){uint64_t a=next(),b=i,old=a;asm volatile("movb %%cl, %%ah":"+a"(a):"c"(b));if(a!=((old&~UINT64_C(0xff00))|((uint64_t)i<<8)))return 2;}
    printf("arithmetic_cases=%" PRIu64 " high_byte_cases=256 flag_mask=0x%x\n",cases,FM);
    for(int i=0;i<6;i++){printf("mutant_%d=%" PRIu64 "\n",i,mutant[i]);if(!mutant[i])return 3;}
    return 0;
}
