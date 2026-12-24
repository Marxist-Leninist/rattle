#include <stdint.h>
#include <string.h>
#include <stddef.h>
/* Fixed context <=96, four-byte suffix, eligible age >=32.
 * All calls use separate output arrays; no global state. */
static uint32_t key(const int64_t *x,int end) {
 return ((uint32_t)x[end-3]<<24)|((uint32_t)x[end-2]<<16)|((uint32_t)x[end-1]<<8)|(uint32_t)x[end];
}
static int ident(int64_t c){return (c>=65&&c<=90)||(c>=97&&c<=122)||(c>=48&&c<=57)||c==95;}
int suffix(const int64_t*x,const int64_t*y,int64_t b,int64_t t,int64_t*out) {
 if(!x||!y||!out||b<1||b>4096||t<1||t>96)return -1;
 for(int64_t n=0;n<b*t;n++)if(x[n]<0||x[n]>255||y[n]<0||y[n]>255)return -2;
 for(int64_t r=0;r<b;r++){
  const int64_t *s=x+r*t,*tar=y+r*t;
  uint32_t keys[256]={0}; int head[256],next[96],counts[256]={0},low[256],high[256];
  for(int h=0;h<256;h++){head[h]=-1;low[h]=256;high[h]=-1;}
  for(int i=0;i<t;i++){
   int n=0,hit=0,bad=0,cl=0;
   if(i>=36){
    int j=i-32; uint32_t k=key(s,j-1); unsigned z=(k*2654435761u)>>24;
    for(unsigned tries=0;head[z]>=0&&keys[z]!=k;tries++){if(tries>=255)return -3;z=(z+1)&255;}
    if(head[z]<0)keys[z]=k;
    next[j]=head[z];
    head[z]=j;counts[z]++;if(s[j]<low[z])low[z]=s[j];if(s[j]>high[z])high[z]=s[j];
   }
   if(i>=3){
    uint32_t k=key(s,i);unsigned z=(k*2654435761u)>>24;
    for(unsigned tries=0;head[z]>=0&&keys[z]!=k;tries++){if(tries>=255)return -4;z=(z+1)&255;}
    if(head[z]>=0){
     n=counts[z];for(int j=head[z];j>=0;j=next[j]){hit+=s[j]==tar[i];bad+=((73*s[j]+41)&255)==tar[i];}
     cl=(n==1?1:low[z]==high[z]?2:3)+3*(ident(s[i])&&ident(s[i-1])&&ident(s[i-2])&&ident(s[i-3]));
    }
   }
   int64_t *o=out+4*(r*t+i);o[0]=hit;o[1]=bad;o[2]=cl;o[3]=n;
  }
 }
 return 0;
}
