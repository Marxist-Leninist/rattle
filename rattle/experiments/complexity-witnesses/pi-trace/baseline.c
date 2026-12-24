#include <stdint.h>
#include <stddef.h>
int64_t sg_mul3(const uint64_t *a,size_t an,uint64_t *o,size_t on,uint64_t rows){
 if(rows<1||rows>100000||an!=rows*6||on!=an)return -1;
 for(size_t i=0;i<an;i++)if(a[i]>=1000000000)return -2;
 const uint64_t B=1000000000;
 for(size_t i=0;i<an;i+=6){const uint64_t *x=a+i;uint64_t t0=x[0]*x[3],t1=x[0]*x[4]+x[1]*x[3]+t0/B,t2=x[0]*x[5]+x[1]*x[4]+x[2]*x[3]+t1/B,t3=x[1]*x[5]+x[2]*x[4]+t2/B,t4=x[2]*x[5]+t3/B;uint64_t *y=o+i;y[0]=t0%B;y[1]=t1%B;y[2]=t2%B;y[3]=t3%B;y[4]=t4%B;y[5]=t4/B;}
 return 0;
}
