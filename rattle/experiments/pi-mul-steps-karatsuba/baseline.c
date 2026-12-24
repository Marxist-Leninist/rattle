#include <stdint.h>
#include <stddef.h>
int64_t sg_mul3(const uint64_t *a,size_t an,uint64_t *o,size_t on,uint64_t rows){
 if(rows<1||rows>100000||an!=rows*6||on!=an)return -1;
 const uint64_t B=UINT64_C(4294967296),mask=B-1;
 for(size_t i=0;i<an;i++)if(a[i]>=B)return -2;
 for(size_t i=0;i<an;i+=6){const uint64_t*x=a+i;uint64_t t00=x[0]*x[3],t01=x[0]*x[4]+(t00>>32),t02=x[0]*x[5]+(t01>>32);uint64_t t10=x[1]*x[3]+(t01&mask),t11=x[1]*x[4]+(t02&mask)+(t10>>32),t12=x[1]*x[5]+(t02>>32)+(t11>>32);uint64_t t20=x[2]*x[3]+(t11&mask),t21=x[2]*x[4]+(t12&mask)+(t20>>32),t22=x[2]*x[5]+(t12>>32)+(t21>>32);uint64_t*y=o+i;y[0]=t00&mask;y[1]=t10&mask;y[2]=t20&mask;y[3]=t21&mask;y[4]=t22&mask;y[5]=t22>>32;}
 return 0;
}
