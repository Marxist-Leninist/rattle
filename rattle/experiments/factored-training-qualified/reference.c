#include <stdint.h>
#include <math.h>
uint64_t factor_c(float *p,const float*g,float*m,float*r,float*c,float*s,uint64_t rows,uint64_t cols,float lr,float decay,float b1,float b2,float c1,float c2,float eps){
for(uint64_t j=0;j<cols;j++)s[j]=0; float total=0;
for(uint64_t i=0;i<rows;i++){float acc=0;for(uint64_t j=0;j<cols;j++){float x=g[i*cols+j],z=x*x;acc=acc+z;s[j]=s[j]+z;}float ri=b2*r[i]+(1-b2)*(acc/(float)cols);r[i]=ri;total=total+ri;}
for(uint64_t j=0;j<cols;j++)c[j]=b2*c[j]+(1-b2)*(s[j]/(float)rows);
float avg=total/(float)rows,w=1-lr*decay;
for(uint64_t i=0;i<rows;i++)for(uint64_t j=0;j<cols;j++){uint64_t k=i*cols+j;float mm=b1*m[k]+(1-b1)*g[k],vv=avg>0?(r[i]/avg)*c[j]:0;m[k]=mm;p[k]=p[k]*w-lr*(mm/c1)/(sqrtf(vv/c2)+eps);}return rows*cols;}
