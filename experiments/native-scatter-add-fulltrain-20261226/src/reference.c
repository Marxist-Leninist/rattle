#include <stdint.h>
uint64_t scatter_add_rows(float*dst,const float*src,const uint32_t*idx,uint64_t n,uint64_t rows,uint64_t cols){
 if(!n||!rows||!cols||rows>65535||cols>65535||n>16777216) return 0;
 uint64_t bad=0; for(uint64_t i=0;i<n;i++) if(idx[i]>=rows) bad++;
 if(bad) return 0;
 for(uint64_t i=0;i<n;i++){ float*d=dst+(uint64_t)idx[i]*cols; const float*s=src+i*cols; for(uint64_t j=0;j<cols;j++) d[j]=d[j]+s[j]; }
 return n*cols;
}
