/* Control libraries for my ctypes harness (not Rattle code, not a proof of anything about the published library).
   -DFAULT=0 : straightforward C; -DFAULT=1 : gram gate squares c in 32 bits; -DFAULT=2 : covariance sign codes swapped;
   -DFAULT=3 : scatter_nonnegative strict; -DFAULT=4 : append_product_sum wrong only when x==512 && y==512 */
#include <stdint.h>
typedef uint64_t u;
#define S ((u)-1)
u fm_append_count(u n){ return n<=63 ? n+1 : S; }
u fm_append_sum(u s,u x){ return (s<=32256&&x<=512) ? s+x : S; }
u fm_append_square_sum(u q,u x){ return (q<=16515072&&x<=512) ? q+x*x : S; }
u fm_append_product_sum(u p,u x,u y){ if(!(p<=16515072&&x<=512&&y<=512)) return S;
#if FAULT==4
  if(x==512&&y==512) return p+x*y-1;
#endif
  return p+x*y; }
u fm_merge_count(u a,u b){ return (a<=64&&b<=64&&a+b<=64) ? a+b : S; }
u fm_merge_sum(u a,u b){ return (a<=32768&&b<=32768&&a+b<=32768) ? a+b : S; }
u fm_merge_square_sum(u a,u b){ return (a<=16777216&&b<=16777216&&a+b<=16777216) ? a+b : S; }
u fm_scatter_nonnegative(u n,u s,u q){ if(!(n<=64&&s<=32768&&q<=16777216)) return S;
#if FAULT==3
  return s*s<n*q;
#else
  return s*s<=n*q;
#endif
}
u fm_scatter_numerator(u n,u s,u q){ return (n<=64&&s<=32768&&q<=16777216&&s*s<=n*q) ? n*q-s*s : S; }
u fm_population_denominator(u n){ return (1<=n&&n<=64) ? n*n : S; }
u fm_sample_denominator(u n){ return (2<=n&&n<=64) ? n*(n-1) : S; }
u fm_covariance_magnitude(u n,u sx,u sy,u p){ if(!(n<=64&&sx<=32768&&sy<=32768&&p<=16777216)) return S; u l=n*p,r=sx*sy; return l>=r?l-r:r-l; }
u fm_covariance_sign(u n,u sx,u sy,u p){ if(!(n<=64&&sx<=32768&&sy<=32768&&p<=16777216)) return S; u l=n*p,r=sx*sy;
#if FAULT==2
  return l==r?0:(l>r?2:1);
#else
  return l==r?0:(l>r?1:2);
#endif
}
u fm_gram_psd_gate(u dx,u dy,u c){ if(!(dx<=1073741824&&dy<=1073741824&&c<=1073741824)) return S;
#if FAULT==1
  return (u)(uint32_t)(c*c) <= dx*dy;
#else
  return c*c<=dx*dy;
#endif
}
