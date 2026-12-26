#include <stdint.h>
#include <stddef.h>
#include <math.h>

/* Matched C control for factor.rt in dot-rattle-factor-pairrows.6TJdz5bH.
 * Operation order, shape/scalar/address/overlap guards mirror that source.
 * Caller owns aligned, initialized, live, exclusive buffers. Numeric address
 * checks do not establish allocation validity. Not a whole-program proof.
 */
static int valid(uint64_t a, uint64_t n) {
    return a > 0 && a <= UINT64_C(281474976710656) && a % 4 == 0
        && n > 0 && n <= UINT64_C(4294967296);
}
static int sep(uint64_t a, uint64_t n, uint64_t b, uint64_t m) {
    return a + n <= b || b + m <= a;
}
uint64_t factor_c_pairrows(
    float *p, const float *g, float *m, float *r, float *c, float *s,
    uint64_t rows, uint64_t cols,
    float lr, float decay, float b1, float b2, float c1, float c2, float eps
) {
    if (rows == 0 || cols == 0 || rows > 65535 || cols > 65535) return 0;
    const uint64_t n = rows * cols;
    if (n > UINT64_C(1073741824)) return 0;
    if (!(lr >= 0.0f && decay >= 0.0f && b1 >= 0.0f && b1 < 1.0f
          && b2 >= 0.0f && b2 < 1.0f && c1 > 0.0f && c2 > 0.0f
          && eps > 0.0f)) return 0;
    const uint64_t aa = (uint64_t)(uintptr_t)p;
    const uint64_t bb = (uint64_t)(uintptr_t)g;
    const uint64_t cc = (uint64_t)(uintptr_t)m;
    const uint64_t dd = (uint64_t)(uintptr_t)r;
    const uint64_t ee = (uint64_t)(uintptr_t)c;
    const uint64_t ff = (uint64_t)(uintptr_t)s;
    if (!valid(aa,n*4) || !valid(bb,n*4) || !valid(cc,n*4)
        || !valid(dd,rows*4) || !valid(ee,cols*4) || !valid(ff,cols*4))
        return 0;
    if (!sep(aa,n*4,bb,n*4) || !sep(aa,n*4,cc,n*4)
        || !sep(aa,n*4,dd,rows*4) || !sep(aa,n*4,ee,cols*4)
        || !sep(aa,n*4,ff,cols*4) || !sep(bb,n*4,cc,n*4)
        || !sep(bb,n*4,dd,rows*4) || !sep(bb,n*4,ee,cols*4)
        || !sep(bb,n*4,ff,cols*4) || !sep(cc,n*4,dd,rows*4)
        || !sep(cc,n*4,ee,cols*4) || !sep(cc,n*4,ff,cols*4)
        || !sep(dd,rows*4,ee,cols*4) || !sep(dd,rows*4,ff,cols*4)
        || !sep(ee,cols*4,ff,cols*4))
        return 0;
    for (size_t j = 0; j < (size_t)cols; ++j) s[j] = 0.0f;
    float total = 0.0f;
    for (size_t pair = 0; pair < (size_t)(rows/2); ++pair) {
        const size_t i = pair*2;
        const size_t base0 = i*(size_t)cols;
        const size_t base1 = base0+(size_t)cols;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (size_t j = 0; j < (size_t)cols; ++j) {
            const float x0 = g[base0+j], x1 = g[base1+j];
            const float z0 = x0*x0, z1 = x1*x1;
            acc0 = acc0+z0;
            acc1 = acc1+z1;
            s[j] = (s[j]+z0)+z1;
        }
        const float ri0 = b2*r[i]+(1.0f-b2)*(acc0/(float)cols);
        r[i] = ri0;
        total = total+ri0;
        const float ri1 = b2*r[i+1]+(1.0f-b2)*(acc1/(float)cols);
        r[i+1] = ri1;
        total = total+ri1;
    }
    if (rows%2 == 1) {
        const size_t i = (size_t)(rows-1);
        const size_t base = i*(size_t)cols;
        float acc = 0.0f;
        for (size_t j = 0; j < (size_t)cols; ++j) {
            const float x = g[base+j], z = x*x;
            acc = acc+z;
            s[j] = s[j]+z;
        }
        const float ri = b2*r[i]+(1.0f-b2)*(acc/(float)cols);
        r[i] = ri;
        total = total+ri;
    }
    for (size_t j = 0; j < (size_t)cols; ++j)
        c[j] = b2*c[j]+(1.0f-b2)*(s[j]/(float)rows);
    const float avg = total/(float)rows;
    const float w = 1.0f-lr*decay;
    for (size_t i = 0; i < (size_t)rows; ++i) {
        for (size_t j = 0; j < (size_t)cols; ++j) {
            const size_t k = i*(size_t)cols+j;
            const float x = g[k];
            const float mm = b1*m[k]+(1.0f-b1)*x;
            const float vv = avg > 0.0f ? (r[i]/avg)*c[j] : 0.0f;
            m[k] = mm;
            p[k] = p[k]*w-lr*(mm/c1)/(sqrtf(vv/c2)+eps);
        }
    }
    return n;
}
