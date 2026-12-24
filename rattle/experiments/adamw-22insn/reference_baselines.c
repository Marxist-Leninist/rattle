#include <stdint.h>
#include <math.h>

uint64_t adamw_c_exact(float *restrict p, const float *restrict g, float *restrict m, float *restrict v, uint64_t n,
                       float lr, float decay, float b1, float b2, float c1, float c2, float eps) {
    const float w = 1.0f - lr * decay;
    for (uint64_t i = 0; i < n; i++) {
        float x = g[i];
        float mm = b1 * m[i] + (1.0f - b1) * x;
        float vv = b2 * v[i] + (1.0f - b2) * (x * x);
        m[i] = mm;
        v[i] = vv;
        p[i] = p[i] * w - lr * (mm / c1) / (sqrtf(vv / c2) + eps);
    }
    return n;
}

uint64_t adamw_c_hoisted(float *restrict p, const float *restrict g, float *restrict m, float *restrict v, uint64_t n,
                         float lr, float decay, float b1, float b2, float c1, float c2, float eps) {
    const float w = 1.0f - lr * decay;
    const float om1 = 1.0f - b1;
    const float om2 = 1.0f - b2;
    const float step = lr / c1;
    const float inv_c2 = 1.0f / c2;
    for (uint64_t i = 0; i < n; i++) {
        float x = g[i];
        float mm = b1 * m[i] + om1 * x;
        float vv = b2 * v[i] + om2 * (x * x);
        m[i] = mm;
        v[i] = vv;
        p[i] = w * p[i] - (step * mm) / (sqrtf(vv * inv_c2) + eps);
    }
    return n;
}
