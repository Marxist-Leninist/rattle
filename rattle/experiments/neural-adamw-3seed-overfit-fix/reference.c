#include <stdint.h>
#include <math.h>

uint64_t adamw_c_exact(
    float *restrict p, const float *restrict g, float *restrict m, float *restrict v,
    uint64_t n, float lr, float decay, float b1, float b2, float c1, float c2, float eps
) {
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

uint64_t adamw_c_hoisted(
    float *restrict p, const float *restrict g, float *restrict m, float *restrict v,
    uint64_t n, float lr, float decay, float b1, float b2, float c1, float c2, float eps, float g_scale
) {
    const float w = 1.0f - lr * decay;
    const float sc2 = sqrtf(c2);
    const float step = (lr * sc2) / c1;
    const float eps_s = eps * sc2;
    const float om1 = (1.0f - b1) * g_scale;
    const float om2 = (1.0f - b2) * (g_scale * g_scale);
    for (uint64_t i = 0; i < n; i++) {
        float x = g[i];
        float mm = b1 * m[i] + om1 * x;
        m[i] = mm;
        float vv = b2 * v[i] + om2 * (x * x);
        v[i] = vv;
        p[i] = p[i] * w - (step * mm) / (sqrtf(vv) + eps_s);
    }
    return n;
}
