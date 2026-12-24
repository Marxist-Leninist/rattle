
#include <stdint.h>
#include <math.h>

uint64_t c_sgd_step_f32(float *restrict w, const float *restrict g, uint64_t n, float lr, float wd) {
    if (wd == 0.0f) {
        for (uint64_t i = 0; i < n; ++i) {
            w[i] -= lr * g[i];
        }
    } else {
        float decay = 1.0f - lr * wd;
        for (uint64_t i = 0; i < n; ++i) {
            w[i] = w[i] * decay - lr * g[i];
        }
    }
    return n;
}

uint64_t c_momentum_step_f32(float *restrict w, const float *restrict g, float *restrict v, uint64_t n, float lr, float beta, float wd) {
    if (wd == 0.0f) {
        for (uint64_t i = 0; i < n; ++i) {
            float vi = beta * v[i] + g[i];
            v[i] = vi;
            w[i] -= lr * vi;
        }
    } else {
        float decay = 1.0f - lr * wd;
        for (uint64_t i = 0; i < n; ++i) {
            float vi = beta * v[i] + g[i];
            v[i] = vi;
            w[i] = w[i] * decay - lr * vi;
        }
    }
    return n;
}

uint64_t c_adamw_step_f32(float *restrict w, const float *restrict g, float *restrict m, float *restrict v, uint64_t n,
                          float lr, float beta1, float beta2, float eps, float wd, float bc1_inv, float bc2_sqrt_inv) {
    float decay = 1.0f - lr * wd;
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    float step_size = lr * bc1_inv;
    for (uint64_t i = 0; i < n; ++i) {
        float gi = g[i];
        float mi = beta1 * m[i] + one_m_b1 * gi;
        float vi = beta2 * v[i] + one_m_b2 * (gi * gi);
        m[i] = mi;
        v[i] = vi;
        float denom = sqrtf(vi) * bc2_sqrt_inv + eps;
        w[i] = w[i] * decay - (step_size * mi) / denom;
    }
    return n;
}
