#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

int64_t c_rmsnorm_fwd(
    const float *x, const float *g, float *y, float *inv_rms,
    uint64_t rows, uint64_t d, float eps
) {
    if (rows == 0 || d == 0) return -1;
    float inv_d = 1.0f / (float)d;
    for (uint64_t r = 0; r < rows; r++) {
        const float *xr = x + r * d;
        float *yr = y + r * d;
        float sum_sq = 0.0f;
        for (uint64_t j = 0; j < d; j++) {
            sum_sq += xr[j] * xr[j];
        }
        float inv = 1.0f / sqrtf(sum_sq * inv_d + eps);
        inv_rms[r] = inv;
        for (uint64_t j = 0; j < d; j++) {
            yr[j] = xr[j] * inv * g[j];
        }
    }
    return 0;
}

int64_t c_rmsnorm_bwd(
    const float *x, const float *g, const float *inv_rms, const float *dy,
    float *dx, float *dg, uint64_t rows, uint64_t d
) {
    if (rows == 0 || d == 0) return -1;
    memset(dg, 0, (size_t)d * sizeof(float));
    float inv_d = 1.0f / (float)d;
    for (uint64_t r = 0; r < rows; r++) {
        const float *xr = x + r * d;
        const float *dyr = dy + r * d;
        float *dxr = dx + r * d;
        float inv = inv_rms[r];
        float dot = 0.0f;
        for (uint64_t j = 0; j < d; j++) {
            dot += (dyr[j] * g[j]) * xr[j];
        }
        float coeff = inv * inv * inv * inv_d * dot;
        for (uint64_t j = 0; j < d; j++) {
            dxr[j] = dyr[j] * g[j] * inv - coeff * xr[j];
            dg[j] += dyr[j] * xr[j] * inv;
        }
    }
    return 0;
}

int64_t c_relu2_rmsnorm_fwd(
    const float *u, const float *g, float *y, float *inv_rms,
    uint64_t rows, uint64_t ff, float eps
) {
    if (rows == 0 || ff == 0) return -1;
    float inv_f = 1.0f / (float)ff;
    for (uint64_t r = 0; r < rows; r++) {
        const float *ur = u + r * ff;
        float *yr = y + r * ff;
        float sum_s2 = 0.0f;
        for (uint64_t j = 0; j < ff; j++) {
            float rv = ur[j] > 0.0f ? ur[j] : 0.0f;
            float sv = rv * rv;
            sum_s2 += sv * sv;
        }
        float inv = 1.0f / sqrtf(sum_s2 * inv_f + eps);
        inv_rms[r] = inv;
        for (uint64_t j = 0; j < ff; j++) {
            float rv = ur[j] > 0.0f ? ur[j] : 0.0f;
            yr[j] = (rv * rv) * inv * g[j];
        }
    }
    return 0;
}

int64_t c_relu2_rmsnorm_bwd(
    const float *u, const float *g, const float *inv_rms, const float *dy,
    float *du, float *dg, uint64_t rows, uint64_t ff
) {
    if (rows == 0 || ff == 0) return -1;
    memset(dg, 0, (size_t)ff * sizeof(float));
    float inv_f = 1.0f / (float)ff;
    for (uint64_t r = 0; r < rows; r++) {
        const float *ur = u + r * ff;
        const float *dyr = dy + r * ff;
        float *dur = du + r * ff;
        float inv = inv_rms[r];
        float dot = 0.0f;
        for (uint64_t j = 0; j < ff; j++) {
            float rv = ur[j] > 0.0f ? ur[j] : 0.0f;
            dot += (dyr[j] * g[j]) * (rv * rv);
        }
        float coeff = inv * inv * inv * inv_f * dot;
        for (uint64_t j = 0; j < ff; j++) {
            float rv = ur[j] > 0.0f ? ur[j] : 0.0f;
            float sv = rv * rv;
            float ds = dyr[j] * g[j] * inv - coeff * sv;
            dur[j] = 2.0f * rv * ds;
            dg[j] += dyr[j] * sv * inv;
        }
    }
    return 0;
}

int64_t c_qknorm_rope_fwd(
    const float *x, const float *cos_tab, const float *sin_tab,
    float *y, float *inv_norm,
    uint64_t bh, uint64_t t_len, uint64_t hd, float scale
) {
    if (bh == 0 || t_len == 0 || hd < 2 || (hd & 1)) return -1;
    uint64_t half = hd / 2;
    for (uint64_t h = 0; h < bh; h++) {
        for (uint64_t ti = 0; ti < t_len; ti++) {
            uint64_t row = h * t_len + ti;
            const float *xr = x + row * hd;
            float *yr = y + row * hd;
            float nsq = 0.0f;
            for (uint64_t j = 0; j < hd; j++) nsq += xr[j] * xr[j];
            float norm = sqrtf(nsq);
            float inv = scale / (norm > 1.0e-12f ? norm : 1.0e-12f);
            inv_norm[row] = inv;
            const float *ct = cos_tab + ti * half;
            const float *st = sin_tab + ti * half;
            for (uint64_t p = 0; p < half; p++) {
                float x0 = xr[2 * p] * inv;
                float x1 = xr[2 * p + 1] * inv;
                yr[2 * p]     = x0 * ct[p] - x1 * st[p];
                yr[2 * p + 1] = x0 * st[p] + x1 * ct[p];
            }
        }
    }
    return 0;
}

int64_t c_qknorm_rope_bwd(
    const float *x, const float *cos_tab, const float *sin_tab,
    const float *inv_norm, const float *dy, float *dx,
    uint64_t bh, uint64_t t_len, uint64_t hd, float scale
) {
    if (bh == 0 || t_len == 0 || hd < 2 || (hd & 1)) return -1;
    uint64_t half = hd / 2;
    float inv_scale = 1.0f / scale;
    float clamp_inv = scale / 1.0e-12f;
    for (uint64_t h = 0; h < bh; h++) {
        for (uint64_t ti = 0; ti < t_len; ti++) {
            uint64_t row = h * t_len + ti;
            const float *xr = x + row * hd;
            const float *dyr = dy + row * hd;
            float *dxr = dx + row * hd;
            float inv = inv_norm[row];
            const float *ct = cos_tab + ti * half;
            const float *st = sin_tab + ti * half;
            float dot = 0.0f;
            for (uint64_t p = 0; p < half; p++) {
                float dy0 = dyr[2 * p], dy1 = dyr[2 * p + 1];
                float r0 = dy0 * ct[p] + dy1 * st[p];
                float r1 = dy1 * ct[p] - dy0 * st[p];
                dxr[2 * p] = r0;
                dxr[2 * p + 1] = r1;
                dot += r0 * xr[2 * p] + r1 * xr[2 * p + 1];
            }
            float coeff = 0.0f;
            if (inv < clamp_inv) {
                float inv_n = inv * inv_scale;
                coeff = inv * inv_n * inv_n * dot;
            }
            for (uint64_t j = 0; j < hd; j++) {
                dxr[j] = dxr[j] * inv - xr[j] * coeff;
            }
        }
    }
    return 0;
}
