#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    uint32_t skip_tbl[3073];
    if (fread(skip_tbl, 4, 3073, stdin) != 3073) return 2;
    uint32_t hdr[5];
    if (fread(hdr, 4, 5, stdin) != 5) return 2;
    uint32_t mode = hdr[0], num_rows = hdr[1], n = hdr[2], val_dim = hdr[3], reps = hdr[4];
    if (mode != 3 || num_rows == 0 || n == 0 || n > 192 || val_dim > 256 || reps == 0) return 2;

    size_t d_cnt = (size_t)num_rows * n;
    size_t v_cnt = (size_t)num_rows * n * val_dim;
    uint64_t *all_dists = (uint64_t *)malloc(d_cnt * sizeof(uint64_t));
    uint32_t *all_vals_u = v_cnt ? (uint32_t *)malloc(v_cnt * sizeof(uint32_t)) : NULL;
    float *all_vals_f = v_cnt ? (float *)malloc(v_cnt * sizeof(float)) : NULL;
    if (!all_dists || (v_cnt && (!all_vals_u || !all_vals_f))) return 2;
    if (fread(all_dists, 8, d_cnt, stdin) != d_cnt) return 2;
    if (v_cnt) {
        if (fread(all_vals_u, 4, v_cnt, stdin) != v_cnt) return 2;
        for (size_t k = 0; k < v_cnt; ++k) all_vals_f[k] = (float)all_vals_u[k];
    }

    float w_f[192];
    float acc[256];
    uint64_t checksum = 0;
    const float inv_q16 = 1.0f / 65536.0f;

    for (uint32_t rep = 0; rep < reps; ++rep) {
        for (uint32_t r = 0; r < num_rows; ++r) {
            const uint64_t *d = all_dists + (size_t)r * n;
            uint64_t d_min = d[0];
            for (uint32_t i = 1; i < n; ++i) if (d[i] < d_min) d_min = d[i];
            float z = 0.0f;
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t diff = d[i] - d_min;
                float x = (diff >= 13107200ULL) ? 200.0f : (float)diff * inv_q16;
                float w = expf(-x);
                w_f[i] = w;
                z += w;
            }
            float inv_z = 1.0f / z;
            for (uint32_t i = 0; i < n; ++i) w_f[i] *= inv_z;
            if (val_dim == 0) {
                for (uint32_t i = 0; i < n; ++i) checksum += (uint64_t)(w_f[i] * 65536.0f);
            } else {
                for (uint32_t j = 0; j < val_dim; ++j) acc[j] = 0.0f;
                const float *v_base = all_vals_f + (size_t)r * n * val_dim;
                for (uint32_t i = 0; i < n; ++i) {
                    float wi = w_f[i];
                    const float *vr = v_base + (size_t)i * val_dim;
                    for (uint32_t j = 0; j < val_dim; ++j) acc[j] += wi * vr[j];
                }
                for (uint32_t j = 0; j < val_dim; ++j) checksum += (uint64_t)acc[j];
            }
        }
    }
    fwrite(&checksum, 8, 1, stdout);
    free(all_dists);
    free(all_vals_u);
    free(all_vals_f);
    return 0;
}
