#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t TABLE[3073];

static inline uint64_t eval_exp_q16(uint64_t x) {
    if (x >= 786432ULL) return (uint64_t)TABLE[3072];
    uint64_t i = x >> 8;
    uint64_t t = x & 255ULL;
    uint64_t lo = (uint64_t)TABLE[i];
    uint64_t hi = (uint64_t)TABLE[i + 1];
    return (lo * (256ULL - t) + hi * t) >> 8;
}

int main(void) {
    if (fread(TABLE, 4, 3073, stdin) != 3073) return 2;
    uint32_t hdr[5];
    if (fread(hdr, 4, 5, stdin) != 5) return 2;
    uint32_t mode = hdr[0], num_rows = hdr[1], n = hdr[2], val_dim = hdr[3], reps = hdr[4];
    if (mode != 3 || num_rows == 0 || n == 0 || n > 192 || val_dim > 256 || reps == 0) return 2;

    size_t d_cnt = (size_t)num_rows * n;
    size_t v_cnt = (size_t)num_rows * n * val_dim;
    uint64_t *all_dists = (uint64_t *)malloc(d_cnt * sizeof(uint64_t));
    uint32_t *all_vals = v_cnt ? (uint32_t *)malloc(v_cnt * sizeof(uint32_t)) : NULL;
    if (!all_dists || (v_cnt && !all_vals)) return 2;
    if (fread(all_dists, 8, d_cnt, stdin) != d_cnt) return 2;
    if (v_cnt && fread(all_vals, 4, v_cnt, stdin) != v_cnt) return 2;

    uint64_t raw_w[192];
    uint32_t w_buf[192];
    uint64_t acc[256];
    uint64_t checksum = 0;

    for (uint32_t rep = 0; rep < reps; ++rep) {
        for (uint32_t r = 0; r < num_rows; ++r) {
            const uint64_t *d = all_dists + (size_t)r * n;
            uint64_t d_min = d[0];
            for (uint32_t i = 1; i < n; ++i) if (d[i] < d_min) d_min = d[i];
            uint64_t z = 0;
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t w = eval_exp_q16(d[i] - d_min);
                raw_w[i] = w;
                z += w;
            }
            uint64_t inv_z = 281474976710656ULL / z;
            uint64_t q_sum = 0;
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t q = (raw_w[i] * inv_z) >> 32;
                w_buf[i] = (uint32_t)q;
                q_sum += q;
            }
            checksum += (65536ULL - q_sum);
            if (val_dim == 0) {
                for (uint32_t i = 0; i < n; ++i) checksum += w_buf[i];
            } else {
                for (uint32_t j = 0; j < val_dim; ++j) acc[j] = 0;
                const uint32_t *v_base = all_vals + (size_t)r * n * val_dim;
                for (uint32_t i = 0; i < n; ++i) {
                    uint64_t q = w_buf[i];
                    if (q) {
                        const uint32_t *vr = v_base + (size_t)i * val_dim;
                        for (uint32_t j = 0; j < val_dim; ++j) acc[j] += q * (uint64_t)vr[j];
                    }
                }
                for (uint32_t j = 0; j < val_dim; ++j) checksum += (acc[j] >> 16);
            }
        }
    }
    fwrite(&checksum, 8, 1, stdout);
    free(all_dists);
    free(all_vals);
    return 0;
}
