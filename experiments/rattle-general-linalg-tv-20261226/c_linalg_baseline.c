// SPDX-License-Identifier: Apache-2.0
// Matched C11 (-O3) baseline implementing the exact same 10 linear-algebra &
// certificate verification functions as rattle_linalg_cert.rt for fair head-to-head benchmarking.
#include <stdint.h>
#include <stddef.h>

static const int64_t ERR_SENTINEL = -9223372036854775807LL;

int64_t c_la_checked_det2(int64_t a00, int64_t a01, int64_t a10, int64_t a11) {
    if (a00 < -1073741824LL || a00 > 1073741824LL) return ERR_SENTINEL;
    if (a01 < -1073741824LL || a01 > 1073741824LL) return ERR_SENTINEL;
    if (a10 < -1073741824LL || a10 > 1073741824LL) return ERR_SENTINEL;
    if (a11 < -1073741824LL || a11 > 1073741824LL) return ERR_SENTINEL;
    return a00 * a11 - a01 * a10;
}

int64_t c_la_checked_schur_num(int64_t gii, int64_t g00, int64_t gi0) {
    if (gii < -1073741824LL || gii > 1073741824LL) return ERR_SENTINEL;
    if (g00 < -1073741824LL || g00 > 1073741824LL) return ERR_SENTINEL;
    if (gi0 < -1073741824LL || gi0 > 1073741824LL) return ERR_SENTINEL;
    return g00 * gii - gi0 * gi0;
}

int64_t c_la_checked_schur_off(int64_t gij, int64_t g00, int64_t gi0, int64_t g0j) {
    if (gij < -1073741824LL || gij > 1073741824LL) return ERR_SENTINEL;
    if (g00 < -1073741824LL || g00 > 1073741824LL) return ERR_SENTINEL;
    if (gi0 < -1073741824LL || gi0 > 1073741824LL) return ERR_SENTINEL;
    if (g0j < -1073741824LL || g0j > 1073741824LL) return ERR_SENTINEL;
    return g00 * gij - gi0 * g0j;
}

int64_t c_la_checked_dot2(int64_t u0, int64_t u1, int64_t v0, int64_t v1) {
    if (u0 < -1073741824LL || u0 > 1073741824LL) return ERR_SENTINEL;
    if (u1 < -1073741824LL || u1 > 1073741824LL) return ERR_SENTINEL;
    if (v0 < -1073741824LL || v0 > 1073741824LL) return ERR_SENTINEL;
    if (v1 < -1073741824LL || v1 > 1073741824LL) return ERR_SENTINEL;
    return u0 * v0 + u1 * v1;
}

int64_t c_la_checked_row_elim(int64_t apj, int64_t aqj, int64_t c) {
    if (apj < -1152921504606846976LL || apj > 1152921504606846976LL) return ERR_SENTINEL;
    if (aqj < -1073741824LL || aqj > 1073741824LL) return ERR_SENTINEL;
    if (c   < -1073741824LL || c   > 1073741824LL) return ERR_SENTINEL;
    return apj + c * aqj;
}

int64_t c_la_checked_qform2(int64_t g00, int64_t g01, int64_t g11, int64_t u0, int64_t u1) {
    if (g00 < -262144LL || g00 > 262144LL) return ERR_SENTINEL;
    if (g01 < -262144LL || g01 > 262144LL) return ERR_SENTINEL;
    if (g11 < -262144LL || g11 > 262144LL) return ERR_SENTINEL;
    if (u0  < -262144LL || u0  > 262144LL) return ERR_SENTINEL;
    if (u1  < -262144LL || u1  > 262144LL) return ERR_SENTINEL;
    return g00 * (u0 * u0) + 2LL * (g01 * (u0 * u1)) + g11 * (u1 * u1);
}

uint64_t c_la_verify_cramer3(const int64_t a[9], const int64_t b[3], int64_t num_x[3], int64_t *out_det) {
    for (int i = 0; i < 9; i++) {
        if (a[i] < -1024LL || a[i] > 1024LL) { *out_det = 0; num_x[0]=num_x[1]=num_x[2]=0; return 2; }
    }
    for (int i = 0; i < 3; i++) {
        if (b[i] < -1024LL || b[i] > 1024LL) { *out_det = 0; num_x[0]=num_x[1]=num_x[2]=0; return 2; }
    }
    int64_t a00=a[0], a01=a[1], a02=a[2], a10=a[3], a11=a[4], a12=a[5], a20=a[6], a21=a[7], a22=a[8];
    int64_t b0=b[0], b1=b[1], b2=b[2];
    int64_t c00 = a11*a22 - a12*a21, c01 = a02*a21 - a01*a22, c02 = a01*a12 - a02*a11;
    int64_t c10 = a12*a20 - a10*a22, c11 = a00*a22 - a02*a20, c12 = a02*a10 - a00*a12;
    int64_t c20 = a10*a21 - a11*a20, c21 = a01*a20 - a00*a21, c22 = a00*a11 - a01*a10;
    int64_t det = a00*c00 + a01*c10 + a02*c20;
    *out_det = det;
    if (det == 0) { num_x[0]=num_x[1]=num_x[2]=0; return 1; }
    int64_t x0 = c00*b0 + c01*b1 + c02*b2;
    int64_t x1 = c10*b0 + c11*b1 + c12*b2;
    int64_t x2 = c20*b0 + c21*b1 + c22*b2;
    num_x[0]=x0; num_x[1]=x1; num_x[2]=x2;
    if (a00*x0 + a01*x1 + a02*x2 != det*b0) return 3;
    if (a10*x0 + a11*x1 + a12*x2 != det*b1) return 3;
    if (a20*x0 + a21*x1 + a22*x2 != det*b2) return 3;
    return 0;
}

uint64_t c_la_verify_ldlt_psd(size_t n, size_t k, const int64_t g_mat[64], const int64_t l_mat[64], const int64_t d_vec[8], int64_t scale_d) {
    if (n == 0 || n > 8 || k == 0 || k > 8 || scale_d < 1 || scale_d > 4096) return 1;
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            int64_t gij = g_mat[i*8+j], gji = g_mat[j*8+i];
            if (gij < -4096 || gij > 4096 || gji < -4096 || gji > 4096 || gij != gji) return 4;
            int64_t acc = 0;
            for (size_t r = 0; r < k; r++) {
                int64_t dr = d_vec[r];
                if (dr < 0 || dr > 4096) return 2;
                int64_t lir = l_mat[i*8+r], ljr = l_mat[j*8+r];
                if (lir < -4096 || lir > 4096 || ljr < -4096 || ljr > 4096) return 3;
                acc += (dr * lir) * ljr;
            }
            if (acc != scale_d * gij) return 5;
        }
    }
    return 0;
}

uint64_t c_la_verify_indefinite_witness(size_t n, const int64_t g_mat[64], const int64_t u_vec[8], int64_t *out_qform) {
    *out_qform = 0;
    if (n == 0 || n > 8) return 2;
    int64_t q = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ui = u_vec[i];
        if (ui < -4096 || ui > 4096) return 3;
        int64_t row_dot = 0;
        for (size_t j = 0; j < n; j++) {
            int64_t gij = g_mat[i*8+j], gji = g_mat[j*8+i];
            if (gij < -4096 || gij > 4096 || gji < -4096 || gji > 4096 || gij != gji) return 4;
            int64_t uj = u_vec[j];
            if (uj < -4096 || uj > 4096) return 3;
            row_dot += gij * uj;
        }
        q += ui * row_dot;
    }
    *out_qform = q;
    return (q < 0) ? 0 : 1;
}

uint64_t c_la_verify_orthog_proj(size_t n, size_t k, const int64_t q_mat[64], int64_t q_scale, const int64_t v_vec[8], int64_t out_proj_num[8], int64_t *out_res_norm2) {
    *out_res_norm2 = 0;
    if (n == 0 || n > 8 || k == 0 || k > n || q_scale < 1 || q_scale > 256) return 1;
    for (size_t a = 0; a < k; a++) {
        for (size_t b = 0; b < k; b++) {
            int64_t d = 0;
            for (size_t i = 0; i < n; i++) {
                int64_t qai = q_mat[a*8+i], qbi = q_mat[b*8+i];
                if (qai < -64 || qai > 64 || qbi < -64 || qbi > 64) return 2;
                d += qai * qbi;
            }
            if (d != ((a == b) ? q_scale : 0)) return 3;
        }
    }
    int64_t coeff[8] = {0};
    for (size_t a = 0; a < k; a++) {
        int64_t ca = 0;
        for (size_t i = 0; i < n; i++) {
            int64_t qai = q_mat[a*8+i], vvi = v_vec[i];
            if (qai < -64 || qai > 64 || vvi < -64 || vvi > 64) return 2;
            ca += qai * vvi;
        }
        coeff[a] = ca;
    }
    int64_t res_vec[8] = {0}, p_norm2 = 0, r_norm2 = 0, v_norm2 = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t pi = 0;
        for (size_t a = 0; a < k; a++) {
            int64_t ca = coeff[a], qai = q_mat[a*8+i];
            if (ca < -32768 || ca > 32768 || qai < -64 || qai > 64) return 2;
            pi += ca * qai;
        }
        out_proj_num[i] = pi;
        int64_t vvi = v_vec[i];
        if (vvi < -64 || vvi > 64) return 2;
        int64_t ri = q_scale * vvi - pi;
        res_vec[i] = ri;
        p_norm2 += pi * pi;
        r_norm2 += ri * ri;
        v_norm2 += vvi * vvi;
    }
    for (size_t b = 0; b < k; b++) {
        int64_t od = 0;
        for (size_t i = 0; i < n; i++) {
            int64_t qbi = q_mat[b*8+i], ri = res_vec[i];
            if (qbi < -64 || qbi > 64 || ri < -33554432 || ri > 33554432) return 2;
            od += qbi * ri;
        }
        if (od != 0) return 4;
    }
    *out_res_norm2 = r_norm2;
    return ((q_scale * q_scale) * v_norm2 == p_norm2 + r_norm2) ? 0 : 5;
}
