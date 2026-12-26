// SPDX-License-Identifier: Apache-2.0
// Head-to-head native -O3 throughput harness (zero Python/ctypes overhead).
// Loads both out/rattle_linalg_cert_proved.so (-O3 --no-fallback) and
// out/c_linalg_baseline.so (gcc -O3 -Wall -Wextra -Werror) via dlopen/dlsym,
// runs warmup + 5 timed batches per function across all 10 exports,
// verifies bit-identical checksums on every function, and prints JSON.
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int64_t (*fn4_t)(int64_t, int64_t, int64_t, int64_t);
typedef int64_t (*fn3_t)(int64_t, int64_t, int64_t);
typedef int64_t (*fn5_t)(int64_t, int64_t, int64_t, int64_t, int64_t);
typedef uint64_t (*cramer3_t)(const int64_t *, const int64_t *, int64_t *, int64_t *);
typedef uint64_t (*ldlt_t)(size_t, size_t, const int64_t *, const int64_t *, const int64_t *, int64_t);
typedef uint64_t (*indef_t)(size_t, const int64_t *, const int64_t *, int64_t *);
typedef uint64_t (*orthog_t)(size_t, size_t, const int64_t *, int64_t, const int64_t *, int64_t *, int64_t *);

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db);
}

static double median5(double a[5]) {
    qsort(a, 5, sizeof(double), cmp_dbl);
    return a[2];
}

static void *must_sym(void *h, const char *name) {
    void *p = dlsym(h, name);
    if (!p) {
        fprintf(stderr, "dlsym failed for %s: %s\n", name, dlerror());
        exit(2);
    }
    return p;
}

static volatile uint64_t g_sink = 0;

static uint64_t run_det2(fn4_t f, size_t iters) {
    uint64_t acc = 0;
    for (size_t i = 0; i < iters; i++) {
        int64_t a00 = (int64_t)((i * 1315423911ULL) & 0xFFFF) - 32768;
        int64_t a01 = (int64_t)((i * 2654435761ULL) & 0xFFFF) - 32768;
        int64_t a10 = (int64_t)((i * 2246822519ULL) & 0xFFFF) - 32768;
        int64_t a11 = (int64_t)((i * 3266489917ULL) & 0xFFFF) - 32768;
        acc ^= (uint64_t)f(a00, a01, a10, a11);
    }
    g_sink ^= acc;
    return acc;
}

static uint64_t run_schur_num(fn3_t f, size_t iters) {
    uint64_t acc = 0;
    for (size_t i = 0; i < iters; i++) {
        int64_t gii = (int64_t)((i * 1315423911ULL) & 0xFFFF) - 32768;
        int64_t g00 = (int64_t)((i * 2654435761ULL) & 0xFFFF) - 32768;
        int64_t gi0 = (int64_t)((i * 2246822519ULL) & 0xFFFF) - 32768;
        acc ^= (uint64_t)f(gii, g00, gi0);
    }
    g_sink ^= acc;
    return acc;
}

static uint64_t run_qform2(fn5_t f, size_t iters) {
    uint64_t acc = 0;
    for (size_t i = 0; i < iters; i++) {
        int64_t g00 = (int64_t)((i * 1315423911ULL) & 0x3FFF) - 8192;
        int64_t g01 = (int64_t)((i * 2654435761ULL) & 0x3FFF) - 8192;
        int64_t g11 = (int64_t)((i * 2246822519ULL) & 0x3FFF) - 8192;
        int64_t u0  = (int64_t)((i * 3266489917ULL) & 0x3FFF) - 8192;
        int64_t u1  = (int64_t)((i * 668265263ULL)  & 0x3FFF) - 8192;
        acc ^= (uint64_t)f(g00, g01, g11, u0, u1);
    }
    g_sink ^= acc;
    return acc;
}

static uint64_t run_cramer3(cramer3_t f, size_t iters) {
    int64_t a[9] = {3, -1, 2, 1, 4, -2, -2, 1, 5};
    int64_t b[3] = {7, -3, 11};
    int64_t nx[3] = {0}, det = 0;
    uint64_t acc = 0;
    for (size_t i = 0; i < iters; i++) {
        b[0] = (int64_t)(i & 127) - 64;
        b[1] = (int64_t)((i * 7) & 127) - 64;
        b[2] = (int64_t)((i * 13) & 127) - 64;
        uint64_t rc = f(a, b, nx, &det);
        acc ^= rc ^ (uint64_t)det ^ (uint64_t)nx[0] ^ (uint64_t)nx[1] ^ (uint64_t)nx[2];
    }
    g_sink ^= acc;
    return acc;
}

static uint64_t run_ldlt(ldlt_t f, size_t iters) {
    // 6x6 exact rational LDL^T PSD matrix (k=6, scale_d=1)
    int64_t L[64] = {0}, G[64] = {0}, D[8] = {2, 3, 1, 4, 2, 5, 0, 0};
    for (size_t i = 0; i < 6; i++) {
        L[i*8 + i] = 1;
        for (size_t r = 0; r < i; r++) L[i*8 + r] = (int64_t)((i + r) % 3) - 1;
    }
    for (size_t i = 0; i < 6; i++)
        for (size_t j = 0; j < 6; j++) {
            int64_t s = 0;
            for (size_t r = 0; r < 6; r++) s += D[r] * L[i*8 + r] * L[j*8 + r];
            G[i*8 + j] = s;
        }
    uint64_t acc = 0;
    for (size_t i = 0; i < iters; i++) {
        acc += f(6, 6, G, L, D, 1);
    }
    g_sink ^= acc;
    return acc;
}

static uint64_t run_indef(indef_t f, size_t iters) {
    int64_t G[64] = {0}, u[8] = {1, -2, 3, -1, 2, -3, 1, -2};
    for (size_t i = 0; i < 8; i++)
        for (size_t j = 0; j < 8; j++)
            G[i*8 + j] = (i == j) ? ((i % 2 == 0) ? 3 : -5) : (int64_t)((i + j) % 5) - 2;
    int64_t q = 0;
    uint64_t acc = 0;
    for (size_t i = 0; i < iters; i++) {
        u[0] = (int64_t)(i & 15) - 8;
        uint64_t rc = f(8, G, u, &q);
        acc ^= rc ^ (uint64_t)q;
    }
    g_sink ^= acc;
    return acc;
}

static uint64_t run_orthog(orthog_t f, size_t iters) {
    // 8x8 Hadamard orthogonal basis (q_scale = 8, k = 6, n = 8)
    static const int64_t H8[8][8] = {
        { 1, 1, 1, 1, 1, 1, 1, 1},
        { 1,-1, 1,-1, 1,-1, 1,-1},
        { 1, 1,-1,-1, 1, 1,-1,-1},
        { 1,-1,-1, 1, 1,-1,-1, 1},
        { 1, 1, 1, 1,-1,-1,-1,-1},
        { 1,-1, 1,-1,-1, 1,-1, 1},
        { 1, 1,-1,-1,-1,-1, 1, 1},
        { 1,-1,-1, 1,-1, 1, 1,-1},
    };
    int64_t Q[64] = {0}, v[8] = {3, -5, 7, -11, 2, 4, -6, 9}, p[8] = {0}, rn = 0;
    for (size_t a = 0; a < 8; a++)
        for (size_t i = 0; i < 8; i++)
            Q[a*8 + i] = H8[a][i];
    uint64_t acc = 0;
    for (size_t i = 0; i < iters; i++) {
        v[0] = (int64_t)(i & 31) - 16;
        uint64_t rc = f(8, 6, Q, 8, v, p, &rn);
        acc ^= rc ^ (uint64_t)rn ^ (uint64_t)p[0];
    }
    g_sink ^= acc;
    return acc;
}

#define BENCH_CASE(NAME, ITERS, RUNNER, TYPE, RSYM, CSYM, FIRST) do { \
    TYPE rf = (TYPE)must_sym(hr, RSYM); \
    TYPE cf = (TYPE)must_sym(hc, CSYM); \
    uint64_t rc_r = RUNNER(rf, (ITERS) / 10); \
    uint64_t rc_c = RUNNER(cf, (ITERS) / 10); \
    if (rc_r != rc_c) { fprintf(stderr, "CHECKSUM MISMATCH on %s: %llu vs %llu\n", NAME, (unsigned long long)rc_r, (unsigned long long)rc_c); return 3; } \
    double rt[5], ct[5]; \
    for (int rep = 0; rep < 5; rep++) { \
        double t0 = now_ns(); rc_r = RUNNER(rf, ITERS); double t1 = now_ns(); rt[rep] = (t1 - t0) / (double)(ITERS); \
        double t2 = now_ns(); rc_c = RUNNER(cf, ITERS); double t3 = now_ns(); ct[rep] = (t3 - t2) / (double)(ITERS); \
        if (rc_r != rc_c) { fprintf(stderr, "CHECKSUM MISMATCH rep %d on %s\n", rep, NAME); return 3; } \
    } \
    double rmed = median5(rt), cmed = median5(ct); \
    printf("%s    {\"function\": \"%s\", \"iters_per_rep\": %zu, \"reps\": 5, \"rattle_o3_ns_per_call\": %.3f, \"gcc_o3_ns_per_call\": %.3f, \"rattle_to_gcc_ratio\": %.3f, \"checksum_match\": true}\n", \
           (FIRST) ? "" : ",", NAME, (size_t)(ITERS), rmed, cmed, rmed / cmed); \
} while (0)

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <rattle.so> <c_baseline.so>\n", argv[0]);
        return 1;
    }
    void *hr = dlopen(argv[1], RTLD_NOW);
    void *hc = dlopen(argv[2], RTLD_NOW);
    if (!hr || !hc) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }
    printf("{\n  \"schema\": \"rattle-o3-vs-gcc-o3-bench-v1\",\n  \"results\": [\n");
    BENCH_CASE("checked_det2",               10000000, run_det2,      fn4_t,     "rattle_la_checked_det2",               "c_la_checked_det2",               1);
    BENCH_CASE("checked_schur_num",          10000000, run_schur_num, fn3_t,     "rattle_la_checked_schur_num",          "c_la_checked_schur_num",          0);
    BENCH_CASE("checked_schur_off",          10000000, run_det2,      fn4_t,     "rattle_la_checked_schur_off",          "c_la_checked_schur_off",          0);
    BENCH_CASE("checked_dot2",               10000000, run_det2,      fn4_t,     "rattle_la_checked_dot2",               "c_la_checked_dot2",               0);
    BENCH_CASE("checked_row_elim",           10000000, run_schur_num, fn3_t,     "rattle_la_checked_row_elim",           "c_la_checked_row_elim",           0);
    BENCH_CASE("checked_qform2",             10000000, run_qform2,    fn5_t,     "rattle_la_checked_qform2",             "c_la_checked_qform2",             0);
    BENCH_CASE("verify_cramer3",              2000000, run_cramer3,   cramer3_t, "rattle_la_verify_cramer3",             "c_la_verify_cramer3",             0);
    BENCH_CASE("verify_ldlt_psd_6x6",          200000, run_ldlt,      ldlt_t,    "rattle_la_verify_ldlt_psd",            "c_la_verify_ldlt_psd",            0);
    BENCH_CASE("verify_indefinite_witness_8x8",500000, run_indef,     indef_t,   "rattle_la_verify_indefinite_witness",  "c_la_verify_indefinite_witness",  0);
    BENCH_CASE("verify_orthog_proj_8x6",       200000, run_orthog,    orthog_t,  "rattle_la_verify_orthog_proj",         "c_la_verify_orthog_proj",         0);
    printf("  ]\n}\n");
    dlclose(hr);
    dlclose(hc);
    return 0;
}
