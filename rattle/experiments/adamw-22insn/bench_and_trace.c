#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef uint64_t (*adamw_fn)(
    float *p, const float *g, float *m, float *v, uint64_t n,
    float lr, float decay, float b1, float b2, float c1, float c2, float eps);

// Mirrors formally proved `select_isa_tier` in proofs/main.rt:
//   3 = AVX-512 (only if has_avx512f && avx512_faster && n >= 16)
//   2 = Rattle AVX2 (only if has_avx2 && n >= 16)
//   1 = Ivy Bridge AVX1 (only if has_avx1 && n >= 8)
//   0 = Universal SSE2 / Scalar fallback (always executable)
static uint64_t select_isa_tier(int has_avx512f, int avx512_faster, int has_avx2, int has_avx1, uint64_t n) {
    if (has_avx512f && avx512_faster && n >= 16) return 3;
    if (has_avx2 && n >= 16) return 2;
    if (has_avx1 && n >= 8) return 1;
    return 0;
}

static uint64_t measure_overhead_steps(void) {
    pid_t pid = fork();
    if (pid == 0) {
        ptrace(PTRACE_TRACEME, 0, NULL, NULL);
        raise(SIGSTOP);
        raise(SIGTRAP);
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    uint64_t steps = 0;
    while (1) {
        if (ptrace(PTRACE_SINGLESTEP, pid, NULL, NULL) != 0) break;
        if (waitpid(pid, &status, 0) < 0) break;
        if (WIFEXITED(status) || WIFSIGNALED(status)) break;
        if (WIFSTOPPED(status) && WSTOPSIG(status) == SIGTRAP) {
            siginfo_t si;
            if (ptrace(PTRACE_GETSIGINFO, pid, NULL, &si) == 0 && si.si_code == SI_TKILL) {
                ptrace(PTRACE_CONT, pid, NULL, NULL);
                waitpid(pid, &status, 0);
                break;
            }
            steps++;
        }
    }
    return steps;
}

static uint64_t count_retired_steps(
    adamw_fn fn, float *p, const float *g, float *m, float *v, uint64_t n,
    float lr, float decay, float b1, float b2, float c1, float c2, float eps)
{
    // Warm PLT/TLS before tracing
    if (fn(p, g, m, v, n, lr, decay, b1, b2, c1, c2, eps) != n) exit(91);
    pid_t pid = fork();
    if (pid == 0) {
        ptrace(PTRACE_TRACEME, 0, NULL, NULL);
        raise(SIGSTOP);
        uint64_t rc = fn(p, g, m, v, n, lr, decay, b1, b2, c1, c2, eps);
        raise(SIGTRAP);
        _exit(rc == n ? 0 : 92);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    uint64_t steps = 0;
    while (1) {
        if (ptrace(PTRACE_SINGLESTEP, pid, NULL, NULL) != 0) break;
        if (waitpid(pid, &status, 0) < 0) break;
        if (WIFEXITED(status) || WIFSIGNALED(status)) break;
        if (WIFSTOPPED(status) && WSTOPSIG(status) == SIGTRAP) {
            siginfo_t si;
            if (ptrace(PTRACE_GETSIGINFO, pid, NULL, &si) == 0 && si.si_code == SI_TKILL) {
                ptrace(PTRACE_CONT, pid, NULL, NULL);
                waitpid(pid, &status, 0);
                break;
            }
            steps++;
        }
    }
    return steps;
}

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint32_t f32_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static uint32_t ulp_diff(float a, float b) {
    int32_t ia = (int32_t)f32_bits(a);
    int32_t ib = (int32_t)f32_bits(b);
    if (ia < 0) ia = (int32_t)0x80000000U - ia;
    if (ib < 0) ib = (int32_t)0x80000000U - ib;
    int64_t d = (int64_t)ia - (int64_t)ib;
    return (uint32_t)(d < 0 ? -d : d);
}

static void init_arrays(float *p, float *g, float *m, float *v, size_t n, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        float r1 = (float)((int32_t)(s >> 33) - (1 << 30)) / (float)(1 << 30);
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        float r2 = (float)((int32_t)(s >> 33) - (1 << 30)) / (float)(1 << 30);
        p[i] = r1 * 0.5f;
        g[i] = r2 * 0.05f;
        m[i] = r1 * 0.01f;
        v[i] = fabsf(r2) * 0.002f + 1e-6f;
    }
}

typedef struct {
    const char *name;
    const char *path;
    const char *sym;
    const char *mode; // "exact" or "hoisted"
    adamw_fn fn;
} KernelSpec;

int main(int argc, char **argv) {
    const char *out_json = (argc > 1) ? argv[1] : "MEASURED.json";
    KernelSpec specs[] = {
        {"old_rattle_ordered", "/var/tmp/dot-rattle-adamw-register.g6X3zy/ordered.so", "rattle_adamw_fused", "exact", NULL},
        {"c_exact_avx2",       "./build/c_avx2.so",           "adamw_c_exact",          "exact",   NULL},
        {"c_exact_native",     "./build/c_native.so",         "adamw_c_exact",          "exact",   NULL},
        {"c_exact_avx512",     "./build/c_avx512.so",         "adamw_c_exact",          "exact",   NULL},
        {"c_exact_ivybridge",  "./build/c_ivybridge_avx1.so", "adamw_c_exact",          "exact",   NULL},
        {"c_exact_sse2",       "./build/c_sse2.so",           "adamw_c_exact",          "exact",   NULL},
        {"rattle_exact_x2",    "./build/adamw_opt.so",        "rattle_adamw_exact_x2",  "exact",   NULL},
        {"rattle_exact_x4",    "./build/adamw_opt.so",        "rattle_adamw_exact_x4",  "exact",   NULL},
        {"c_hoisted_avx2",     "./build/c_avx2.so",           "adamw_c_hoisted",        "hoisted", NULL},
        {"rattle_hoisted_x2",  "./build/adamw_opt.so",        "rattle_adamw_hoisted_x2","hoisted", NULL},
        {"rattle_hoisted_x4",  "./build/adamw_opt.so",        "rattle_adamw_hoisted_x4","hoisted", NULL},
    };
    const int NK = (int)(sizeof(specs) / sizeof(specs[0]));
    for (int k = 0; k < NK; k++) {
        void *h = dlopen(specs[k].path, RTLD_NOW);
        if (!h) { fprintf(stderr, "dlopen %s failed: %s\n", specs[k].path, dlerror()); return 1; }
        specs[k].fn = (adamw_fn)dlsym(h, specs[k].sym);
        if (!specs[k].fn) { fprintf(stderr, "dlsym %s::%s failed\n", specs[k].path, specs[k].sym); return 1; }
    }

    const float lr = 1e-3f, decay = 0.01f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;

    // 1. Exhaustive 8-step bit-exact parity across 14 sizes (including all odd/tail lengths)
    const size_t parity_ns[] = {1, 7, 8, 15, 16, 17, 31, 32, 33, 64, 256, 4096, 65536, 1048576};
    const int NPN = (int)(sizeof(parity_ns) / sizeof(parity_ns[0]));
    uint32_t hoisted_max_ulp = 0;
    double hoisted_max_abs = 0.0, hoisted_rel_l2 = 0.0;
    int parity_checks_passed = 0;

    for (int ni = 0; ni < NPN; ni++) {
        size_t n = parity_ns[ni];
        size_t bytes = ((n * 4 + 63) / 64) * 64;
        float *p0 = aligned_alloc(64, bytes), *g0 = aligned_alloc(64, bytes);
        float *m0 = aligned_alloc(64, bytes), *v0 = aligned_alloc(64, bytes);
        init_arrays(p0, g0, m0, v0, n, 12345ULL + n);

        float *pr_ex = aligned_alloc(64, bytes), *mr_ex = aligned_alloc(64, bytes), *vr_ex = aligned_alloc(64, bytes);
        float *pr_ho = aligned_alloc(64, bytes), *mr_ho = aligned_alloc(64, bytes), *vr_ho = aligned_alloc(64, bytes);
        memcpy(pr_ex, p0, n*4); memcpy(mr_ex, m0, n*4); memcpy(vr_ex, v0, n*4);
        memcpy(pr_ho, p0, n*4); memcpy(mr_ho, m0, n*4); memcpy(vr_ho, v0, n*4);
        for (int s = 1; s <= 8; s++) {
            float c1 = 1.0f - powf(b1, (float)s), c2 = 1.0f - powf(b2, (float)s);
            if (specs[1].fn(pr_ex, g0, mr_ex, vr_ex, n, lr, decay, b1, b2, c1, c2, eps) != n) return 2;
            if (specs[8].fn(pr_ho, g0, mr_ho, vr_ho, n, lr, decay, b1, b2, c1, c2, eps) != n) return 3;
        }
        if (n == 1048576) {
            double err2 = 0.0, ref2 = 0.0;
            for (size_t i = 0; i < n; i++) {
                uint32_t u = ulp_diff(pr_ex[i], pr_ho[i]);
                if (u > hoisted_max_ulp) hoisted_max_ulp = u;
                double d = fabs((double)pr_ex[i] - (double)pr_ho[i]);
                if (d > hoisted_max_abs) hoisted_max_abs = d;
                err2 += d * d;
                ref2 += (double)pr_ex[i] * (double)pr_ex[i];
            }
            hoisted_rel_l2 = sqrt(err2 / ref2);
        }

        float *p = aligned_alloc(64, bytes), *m = aligned_alloc(64, bytes), *v = aligned_alloc(64, bytes);
        for (int k = 0; k < NK; k++) {
            memcpy(p, p0, n*4); memcpy(m, m0, n*4); memcpy(v, v0, n*4);
            for (int s = 1; s <= 8; s++) {
                float c1 = 1.0f - powf(b1, (float)s), c2 = 1.0f - powf(b2, (float)s);
                if (specs[k].fn(p, g0, m, v, n, lr, decay, b1, b2, c1, c2, eps) != n) {
                    fprintf(stderr, "BAD rc on %s n=%zu\n", specs[k].name, n);
                    return 4;
                }
            }
            float *ref_p = strcmp(specs[k].mode, "exact") == 0 ? pr_ex : pr_ho;
            float *ref_m = strcmp(specs[k].mode, "exact") == 0 ? mr_ex : mr_ho;
            float *ref_v = strcmp(specs[k].mode, "exact") == 0 ? vr_ex : vr_ho;
            if (memcmp(p, ref_p, n*4) != 0 || memcmp(m, ref_m, n*4) != 0 || memcmp(v, ref_v, n*4) != 0) {
                fprintf(stderr, "PARITY MISMATCH on %s n=%zu\n", specs[k].name, n);
                return 5;
            }
            parity_checks_passed++;
        }
        free(p0); free(g0); free(m0); free(v0);
        free(pr_ex); free(mr_ex); free(vr_ex);
        free(pr_ho); free(mr_ho); free(vr_ho);
        free(p); free(m); free(v);
    }

    // 2. Negative guard rejection checks (all 10 invalid cases must return 0 and not mutate buffers)
    int guard_rejections = 0;
    {
        float buf[128];
        for (int i = 0; i < 128; i++) buf[i] = 1.25f;
        float snap[128];
        memcpy(snap, buf, sizeof(buf));
        float *p = buf, *g = buf + 32, *m = buf + 64, *v = buf + 96;
        adamw_fn rfn = specs[7].fn; // rattle_exact_x4
        if (rfn(p, g, m, v, 0, lr, decay, b1, b2, 0.1f, 0.001f, eps) == 0) guard_rejections++;
        if (rfn(p, g, m, v, (1ULL << 30) + 1, lr, decay, b1, b2, 0.1f, 0.001f, eps) == 0) guard_rejections++;
        if (rfn(NULL, g, m, v, 16, lr, decay, b1, b2, 0.1f, 0.001f, eps) == 0) guard_rejections++;
        if (rfn((float*)((uintptr_t)p + 1), g, m, v, 16, lr, decay, b1, b2, 0.1f, 0.001f, eps) == 0) guard_rejections++;
        if (rfn(p, p, m, v, 16, lr, decay, b1, b2, 0.1f, 0.001f, eps) == 0) guard_rejections++;
        if (rfn(p, p + 4, m, v, 16, lr, decay, b1, b2, 0.1f, 0.001f, eps) == 0) guard_rejections++;
        if (rfn(p, g, m, v, 16, -0.001f, decay, b1, b2, 0.1f, 0.001f, eps) == 0) guard_rejections++;
        if (rfn(p, g, m, v, 16, lr, decay, 1.0f, b2, 0.1f, 0.001f, eps) == 0) guard_rejections++;
        if (rfn(p, g, m, v, 16, lr, decay, b1, b2, 0.0f, 0.001f, eps) == 0) guard_rejections++;
        if (rfn(p, g, m, v, 16, lr, decay, b1, b2, 0.1f, 0.001f, 0.0f) == 0) guard_rejections++;
        if (memcmp(buf, snap, sizeof(buf)) != 0 || guard_rejections != 10) {
            fprintf(stderr, "GUARD FAILURE: rejections=%d\n", guard_rejections);
            return 6;
        }
    }

    // 3. Hardware-aware runtime CPUID dispatch check (including simulated Ivy Bridge & SSE2 masks)
    int host_avx512f = __builtin_cpu_supports("avx512f") ? 1 : 0;
    int host_avx2    = __builtin_cpu_supports("avx2") ? 1 : 0;
    int host_avx1    = __builtin_cpu_supports("avx") ? 1 : 0;
    uint64_t tier_host_skylake = select_isa_tier(host_avx512f, 0, host_avx2, host_avx1, 1048576);
    uint64_t tier_sim_zen4     = select_isa_tier(1, 1, 1, 1, 1048576);
    uint64_t tier_sim_ivy      = select_isa_tier(0, 0, 0, 1, 1048576);
    uint64_t tier_sim_sse2     = select_isa_tier(0, 0, 0, 0, 1048576);

    // 4. Exact ptrace retired x86-64 instruction counts across n in {64, 256, 1024, 4096}
    const size_t trace_ns[] = {64, 256, 1024, 4096};
    const int NTN = 4;
    uint64_t ov = measure_overhead_steps();
    uint64_t trace_net[16][4];
    for (int ni = 0; ni < NTN; ni++) {
        size_t n = trace_ns[ni];
        float *p = aligned_alloc(64, n*4), *g = aligned_alloc(64, n*4);
        float *m = aligned_alloc(64, n*4), *v = aligned_alloc(64, n*4);
        init_arrays(p, g, m, v, n, 7777ULL + n);
        for (int k = 0; k < NK; k++) {
            uint64_t raw = count_retired_steps(specs[k].fn, p, g, m, v, n, lr, decay, b1, b2, 0.1f, 0.001f, eps);
            trace_net[k][ni] = (raw > ov) ? (raw - ov) : 0;
        }
        free(p); free(g); free(m); free(v);
    }

    // 5. Interleaved rotated wall-clock benchmarks at n in {4096, 65536, 1048576}
    const size_t bench_ns[] = {4096, 65536, 1048576};
    const int bench_rounds[] = {51, 51, 31};
    const int bench_inner[]  = {8, 2, 1};
    uint64_t b_med[16][3], b_p25[16][3], b_min[16][3];

    for (int bi = 0; bi < 3; bi++) {
        size_t n = bench_ns[bi];
        int rounds = bench_rounds[bi];
        int inner = bench_inner[bi];
        float *p = aligned_alloc(64, n*4), *g = aligned_alloc(64, n*4);
        float *m = aligned_alloc(64, n*4), *v = aligned_alloc(64, n*4);
        init_arrays(p, g, m, v, n, 9999ULL + n);

        uint64_t times[16][64];
        for (int k = 0; k < NK; k++) {
            specs[k].fn(p, g, m, v, n, lr, decay, b1, b2, 0.1f, 0.001f, eps);
        }
        for (int r = 0; r < rounds; r++) {
            for (int j = 0; j < NK; j++) {
                int k = (j + r) % NK;
                uint64_t t0 = now_ns();
                for (int it = 0; it < inner; it++) {
                    specs[k].fn(p, g, m, v, n, lr, decay, b1, b2, 0.1f, 0.001f, eps);
                }
                uint64_t t1 = now_ns();
                times[k][r] = (t1 - t0) / (uint64_t)inner;
            }
        }
        for (int k = 0; k < NK; k++) {
            qsort(times[k], (size_t)rounds, sizeof(uint64_t), cmp_u64);
            b_med[k][bi] = times[k][rounds / 2];
            b_p25[k][bi] = times[k][rounds / 4];
            b_min[k][bi] = times[k][0];
        }
        free(p); free(g); free(m); free(v);
    }

    // Write structured JSON report
    FILE *fp = fopen(out_json, "w");
    if (!fp) { perror("fopen"); return 7; }
    fprintf(fp, "{\n");
    fprintf(fp, "  \"parity_checks_passed\": %d,\n", parity_checks_passed);
    fprintf(fp, "  \"parity_sizes\": 14,\n");
    fprintf(fp, "  \"parity_steps_per_size\": 8,\n");
    fprintf(fp, "  \"negative_guard_rejections\": %d,\n", guard_rejections);
    fprintf(fp, "  \"hoisted_vs_exact_n1M_8steps\": {\"max_ulp\": %u, \"max_abs\": %.9e, \"rel_l2\": %.9e},\n",
            hoisted_max_ulp, hoisted_max_abs, hoisted_rel_l2);
    fprintf(fp, "  \"cpuid\": {\"avx512f\": %d, \"avx2\": %d, \"avx1\": %d, \"tier_host_skylake_dram\": %llu, \"tier_sim_zen4\": %llu, \"tier_sim_ivybridge\": %llu, \"tier_sim_sse2\": %llu},\n",
            host_avx512f, host_avx2, host_avx1,
            (unsigned long long)tier_host_skylake, (unsigned long long)tier_sim_zen4,
            (unsigned long long)tier_sim_ivy, (unsigned long long)tier_sim_sse2);
    fprintf(fp, "  \"ptrace_overhead_steps\": %llu,\n", (unsigned long long)ov);
    fprintf(fp, "  \"kernels\": {\n");
    for (int k = 0; k < NK; k++) {
        double slope_per_8 = (double)(trace_net[k][3] - trace_net[k][2]) / ((4096.0 - 1024.0) / 8.0);
        fprintf(fp, "    \"%s\": {\n", specs[k].name);
        fprintf(fp, "      \"mode\": \"%s\",\n", specs[k].mode);
        fprintf(fp, "      \"ptrace_retired_insns\": {\"64\": %llu, \"256\": %llu, \"1024\": %llu, \"4096\": %llu},\n",
                (unsigned long long)trace_net[k][0], (unsigned long long)trace_net[k][1],
                (unsigned long long)trace_net[k][2], (unsigned long long)trace_net[k][3]);
        fprintf(fp, "      \"measured_retired_insns_per_8_f32\": %.4f,\n", slope_per_8);
        fprintf(fp, "      \"wall_ns\": {\n");
        for (int bi = 0; bi < 3; bi++) {
            double gbs = (28.0 * (double)bench_ns[bi]) / (double)b_med[k][bi];
            fprintf(fp, "        \"%zu\": {\"median_ns\": %llu, \"p25_ns\": %llu, \"min_ns\": %llu, \"eff_gb_s\": %.3f}%s\n",
                    bench_ns[bi],
                    (unsigned long long)b_med[k][bi],
                    (unsigned long long)b_p25[k][bi],
                    (unsigned long long)b_min[k][bi],
                    gbs,
                    (bi < 2) ? "," : "");
        }
        fprintf(fp, "      }\n");
        fprintf(fp, "    }%s\n", (k < NK - 1) ? "," : "");
    }
    fprintf(fp, "  }\n}\n");
    fclose(fp);
    printf("BENCH_AND_TRACE_OK -> %s (parity=%d, guards=%d/10, ov=%llu)\n",
           out_json, parity_checks_passed, guard_rejections, (unsigned long long)ov);
    return 0;
}
