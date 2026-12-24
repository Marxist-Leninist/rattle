#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <time.h>
#include <sys/ptrace.h>
#include <sys/wait.h>
#include <unistd.h>

typedef int64_t (*mul_fn)(const uint64_t*, size_t, uint64_t*, size_t, uint64_t);

static uint64_t count_steps(mul_fn fn, const uint64_t *a, uint64_t *o, uint64_t rows) {
    size_t n = rows * 6;
    if (fn(a, n, o, n, rows) != 0) exit(3); // warm up PLT/TLS
    pid_t pid = fork();
    if (pid == 0) {
        ptrace(PTRACE_TRACEME, 0, NULL, NULL);
        raise(SIGSTOP);
        int64_t rc = fn(a, n, o, n, rows);
        raise(SIGTRAP);
        _exit(rc == 0 ? 0 : 9);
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

static uint64_t overhead_steps(void) {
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

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
    return (x > y) - (x < y);
}

int main(void) {
    void *hf = dlopen("./mul_fast.so", RTLD_NOW);
    void *ho = dlopen("./mul_old.so", RTLD_NOW);
    void *hc = dlopen("./c.so", RTLD_NOW);
    mul_fn ff = (mul_fn)dlsym(hf, "sg_mul3");
    mul_fn fo = (mul_fn)dlsym(ho, "sg_mul3");
    mul_fn fc = (mul_fn)dlsym(hc, "sg_mul3");

    const uint64_t max_rows = 100000;
    uint64_t *a = malloc(max_rows * 6 * 8);
    uint64_t *of = calloc(max_rows * 6, 8);
    uint64_t *oo = calloc(max_rows * 6, 8);
    uint64_t *oc = calloc(max_rows * 6, 8);
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < max_rows * 6; i++) {
        seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27;
        a[i] = (seed * 2685821657736338717ULL) & 0xFFFFFFFFULL;
    }

    uint64_t ovh = overhead_steps();
    uint64_t sizes[] = {1, 2, 4, 8, 16, 32};
    printf("=== EXACT PTRACE RETIRED X86-64 INSTRUCTIONS (overhead=%lu subtracted) ===\n", ovh);
    for (int s = 0; s < 6; s++) {
        uint64_t r = sizes[s];
        uint64_t sf = count_steps(ff, a, of, r) - ovh;
        uint64_t sc = count_steps(fc, a, oc, r) - ovh;
        uint64_t so = count_steps(fo, a, oo, r) - ovh;
        if (memcmp(of, oc, r * 6 * 8) != 0 || memcmp(of, oo, r * 6 * 8) != 0) return 5;
        printf("rows=%2lu: Rattle_fast=%4lu  C_-O3=%4lu  Old_Rattle=%4lu | vs_C=%.3fx (%+.2f%%)  vs_Old=%.3fx (%+.2f%%)\n",
            r, sf, sc, so,
            (double)sc / (double)sf, (1.0 - (double)sf / (double)sc) * 100.0,
            (double)so / (double)sf, (1.0 - (double)sf / (double)so) * 100.0);
    }

    printf("=== PURE NATIVE C CALL WALL-CLOCK BENCHMARK (ZERO PYTHON OVERHEAD, 31 ROUNDS) ===\n");
    uint64_t bsizes[] = {1, 32, 1024, 100000};
    int breps[] = {200000, 10000, 500, 5};
    for (int s = 0; s < 4; s++) {
        uint64_t r = bsizes[s];
        int inner = breps[s];
        uint64_t tf[31], tc[31], to[31];
        for (int rep = 0; rep < 31; rep++) {
            uint64_t t0;
            if (rep % 2 == 0) {
                t0 = now_ns(); for (int k = 0; k < inner; k++) ff(a, r*6, of, r*6, r); tf[rep] = now_ns() - t0;
                t0 = now_ns(); for (int k = 0; k < inner; k++) fc(a, r*6, oc, r*6, r); tc[rep] = now_ns() - t0;
                t0 = now_ns(); for (int k = 0; k < inner; k++) fo(a, r*6, oo, r*6, r); to[rep] = now_ns() - t0;
            } else {
                t0 = now_ns(); for (int k = 0; k < inner; k++) fo(a, r*6, oo, r*6, r); to[rep] = now_ns() - t0;
                t0 = now_ns(); for (int k = 0; k < inner; k++) fc(a, r*6, oc, r*6, r); tc[rep] = now_ns() - t0;
                t0 = now_ns(); for (int k = 0; k < inner; k++) ff(a, r*6, of, r*6, r); tf[rep] = now_ns() - t0;
            }
        }
        qsort(tf, 31, 8, cmp_u64); qsort(tc, 31, 8, cmp_u64); qsort(to, 31, 8, cmp_u64);
        double mf = (double)tf[15] / inner, mc = (double)tc[15] / inner, mo = (double)to[15] / inner;
        printf("rows=%6lu: Rattle_fast=%9.1f ns  C_-O3=%9.1f ns  Old_Rattle=%9.1f ns | vs_C=%.3fx (%+.2f%%)  vs_Old=%.3fx (%+.2f%%)\n",
            r, mf, mc, mo, mc/mf, (1.0 - mf/mc)*100.0, mo/mf, (1.0 - mf/mo)*100.0);
    }
    return 0;
}
