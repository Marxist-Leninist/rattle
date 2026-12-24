#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <sys/ptrace.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

typedef int64_t (*rattle_fn)(const int64_t*, size_t, const int64_t*, size_t, uint64_t, uint64_t, int64_t*, size_t);
typedef int (*c_fn)(const int64_t*, const int64_t*, int64_t, int64_t, int64_t*);

static uint64_t run_and_count(const char *so_path, const char *sym, int is_rattle,
                              const int64_t *x, const int64_t *y, uint64_t b, uint64_t t, int64_t *out) {
    void *h = dlopen(so_path, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen %s: %s\n", so_path, dlerror()); exit(2); }
    void *fn = dlsym(h, sym);
    if (!fn) { fprintf(stderr, "dlsym %s: %s\n", sym, dlerror()); exit(2); }

    // Warm up once outside ptrace so dynamic linker / PLT / TLS init is already done!
    if (is_rattle) {
        if (((rattle_fn)fn)(x, b*t, y, b*t, b, t, out, 4*b*t) != 0) exit(3);
    } else {
        if (((c_fn)fn)(x, y, (int64_t)b, (int64_t)t, out) != 0) exit(3);
    }

    pid_t pid = fork();
    if (pid == 0) {
        ptrace(PTRACE_TRACEME, 0, NULL, NULL);
        raise(SIGSTOP); // Start counting immediately after this stop
        int64_t rc;
        if (is_rattle) {
            rc = ((rattle_fn)fn)(x, b*t, y, b*t, b, t, out, 4*b*t);
        } else {
            rc = ((c_fn)fn)(x, y, (int64_t)b, (int64_t)t, out);
        }
        raise(SIGTRAP); // Stop counting here
        _exit(rc == 0 ? 0 : 9);
    }
    int status = 0;
    waitpid(pid, &status, 0); // initial SIGSTOP
    uint64_t steps = 0;
    while (1) {
        if (ptrace(PTRACE_SINGLESTEP, pid, NULL, NULL) != 0) break;
        if (waitpid(pid, &status, 0) < 0) break;
        if (WIFEXITED(status) || WIFSIGNALED(status)) break;
        if (WIFSTOPPED(status)) {
            int sig = WSTOPSIG(status);
            if (sig == SIGTRAP) {
                // Distinguish PTRACE_SINGLESTEP trap vs child's explicit raise(SIGTRAP)
                siginfo_t si;
                if (ptrace(PTRACE_GETSIGINFO, pid, NULL, &si) == 0 && si.si_code == SI_TKILL) {
                    ptrace(PTRACE_CONT, pid, NULL, NULL);
                    waitpid(pid, &status, 0);
                    break;
                }
                steps++;
            } else {
                // Deliver non-trap signal if any
                ptrace(PTRACE_CONT, pid, NULL, (void*)(long)sig);
            }
        }
    }
    dlclose(h);
    return steps;
}

static uint64_t measure_overhead(void) {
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

int main(int argc, char **argv) {
    const char *xf = argv[1], *yf = argv[2];
    uint64_t b = strtoull(argv[3], NULL, 10), t = strtoull(argv[4], NULL, 10);
    size_t n = b * t;
    int64_t *x = malloc(n * 8), *y = malloc(n * 8);
    int64_t *o1 = calloc(4 * n, 8), *o2 = calloc(4 * n, 8), *o3 = calloc(4 * n, 8);
    FILE *fx = fopen(xf, "rb"), *fy = fopen(yf, "rb");
    if (fread(x, 8, n, fx) != n || fread(y, 8, n, fy) != n) return 4;
    fclose(fx); fclose(fy);

    uint64_t ovh = measure_overhead();
    uint64_t s_v5  = run_and_count("./suffix.so", "sg_suffix", 1, x, y, b, t, o1) - ovh;
    uint64_t s_c   = run_and_count("./c-lookup.so", "suffix", 0, x, y, b, t, o2) - ovh;
    uint64_t s_old = run_and_count("/mnt/geth-vol1/dot-arch-suffix-packed.IMMkJr/suffix.so", "sg_suffix", 1, x, y, b, t, o3) - ovh;

    if (memcmp(o1, o2, 4 * n * 8) != 0 || memcmp(o1, o3, 4 * n * 8) != 0) {
        fprintf(stderr, "OUTPUT MISMATCH!\n"); return 5;
    }
    printf("{\"batch\":\"%s\",\"b\":%lu,\"t\":%lu,\"overhead\":%lu,\"rattle_v5_insns\":%lu,\"c_o3_insns\":%lu,\"old_packed_rattle_insns\":%lu,\"v5_vs_c_ratio\":%.4f,\"v5_vs_old_ratio\":%.4f,\"saved_vs_c_pct\":%.2f,\"saved_vs_old_pct\":%.2f}\n",
        xf, b, t, ovh, s_v5, s_c, s_old,
        (double)s_c / (double)s_v5,
        (double)s_old / (double)s_v5,
        (1.0 - (double)s_v5 / (double)s_c) * 100.0,
        (1.0 - (double)s_v5 / (double)s_old) * 100.0);
    return 0;
}
