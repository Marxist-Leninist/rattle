
#define _GNU_SOURCE
#include <dlfcn.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/wait.h>
#include <unistd.h>

typedef uint64_t (*fn_adamw_t)(float*, const float*, float*, float*, uint64_t, float, float, float, float, float, float, float);
typedef uint64_t (*fn_lion_t)(float*, const float*, float*, uint64_t, float, float, float, float);
typedef uint64_t (*fn_q8_t)(float*, const float*, int8_t*, uint8_t*, float*, float*, uint64_t, float, float, float, float, float, float, float);
typedef uint64_t (*fn_fac_t)(float*, const float*, float*, float*, uint64_t, uint64_t, float, float, float, float, float);

static uint64_t fnv64(const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t*)buf;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s <so_path> <kind>\n", argv[0]); return 2; }
    const char *so_path = argv[1];
    const char *kind = argv[2];
    int pfd[2];
    if (pipe(pfd) != 0) return 3;

    pid_t pid = fork();
    if (pid == 0) {
        close(pfd[0]);
        if (ptrace(PTRACE_TRACEME, 0, NULL, NULL) != 0) _exit(10);
        void *h = dlopen(so_path, RTLD_NOW);
        if (!h) _exit(11);
        const uint64_t R = 16, C = 16, N = 256;
        float w[256], g[256], m[256], v[256], sm[1], sv[1], rv[16], cv[16];
        int8_t mq[256]; uint8_t vq[256];
        for (size_t i = 0; i < 256; i++) {
            w[i] = 0.01f * (float)((int)i - 128);
            g[i] = 0.005f * (float)((int)((i * 37) % 251) - 125);
            m[i] = 0.001f * (float)((int)((i * 13) % 101) - 50);
            v[i] = 0.001f + 0.0001f * (float)(i % 50);
            mq[i] = (int8_t)((int)(i % 100) - 50);
            vq[i] = (uint8_t)(10 + (i % 150));
        }
        sm[0] = 0.05f; sv[0] = 0.05f;
        for (size_t i = 0; i < 16; i++) { rv[i] = 0.02f + 0.001f * i; cv[i] = 0.03f + 0.001f * i; }

        uint64_t rc = 0;
        if (strcmp(kind, "adamw_fp32") == 0) {
            fn_adamw_t fn = (fn_adamw_t)dlsym(h, "rattle_adamw_fp32_step");
            if (!fn) _exit(12);
            raise(SIGSTOP);
            rc = fn(w, g, m, v, N, 3e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 10.0f, 31.622776f);
            raise(SIGSTOP);
        } else if (strcmp(kind, "lion_fp32") == 0) {
            fn_lion_t fn = (fn_lion_t)dlsym(h, "rattle_lion_fp32_step");
            if (!fn) _exit(12);
            raise(SIGSTOP);
            rc = fn(w, g, m, N, 1.5e-3f, 0.9f, 0.99f, 0.05f);
            raise(SIGSTOP);
        } else if (strcmp(kind, "adamw_q8") == 0) {
            fn_q8_t fn = (fn_q8_t)dlsym(h, "rattle_adamw_q8_step");
            if (!fn) _exit(12);
            raise(SIGSTOP);
            rc = fn(w, g, mq, vq, sm, sv, N, 3e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 10.0f, 31.622776f);
            raise(SIGSTOP);
        } else if (strcmp(kind, "factored_nomom") == 0) {
            fn_fac_t fn = (fn_fac_t)dlsym(h, "rattle_factored_nomom_2d_step");
            if (!fn) _exit(12);
            raise(SIGSTOP);
            rc = fn(w, g, rv, cv, R, C, 3e-3f, 0.999f, 1e-8f, 0.01f, 31.622776f);
            raise(SIGSTOP);
        } else {
            _exit(13);
        }
        uint64_t digest = fnv64(w, sizeof(w)) ^ rc;
        if (write(pfd[1], &digest, sizeof(digest)) != sizeof(digest)) _exit(14);
        close(pfd[1]);
        _exit(rc == N ? 0 : 15);
    }

    close(pfd[1]);
    int st = 0;
    if (waitpid(pid, &st, 0) < 0 || !WIFSTOPPED(st) || WSTOPSIG(st) != SIGSTOP) return 20;
    uint64_t insns = 0;
    while (1) {
        if (ptrace(PTRACE_SINGLESTEP, pid, 0, 0) != 0) return 21;
        if (waitpid(pid, &st, 0) < 0) return 22;
        if (WIFEXITED(st)) return 23;
        if (WIFSTOPPED(st)) {
            int sig = WSTOPSIG(st);
            if (sig == SIGTRAP) { insns++; continue; }
            if (sig == SIGSTOP) { break; }
            return 24;
        }
    }
    ptrace(PTRACE_CONT, pid, 0, 0);
    waitpid(pid, &st, 0);
    uint64_t digest = 0;
    if (read(pfd[0], &digest, sizeof(digest)) != sizeof(digest)) return 25;
    close(pfd[0]);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return 26;
    printf("{\"kind\":\"%s\",\"elements\":256,\"instructions\":%llu,\"out_sha256\":\"%016llx\"}\n",
           kind, (unsigned long long)insns, (unsigned long long)digest);
    return 0;
}
