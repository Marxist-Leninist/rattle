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
#include <unistd.h>

typedef int64_t (*r_fwd_fn)(const float*, size_t, const float*, size_t, float*, size_t, float*, size_t, uint64_t, uint64_t, float);
typedef int64_t (*r_bwd_fn)(const float*, size_t, const float*, size_t, const float*, size_t, const float*, size_t, float*, size_t, float*, size_t, uint64_t, uint64_t);
typedef int64_t (*c_fwd_fn)(const float*, const float*, float*, float*, uint64_t, uint64_t, float);
typedef int64_t (*c_bwd_fn)(const float*, const float*, const float*, const float*, float*, float*, uint64_t, uint64_t);
typedef int64_t (*r_qk_fwd_fn)(const float*, size_t, const float*, size_t, const float*, size_t, float*, size_t, float*, size_t, uint64_t, uint64_t, uint64_t, float);
typedef int64_t (*r_qk_bwd_fn)(const float*, size_t, const float*, size_t, const float*, size_t, const float*, size_t, const float*, size_t, float*, size_t, uint64_t, uint64_t, uint64_t, float);
typedef int64_t (*c_qk_fwd_fn)(const float*, const float*, const float*, float*, float*, uint64_t, uint64_t, uint64_t, float);
typedef int64_t (*c_qk_bwd_fn)(const float*, const float*, const float*, const float*, const float*, float*, uint64_t, uint64_t, uint64_t, float);

static uint64_t run_trace(void (*body)(void*), void *ctx) {
    body(ctx); // warm PLT/TLS
    pid_t pid = fork();
    if (pid == 0) {
        ptrace(PTRACE_TRACEME, 0, NULL, NULL);
        raise(SIGSTOP);
        body(ctx);
        raise(SIGTRAP);
        _exit(0);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    uint64_t steps = 0;
    while (1) {
        if (ptrace(PTRACE_SINGLESTEP, pid, NULL, NULL) != 0) break;
        if (waitpid(pid, &st, 0) < 0) break;
        if (WIFEXITED(st) || WIFSIGNALED(st)) break;
        if (WIFSTOPPED(st) && WSTOPSIG(st) == SIGTRAP) {
            siginfo_t si;
            if (ptrace(PTRACE_GETSIGINFO, pid, NULL, &si) == 0 && si.si_code == SI_TKILL) {
                ptrace(PTRACE_CONT, pid, NULL, NULL);
                waitpid(pid, &st, 0);
                break;
            }
            steps++;
        }
    }
    return steps;
}

static void noop_body(void *ctx) { (void)ctx; }

typedef struct {
    r_fwd_fn rf; r_bwd_fn rb;
    c_fwd_fn cf; c_bwd_fn cb;
    r_qk_fwd_fn rqkf; r_qk_bwd_fn rqkb;
    c_qk_fwd_fn cqkf; c_qk_bwd_fn cqkb;
    float *x, *g, *y, *inv, *dy, *dx, *dg, *ct, *st;
    uint64_t rows, d, bh, t, hd;
    float scale;
} Ctx;

static void r_rms_fb(void *p){ Ctx *c=p; size_t n=c->rows*c->d; c->rf(c->x,n,c->g,c->d,c->y,n,c->inv,c->rows,c->rows,c->d,1e-6f); c->rb(c->x,n,c->g,c->d,c->inv,c->rows,c->dy,n,c->dx,n,c->dg,c->d,c->rows,c->d); }
static void c_rms_fb(void *p){ Ctx *c=p; c->cf(c->x,c->g,c->y,c->inv,c->rows,c->d,1e-6f); c->cb(c->x,c->g,c->inv,c->dy,c->dx,c->dg,c->rows,c->d); }
static void r_qk_fb(void *p){ Ctx *c=p; size_t n=c->bh*c->t*c->hd, m=c->bh*c->t, cs=c->t*(c->hd/2); c->rqkf(c->x,n,c->ct,cs,c->st,cs,c->y,n,c->inv,m,c->bh,c->t,c->hd,c->scale); c->rqkb(c->x,n,c->ct,cs,c->st,cs,c->inv,m,c->dy,n,c->dx,n,c->bh,c->t,c->hd,c->scale); }
static void c_qk_fb(void *p){ Ctx *c=p; c->cqkf(c->x,c->ct,c->st,c->y,c->inv,c->bh,c->t,c->hd,c->scale); c->cqkb(c->x,c->ct,c->st,c->inv,c->dy,c->dx,c->bh,c->t,c->hd,c->scale); }

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    void *hr = dlopen(argv[1], RTLD_NOW);
    void *hc0 = dlopen(argv[2], RTLD_NOW);
    void *hcn = dlopen(argv[3], RTLD_NOW);
    void *hcf = dlopen(argv[4], RTLD_NOW);
    if (!hr || !hc0 || !hcn || !hcf) return 3;

    uint64_t overhead = run_trace(noop_body, NULL);
    Ctx c;
    memset(&c, 0, sizeof(c));
    size_t maxn = 16 * 1024;
    c.x = calloc(maxn, 4); c.g = calloc(4096, 4); c.y = calloc(maxn, 4);
    c.inv = calloc(1024, 4); c.dy = calloc(maxn, 4); c.dx = calloc(maxn, 4); c.dg = calloc(4096, 4);
    c.ct = calloc(1024, 4); c.st = calloc(1024, 4);
    for (size_t i = 0; i < maxn; i++) { c.x[i] = (float)((int)(i % 19) - 9) * 0.13f; c.dy[i] = (float)((int)(i % 13) - 6) * 0.09f; }
    for (size_t i = 0; i < 4096; i++) c.g[i] = 1.0f + (float)(i % 7) * 0.05f;
    for (size_t i = 0; i < 1024; i++) { c.ct[i] = cosf((float)i * 0.01f); c.st[i] = sinf((float)i * 0.01f); }

    // 1. RMSNorm [4, 256]
    c.rows = 4; c.d = 256;
    c.rf = dlsym(hr, "rattle_rmsnorm_fwd"); c.rb = dlsym(hr, "rattle_rmsnorm_bwd");
    uint64_t r_rms = run_trace(r_rms_fb, &c) - overhead;
    c.cf = dlsym(hc0, "c_rmsnorm_fwd"); c.cb = dlsym(hc0, "c_rmsnorm_bwd");
    uint64_t c0_rms = run_trace(c_rms_fb, &c) - overhead;
    c.cf = dlsym(hcn, "c_rmsnorm_fwd"); c.cb = dlsym(hcn, "c_rmsnorm_bwd");
    uint64_t cn_rms = run_trace(c_rms_fb, &c) - overhead;
    c.cf = dlsym(hcf, "c_rmsnorm_fwd"); c.cb = dlsym(hcf, "c_rmsnorm_bwd");
    uint64_t cf_rms = run_trace(c_rms_fb, &c) - overhead;

    // 2. ReLU^2 -> RMSNorm [4, 256]
    c.rf = dlsym(hr, "rattle_relu2_rmsnorm_fwd"); c.rb = dlsym(hr, "rattle_relu2_rmsnorm_bwd");
    uint64_t r_rel = run_trace(r_rms_fb, &c) - overhead;
    c.cf = dlsym(hc0, "c_relu2_rmsnorm_fwd"); c.cb = dlsym(hc0, "c_relu2_rmsnorm_bwd");
    uint64_t c0_rel = run_trace(c_rms_fb, &c) - overhead;
    c.cf = dlsym(hcn, "c_relu2_rmsnorm_fwd"); c.cb = dlsym(hcn, "c_relu2_rmsnorm_bwd");
    uint64_t cn_rel = run_trace(c_rms_fb, &c) - overhead;
    c.cf = dlsym(hcf, "c_relu2_rmsnorm_fwd"); c.cb = dlsym(hcf, "c_relu2_rmsnorm_bwd");
    uint64_t cf_rel = run_trace(c_rms_fb, &c) - overhead;

    // 3. QK-Norm + RoPE [2, 8, 128]
    c.bh = 2; c.t = 8; c.hd = 128; c.scale = sqrtf(128.0f);
    c.rqkf = dlsym(hr, "rattle_qknorm_rope_fwd"); c.rqkb = dlsym(hr, "rattle_qknorm_rope_bwd");
    uint64_t r_qk = run_trace(r_qk_fb, &c) - overhead;
    c.cqkf = dlsym(hc0, "c_qknorm_rope_fwd"); c.cqkb = dlsym(hc0, "c_qknorm_rope_bwd");
    uint64_t c0_qk = run_trace(c_qk_fb, &c) - overhead;
    c.cqkf = dlsym(hcn, "c_qknorm_rope_fwd"); c.cqkb = dlsym(hcn, "c_qknorm_rope_bwd");
    uint64_t cn_qk = run_trace(c_qk_fb, &c) - overhead;
    c.cqkf = dlsym(hcf, "c_qknorm_rope_fwd"); c.cqkb = dlsym(hcf, "c_qknorm_rope_bwd");
    uint64_t cf_qk = run_trace(c_qk_fb, &c) - overhead;

    printf("overhead=%lu rms=%lu,%lu,%lu,%lu rel=%lu,%lu,%lu,%lu qk=%lu,%lu,%lu,%lu\n",
           overhead, r_rms, c0_rms, cn_rms, cf_rms, r_rel, c0_rel, cn_rel, cf_rel, r_qk, c0_qk, cn_qk, cf_qk);
    return 0;
}
