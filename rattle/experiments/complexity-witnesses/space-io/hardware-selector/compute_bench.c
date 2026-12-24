#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

void k1_branchy_f32(const uint8_t *src, size_t n, uint32_t *dst);
void k2_branchless_f32(const uint8_t *src, size_t n, uint32_t *dst);
void k3_avx2_f32(const uint8_t *src, size_t n, uint32_t *dst);
void k4_avx512_f32(const uint8_t *src, size_t n, uint32_t *dst);
void k5_broken_f32(const uint8_t *src, size_t n, uint32_t *dst);

void k1_branchy_bf16(const uint8_t *src, size_t n, uint16_t *dst);
void k2_branchless_bf16(const uint8_t *src, size_t n, uint16_t *dst);
void k3_avx2_bf16(const uint8_t *src, size_t n, uint16_t *dst);
void k4_avx512_bf16(const uint8_t *src, size_t n, uint16_t *dst);
void k5_broken_bf16(const uint8_t *src, size_t n, uint16_t *dst);

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t read_vmhwm_kib(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t val = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) { sscanf(line + 6, "%lu", &val); break; }
    }
    fclose(f);
    return val;
}

static void fill_deterministic(uint8_t *buf, size_t n) {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < n; i++) {
        if (i < 256) {
            buf[i] = (uint8_t)i; // exhaustive 0..255 coverage first
        } else {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            buf[i] = (uint8_t)((s * 2685821657736338717ULL) >> 56);
        }
    }
}

static int verify_f32(const uint8_t *src, size_t n, const uint32_t *dst) {
    for (size_t i = 0; i < n; i++) {
        uint32_t exp_lo = ((src[i] & 0x0Fu) >= 8u) ? 0x3F800000u : 0xBF800000u;
        uint32_t exp_hi = (((src[i] >> 4) & 0x0Fu) >= 8u) ? 0x3F800000u : 0xBF800000u;
        if (dst[2 * i] != exp_lo || dst[2 * i + 1] != exp_hi) return 0;
    }
    return 1;
}

static int verify_bf16(const uint8_t *src, size_t n, const uint16_t *dst) {
    for (size_t i = 0; i < n; i++) {
        uint16_t exp_lo = ((src[i] & 0x0Fu) >= 8u) ? 0x3F80u : 0xBF80u;
        uint16_t exp_hi = (((src[i] >> 4) & 0x0Fu) >= 8u) ? 0x3F80u : 0xBF80u;
        if (dst[2 * i] != exp_lo || dst[2 * i + 1] != exp_hi) return 0;
    }
    return 1;
}

static void dispatch(int fmt, int kid, const uint8_t *src, size_t n, void *dst) {
    if (fmt == 0) { // f32
        if (kid == 1) k1_branchy_f32(src, n, (uint32_t *)dst);
        else if (kid == 2) k2_branchless_f32(src, n, (uint32_t *)dst);
        else if (kid == 3) k3_avx2_f32(src, n, (uint32_t *)dst);
        else if (kid == 4) k4_avx512_f32(src, n, (uint32_t *)dst);
        else k5_broken_f32(src, n, (uint32_t *)dst);
    } else { // bf16
        if (kid == 1) k1_branchy_bf16(src, n, (uint16_t *)dst);
        else if (kid == 2) k2_branchless_bf16(src, n, (uint16_t *)dst);
        else if (kid == 3) k3_avx2_bf16(src, n, (uint16_t *)dst);
        else if (kid == 4) k4_avx512_bf16(src, n, (uint16_t *)dst);
        else k5_broken_bf16(src, n, (uint16_t *)dst);
    }
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <fmt:f32|bf16> <kid:1..5> <n_bytes> <iters> <trace:0|1>\n", argv[0]);
        return 2;
    }
    int fmt = (strcmp(argv[1], "bf16") == 0) ? 1 : 0;
    int kid = atoi(argv[2]);
    size_t n = (size_t)strtoull(argv[3], NULL, 10);
    size_t iters = (size_t)strtoull(argv[4], NULL, 10);
    int trace = atoi(argv[5]);
    size_t out_bytes = n * (fmt == 0 ? 8 : 4);

    uint8_t *src = NULL;
    void *dst = NULL;
    if (posix_memalign((void **)&src, 64, n) != 0 ||
        posix_memalign(&dst, 64, out_bytes) != 0) {
        perror("posix_memalign"); return 3;
    }
    fill_deterministic(src, n);
    memset(dst, 0xAA, out_bytes);

    if (trace) {
        // Warm once outside trace, then bracket ONE exact execution with SIGSTOP
        dispatch(fmt, kid, src, n, dst);
        raise(SIGSTOP);
        dispatch(fmt, kid, src, n, dst);
        raise(SIGSTOP);
        int exact = (fmt == 0) ? verify_f32(src, n, (const uint32_t *)dst)
                               : verify_bf16(src, n, (const uint16_t *)dst);
        fprintf(stderr, "TRACE_EXACT=%d\n", exact);
        free(src); free(dst);
        return 0;
    }

    // Warmup
    dispatch(fmt, kid, src, n, dst);
    int exact = (fmt == 0) ? verify_f32(src, n, (const uint32_t *)dst)
                           : verify_bf16(src, n, (const uint16_t *)dst);

    // Timed iterations
    uint64_t t0 = now_ns();
    for (size_t it = 0; it < iters; it++) {
        dispatch(fmt, kid, src, n, dst);
        asm volatile("" : : "r"(dst) : "memory");
    }
    uint64_t t1 = now_ns();
    uint64_t total_us = (t1 - t0) / 1000;
    uint64_t vmhwm_kib = read_vmhwm_kib();

    printf("{\"fmt\":\"%s\",\"kid\":%d,\"n_bytes\":%zu,\"out_bytes\":%zu,\"iters\":%zu,"
           "\"elapsed_us\":%lu,\"vmhwm_kib\":%lu,\"exact\":%d}\n",
           argv[1], kid, n, out_bytes, iters, total_us, vmhwm_kib, exact);
    free(src); free(dst);
    return 0;
}
