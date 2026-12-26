/* exhaustive.c - compares the library built by the pipeline with this CPU's F16C instructions, bit for bit.
 *
 *   build:  gcc -O2 -mf16c -o exhaustive exhaustive.c -ldl
 *   run:    ./exhaustive ./f16conv.so exhaustive.json
 *
 * The library is the file given on the command line, loaded with dlopen (no twin, no re-implementation).
 * Oracle: VCVTPH2PS (_mm_cvtph_ps) and VCVTPS2PH (_mm_cvtps_ph, round to nearest even, exceptions masked).
 *   f16_widen      all 65,536 binary16 patterns
 *   f16_narrow     all 4,294,967,296 binary32 patterns
 *   f16_roundtrip  all 65,536 binary16 patterns
 * Every bit of the 64-bit return value is compared, NaN patterns included.
 * A difference is counted in one class: nan_payload, sign, rounding, subnormal, other.
 * The JSON also carries the SHA-256 of the file that the loaded code is mapped from.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint64_t (*fn_t)(uint64_t);

/* ---------------------------------------------------------------- SHA-256 of a file */
static const uint32_t K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2 };
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha_block(uint32_t h[8], const uint8_t *p) {
    uint32_t w[64], a[8];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4*i] << 24 | (uint32_t)p[4*i+1] << 16 | (uint32_t)p[4*i+2] << 8 | p[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR(w[i-15], 7) ^ ROR(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = ROR(w[i-2], 17) ^ ROR(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    memcpy(a, h, sizeof a);
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROR(a[4], 6) ^ ROR(a[4], 11) ^ ROR(a[4], 25), ch = (a[4] & a[5]) ^ (~a[4] & a[6]);
        uint32_t t1 = a[7] + S1 + ch + K[i] + w[i];
        uint32_t S0 = ROR(a[0], 2) ^ ROR(a[0], 13) ^ ROR(a[0], 22), mj = (a[0] & a[1]) ^ (a[0] & a[2]) ^ (a[1] & a[2]);
        uint32_t t2 = S0 + mj;
        a[7] = a[6]; a[6] = a[5]; a[5] = a[4]; a[4] = a[3] + t1; a[3] = a[2]; a[2] = a[1]; a[1] = a[0]; a[0] = t1 + t2;
    }
    for (int i = 0; i < 8; i++) h[i] += a[i];
}
static int sha256_file(const char *path, char hex[65], uint64_t *bytes) {
    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    uint8_t buf[64]; uint64_t total = 0; size_t n;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    while ((n = fread(buf, 1, 64, f)) == 64) { sha_block(h, buf); total += 64; }
    total += n; fclose(f);
    buf[n++] = 0x80;
    if (n > 56) { memset(buf + n, 0, 64 - n); sha_block(h, buf); n = 0; }
    memset(buf + n, 0, 56 - n);
    uint64_t bits = total * 8;
    for (int i = 0; i < 8; i++) buf[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
    sha_block(h, buf);
    for (int i = 0; i < 8; i++) sprintf(hex + 8 * i, "%08x", h[i]);
    *bytes = total;
    return 0;
}

/* ---------------------------------------------------------------- the hardware oracle */
static inline uint32_t hw_widen(uint16_t h) {
    return (uint32_t)_mm_cvtsi128_si32(_mm_castps_si128(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))));
}
static inline uint16_t hw_narrow(uint32_t b) {
    __m128 f = _mm_castsi128_ps(_mm_cvtsi32_si128((int)b));
    return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

/* ---------------------------------------------------------------- bookkeeping */
enum { C_NAN, C_SIGN, C_ROUNDING, C_SUBNORMAL, C_OTHER, NCLASS };
static const char *class_name[NCLASS] = {"nan_payload", "sign", "rounding", "subnormal", "other"};
typedef struct { uint64_t compared, mismatches, by_class[NCLASS]; int nfirst; uint64_t first[10][3]; } tally_t;

static void differ(tally_t *t, int cls, uint64_t in, uint64_t lib, uint64_t hw) {
    t->mismatches++; t->by_class[cls]++;
    if (t->nfirst < 10) { t->first[t->nfirst][0] = in; t->first[t->nfirst][1] = lib; t->first[t->nfirst][2] = hw; t->nfirst++; }
}
static int class16(uint32_t h, uint64_t lib, uint64_t hw, uint64_t signbit) {   /* input is a binary16 pattern */
    uint32_t e = (h >> 10) & 31, f = h & 1023;
    if (e == 31 && f != 0) return C_NAN;
    if ((lib ^ hw) & signbit) return C_SIGN;
    if (e == 0) return C_SUBNORMAL;
    if (e < 31) return C_ROUNDING;
    return C_OTHER;
}
static int class32(uint32_t b, uint64_t lib, uint64_t hw) {                     /* input is a binary32 pattern */
    uint32_t e = (b >> 23) & 255, f = b & 0x7FFFFF;
    if (e == 255 && f != 0) return C_NAN;
    if ((lib ^ hw) & 0x8000) return C_SIGN;
    if (e <= 112) return C_SUBNORMAL;      /* the result is subnormal or zero */
    if (e <= 142) return C_ROUNDING;       /* the result is a rounded normal number */
    return C_OTHER;                        /* overflow, infinity */
}
static void put_tally(FILE *o, const char *name, const tally_t *t, const char *extra) {
    fprintf(o, "  \"%s\": {\n    \"compared\": %llu,\n    \"mismatches\": %llu,\n    \"mismatches_by_class\": {",
            name, (unsigned long long)t->compared, (unsigned long long)t->mismatches);
    for (int c = 0; c < NCLASS; c++) fprintf(o, "%s\"%s\": %llu", c ? ", " : "", class_name[c], (unsigned long long)t->by_class[c]);
    fprintf(o, "},\n    \"first_mismatches\": [");
    for (int i = 0; i < t->nfirst; i++)
        fprintf(o, "%s{\"input\": \"0x%llx\", \"library\": \"0x%llx\", \"hardware\": \"0x%llx\"}", i ? ", " : "",
                (unsigned long long)t->first[i][0], (unsigned long long)t->first[i][1], (unsigned long long)t->first[i][2]);
    fprintf(o, "]%s\n  }", extra);
}
static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rng(void) {   /* xorshift64* */
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    return rng_state * 0x2545F4914F6CDD1Dull;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s LIBRARY.so OUT.json\n", argv[0]); return 2; }
    _mm_setcsr(0x1F80);                       /* default MXCSR: exceptions masked, nearest even, no DAZ, no FTZ */
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    fn_t widen = (fn_t)dlsym(lib, "f16_widen"), narrow = (fn_t)dlsym(lib, "f16_narrow"), roundtrip = (fn_t)dlsym(lib, "f16_roundtrip");
    if (!widen || !narrow || !roundtrip) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 2; }
    Dl_info info; char real[4096], hex[65]; uint64_t bytes = 0;
    if (!dladdr((void *)narrow, &info) || !realpath(info.dli_fname, real) || sha256_file(real, hex, &bytes)) {
        fprintf(stderr, "cannot hash the loaded library\n"); return 2; }
    const char *base = strrchr(real, '/'); base = base ? base + 1 : real;
    fprintf(stderr, "loaded %s (%llu bytes) sha256 %s\n", base, (unsigned long long)bytes, hex);

    static tally_t tw, tn, tr, th;
    double t0 = now();

    /* f16_widen: every binary16 pattern */
    for (uint32_t h = 0; h < 65536; h++) {
        uint64_t got = widen(h), want = hw_widen((uint16_t)h);
        tw.compared++;
        if (got != want) differ(&tw, class16(h, got, want, 0x80000000ull), h, got, want);
    }
    /* f16_roundtrip: every binary16 pattern, against the two instructions in sequence */
    uint64_t rt_not_nan = 0, rt_nan = 0, rt_not_identity = 0;
    for (uint32_t h = 0; h < 65536; h++) {
        uint64_t got = roundtrip(h), want = hw_narrow(hw_widen((uint16_t)h));
        tr.compared++;
        if (got != want) differ(&tr, class16(h, got, want, 0x8000), h, got, want);
        if ((h & 0x7FFF) <= 0x7C00) { rt_not_nan++; if (got != h) rt_not_identity++; } else rt_nan++;
    }
    fprintf(stderr, "widen %llu mismatches, roundtrip %llu mismatches\n", (unsigned long long)tw.mismatches, (unsigned long long)tr.mismatches);

    /* f16_narrow: every binary32 pattern */
    uint64_t cases[6] = {0, 0, 0, 0, 0, 0};   /* infinity, nan, too big, normal, subnormal result, too small */
    double t1 = now();
    for (uint64_t b = 0; b < 4294967296ull; b++) {
        uint64_t got = narrow(b), want = hw_narrow((uint32_t)b);
        uint32_t e = ((uint32_t)b >> 23) & 255, f = (uint32_t)b & 0x7FFFFF;
        cases[e == 255 ? (f == 0 ? 0 : 1) : e >= 143 ? 2 : e >= 113 ? 3 : e >= 102 ? 4 : 5]++;
        tn.compared++;
        if (got != want) differ(&tn, class32((uint32_t)b, got, want), b, got, want);
        if ((b & 0x0FFFFFFF) == 0x0FFFFFFF)
            fprintf(stderr, "narrow %llu / 4294967296 done, %llu mismatches, %.0f s\n", (unsigned long long)(b + 1), (unsigned long long)tn.mismatches, now() - t1);
    }
    double narrow_seconds = now() - t1;

    /* extra: arguments with bits above the pattern (the exports reduce their argument) */
    for (int i = 0; i < 3000000; i++) {
        uint64_t x = rng(), got, want;
        switch (i % 3) {
        case 0: got = widen(x); want = hw_widen((uint16_t)x); if (got != want) differ(&th, C_OTHER, x, got, want); break;
        case 1: got = narrow(x); want = hw_narrow((uint32_t)x); if (got != want) differ(&th, C_OTHER, x, got, want); break;
        default: got = roundtrip(x); want = hw_narrow(hw_widen((uint16_t)x)); if (got != want) differ(&th, C_OTHER, x, got, want); break;
        }
        th.compared++;
    }

    FILE *o = fopen(argv[2], "w");
    if (!o) { perror(argv[2]); return 2; }
    char extra[512];
    fprintf(o, "{\n  \"library\": {\"file\": \"%s\", \"bytes\": %llu, \"sha256\": \"%s\", \"loaded_with\": \"dlopen\"},\n", base, (unsigned long long)bytes, hex);
    fprintf(o, "  \"oracle\": \"F16C instructions of this CPU: _mm_cvtph_ps and _mm_cvtps_ph(_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), MXCSR 0x%04x\",\n", _mm_getcsr() & 0xFFC0);
    put_tally(o, "f16_widen", &tw, ""); fprintf(o, ",\n");
    snprintf(extra, sizeof extra, ",\n    \"inputs_by_case\": {\"infinity\": %llu, \"nan\": %llu, \"too_big\": %llu, \"normal\": %llu, \"subnormal_result\": %llu, \"too_small\": %llu},\n    \"seconds\": %.1f",
             (unsigned long long)cases[0], (unsigned long long)cases[1], (unsigned long long)cases[2], (unsigned long long)cases[3],
             (unsigned long long)cases[4], (unsigned long long)cases[5], narrow_seconds);
    put_tally(o, "f16_narrow", &tn, extra); fprintf(o, ",\n");
    snprintf(extra, sizeof extra, ",\n    \"not_nan_inputs\": %llu,\n    \"not_nan_inputs_not_returned_unchanged\": %llu,\n    \"nan_inputs\": %llu",
             (unsigned long long)rt_not_nan, (unsigned long long)rt_not_identity, (unsigned long long)rt_nan);
    put_tally(o, "f16_roundtrip", &tr, extra); fprintf(o, ",\n");
    put_tally(o, "extra_random_64_bit_arguments", &th, ""); fprintf(o, ",\n");
    fprintf(o, "  \"all_equal\": %s,\n  \"total_seconds\": %.1f\n}\n",
            (tw.mismatches | tn.mismatches | tr.mismatches | th.mismatches | rt_not_identity) ? "false" : "true", now() - t0);
    fclose(o);
    fprintf(stderr, "done: widen %llu, narrow %llu, roundtrip %llu, extra %llu mismatches\n", (unsigned long long)tw.mismatches,
            (unsigned long long)tn.mismatches, (unsigned long long)tr.mismatches, (unsigned long long)th.mismatches);
    return (tw.mismatches | tn.mismatches | tr.mismatches | th.mismatches | rt_not_identity) ? 1 : 0;
}
