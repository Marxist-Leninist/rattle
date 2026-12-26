/* exh.c - verifier's own exhaustive comparison of the built library f16conv.so with
 *   (a) the processor's F16C instructions VCVTPH2PS / VCVTPS2PH (round to nearest even), and
 *   (b) a reference model typed directly from the specification text (not from the library source).
 * build: gcc -O2 -mf16c -o exh exh.c -ldl        run: ./exh /abs/path/f16conv.so out.json
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <immintrin.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint64_t (*conv_fn)(uint64_t);
typedef unsigned long long ull;

static uint32_t cpu_widen(uint16_t h) {
    __m128 v = _mm_cvtph_ps(_mm_cvtsi32_si128((int)h));
    return (uint32_t)_mm_cvtsi128_si32(_mm_castps_si128(v));
}
static uint16_t cpu_narrow(uint32_t b) {
    __m128i v = _mm_cvtps_ph(_mm_castsi128_ps(_mm_cvtsi32_si128((int)b)),
                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (uint16_t)_mm_cvtsi128_si32(v);
}

/* ---- the specification, as written in the task text ---- */
static uint64_t RNE(uint64_t m, uint64_t d) {
    uint64_t q = m / d, r = m % d, half = d / 2;
    return (r > half || (r == half && q % 2 == 1)) ? q + 1 : q;
}
static uint64_t spec_widen(uint64_t h) {
    uint64_t s = h / 32768, e = (h / 1024) % 32, f = h % 1024;
    if (e == 0 && f == 0) return s * 2147483648ull;
    if (e == 0) {
        unsigned j = 0;
        while ((2ull << j) <= f) j++;                     /* 2^j <= f < 2^(j+1) */
        return s * 2147483648ull + (103 + j) * 8388608ull + (f - (1ull << j)) * (1ull << (23 - j));
    }
    if (e <= 30) return s * 2147483648ull + (e + 112) * 8388608ull + f * 8192;
    if (f == 0) return s * 2147483648ull + 2139095040ull;
    return s * 2147483648ull + 2139095040ull + 4194304 + (f % 512) * 8192;
}
static uint64_t spec_narrow(uint64_t b) {
    uint64_t s = b / 2147483648ull, e = (b / 8388608) % 256, f = b % 8388608;
    if (e == 255 && f == 0) return s * 32768 + 31744;
    if (e == 255) return s * 32768 + 31744 + 512 + ((f / 8192) % 512);
    if (e >= 143) return s * 32768 + 31744;
    if (e >= 113) return s * 32768 + (e - 112) * 1024 + RNE(f, 8192);
    if (e >= 102) return s * 32768 + RNE(8388608 + f, 1ull << (126 - e));
    return s * 32768;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rng(void) {                               /* splitmix64 */
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

enum { C_INF, C_NAN, C_BIG, C_NORMAL, C_SUB, C_SMALL, C_N };
static const char *cname[C_N] = {"infinity", "nan", "too_big", "normal_range", "subnormal_range", "too_small"};
enum { W_ZERO, W_SUB, W_NORMAL, W_INF, W_NAN, W_N };
static const char *wname[W_N] = {"zero", "subnormal", "normal", "infinity", "nan"};

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: exh LIB OUT.json\n"); return 2; }
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    conv_fn widen = (conv_fn)dlsym(h, "f16_widen"), narrow = (conv_fn)dlsym(h, "f16_narrow"), roundtrip = (conv_fn)dlsym(h, "f16_roundtrip");
    if (!widen || !narrow || !roundtrip) { fprintf(stderr, "missing symbol\n"); return 2; }
    Dl_info di; memset(&di, 0, sizeof di); dladdr((void *)narrow, &di);
    _mm_setcsr(0x1F80);
    unsigned mxcsr_before = _mm_getcsr();
    FILE *out = fopen(argv[2], "w"); if (!out) return 2;
    int printed = 0;

    /* ---------- widen: all 65,536 halves ---------- */
    ull w_n = 0, w_lib_cpu = 0, w_lib_spec = 0, w_spec_cpu = 0, w_case[W_N] = {0}, w_case_bad[W_N] = {0}, w_subj[10] = {0};
    for (uint64_t x = 0; x < 65536; x++) {
        uint64_t a = widen(x), c = cpu_widen((uint16_t)x), s = spec_widen(x);
        uint64_t e = (x / 1024) % 32, f = x % 1024;
        int k = e == 0 ? (f == 0 ? W_ZERO : W_SUB) : e <= 30 ? W_NORMAL : f == 0 ? W_INF : W_NAN;
        if (k == W_SUB) { unsigned j = 0; while ((2ull << j) <= f) j++; w_subj[j]++; }
        w_n++; w_case[k]++;
        if (a != c) { w_lib_cpu++; w_case_bad[k]++; if (printed++ < 10) printf("MISMATCH widen x=%#llx lib=%#llx cpu=%#llx\n", (ull)x, (ull)a, (ull)c); }
        if (a != s) w_lib_spec++;
        if (s != c) w_spec_cpu++;
    }
    /* ---------- round trip: all 65,536 halves ---------- */
    ull r_n = 0, r_lib_cpu = 0, r_lib_comp = 0, r_nonnan = 0, r_nonnan_changed = 0, r_nan = 0, r_nan_not_quieted = 0, r_cpu_nonnan_changed = 0;
    for (uint64_t x = 0; x < 65536; x++) {
        uint64_t a = roundtrip(x), c = cpu_narrow(cpu_widen((uint16_t)x)), comp = narrow(widen(x));
        r_n++;
        if (a != c) { r_lib_cpu++; if (printed++ < 10) printf("MISMATCH roundtrip x=%#llx lib=%#llx cpu=%#llx\n", (ull)x, (ull)a, (ull)c); }
        if (a != comp) r_lib_comp++;
        if ((x & 0x7FFF) <= 0x7C00) { r_nonnan++; if (a != x) r_nonnan_changed++; if (c != x) r_cpu_nonnan_changed++; }
        else { r_nan++; if (a != (x | 0x0200)) r_nan_not_quieted++; }
    }
    /* ---------- narrow: all 4,294,967,296 floats ---------- */
    ull n_n = 0, n_lib_cpu = 0, n_lib_spec = 0, n_spec_cpu = 0, n_highbits = 0, n_case[C_N] = {0}, n_case_bad[C_N] = {0};
    ull rd_exact[2] = {0}, rd_down[2] = {0}, rd_up[2] = {0}, rd_tie_down[2] = {0}, rd_tie_up[2] = {0}, carry_to_inf = 0, carry_to_normal = 0, sub_arm[11] = {0};
    double t0 = now();
    for (uint64_t x = 0; x < 4294967296ull; x++) {
        uint64_t a = narrow(x), c = cpu_narrow((uint32_t)x), s = spec_narrow(x);
        uint64_t e = (x >> 23) & 255, f = x & 8388607;
        int k = e == 255 ? (f == 0 ? C_INF : C_NAN) : e >= 143 ? C_BIG : e >= 113 ? C_NORMAL : e >= 102 ? C_SUB : C_SMALL;
        n_n++; n_case[k]++;
        if (a != c) { n_lib_cpu++; n_case_bad[k]++; if (printed++ < 10) printf("MISMATCH narrow x=%#llx lib=%#llx cpu=%#llx\n", (ull)x, (ull)a, (ull)c); }
        if (a != s) n_lib_spec++;
        if (s != c) n_spec_cpu++;
        if (a >> 16) n_highbits++;
        if (k == C_NORMAL || k == C_SUB) {
            int w = k == C_SUB;
            unsigned sh = w ? (unsigned)(126 - e) : 13;
            uint64_t m = w ? 8388608 + f : f, d = 1ull << sh, q = m >> sh, r = m & (d - 1), half = d >> 1;
            if (r == 0) rd_exact[w]++; else if (r < half) rd_down[w]++; else if (r > half) rd_up[w]++; else if (q & 1) rd_tie_up[w]++; else rd_tie_down[w]++;
            if (w) { sub_arm[e - 102]++; if ((c & 0x7FFF) == 0x0400) carry_to_normal++; }
            else if ((c & 0x7FFF) == 0x7C00) carry_to_inf++;
        }
        if ((x & 0x0FFFFFFF) == 0x0FFFFFFF) { fprintf(stderr, "narrow %llu/16 done, %.1f s\n", (ull)((x >> 28) + 1), now() - t0); fflush(stderr); }
    }
    double t_narrow = now() - t0;
    /* ---------- arguments with bits above the pattern ---------- */
    ull hb_n = 0, hb_bad = 0;
    for (uint64_t hpat = 0; hpat < 65536; hpat++) {
        static const uint64_t ks[] = {1ull, 0x8000ull, 0xFFFFull, 0x100000000ull, 0xFFFFFFFFFFFFull};
        for (unsigned i = 0; i < 5; i++) {
            uint64_t x = hpat + (ks[i] << 16);
            hb_n += 2;
            if (widen(x) != cpu_widen((uint16_t)hpat)) hb_bad++;
            if (roundtrip(x) != cpu_narrow(cpu_widen((uint16_t)hpat))) hb_bad++;
        }
    }
    for (uint64_t b = 0; b < 4294967296ull; b += 4099) {
        static const uint64_t ks[] = {1ull, 0x80000000ull, 0xFFFFFFFFull};
        for (unsigned i = 0; i < 3; i++) { hb_n++; if (narrow(b + (ks[i] << 32)) != cpu_narrow((uint32_t)b)) hb_bad++; }
    }
    for (int i = 0; i < 4000000; i++) {
        uint64_t x = rng() | (1ull << (32 + (i % 32)));
        hb_n += 3;
        if (widen(x) != cpu_widen((uint16_t)x)) hb_bad++;
        if (narrow(x) != cpu_narrow((uint32_t)x)) hb_bad++;
        if (roundtrip(x) != cpu_narrow(cpu_widen((uint16_t)x))) hb_bad++;
    }
    unsigned mxcsr_after = _mm_getcsr();

    fprintf(out, "{\n \"library\": \"%s\",\n \"mxcsr_before\": \"%#x\", \"mxcsr_after\": \"%#x\",\n", di.dli_fname ? di.dli_fname : "?", mxcsr_before, mxcsr_after);
    fprintf(out, " \"widen\": {\"compared\": %llu, \"lib_vs_cpu_mismatch\": %llu, \"lib_vs_specmodel_mismatch\": %llu, \"specmodel_vs_cpu_mismatch\": %llu, \"cases\": {", w_n, w_lib_cpu, w_lib_spec, w_spec_cpu);
    for (int k = 0; k < W_N; k++) fprintf(out, "%s\"%s\": [%llu, %llu]", k ? ", " : "", wname[k], w_case[k], w_case_bad[k]);
    fprintf(out, "}, \"subnormal_by_top_bit\": [");
    for (int j = 0; j < 10; j++) fprintf(out, "%s%llu", j ? ", " : "", w_subj[j]);
    fprintf(out, "]},\n \"roundtrip\": {\"compared\": %llu, \"lib_vs_cpu_mismatch\": %llu, \"lib_vs_own_composition_mismatch\": %llu, \"non_nan\": %llu, \"non_nan_changed\": %llu, \"cpu_non_nan_changed\": %llu, \"nan\": %llu, \"nan_not_equal_input_with_quiet_bit\": %llu},\n",
            r_n, r_lib_cpu, r_lib_comp, r_nonnan, r_nonnan_changed, r_cpu_nonnan_changed, r_nan, r_nan_not_quieted);
    fprintf(out, " \"narrow\": {\"compared\": %llu, \"lib_vs_cpu_mismatch\": %llu, \"lib_vs_specmodel_mismatch\": %llu, \"specmodel_vs_cpu_mismatch\": %llu, \"results_with_bits_above_16\": %llu, \"seconds\": %.1f, \"cases\": {", n_n, n_lib_cpu, n_lib_spec, n_spec_cpu, n_highbits, t_narrow);
    for (int k = 0; k < C_N; k++) fprintf(out, "%s\"%s\": [%llu, %llu]", k ? ", " : "", cname[k], n_case[k], n_case_bad[k]);
    fprintf(out, "},\n  \"rounding_normal\": {\"exact\": %llu, \"down\": %llu, \"up\": %llu, \"tie_to_even_down\": %llu, \"tie_to_even_up\": %llu, \"carry_to_infinity\": %llu},\n", rd_exact[0], rd_down[0], rd_up[0], rd_tie_down[0], rd_tie_up[0], carry_to_inf);
    fprintf(out, "  \"rounding_subnormal\": {\"exact\": %llu, \"down\": %llu, \"up\": %llu, \"tie_to_even_down\": %llu, \"tie_to_even_up\": %llu, \"result_is_smallest_normal\": %llu},\n  \"subnormal_arm_e102_to_e112\": [", rd_exact[1], rd_down[1], rd_up[1], rd_tie_down[1], rd_tie_up[1], carry_to_normal);
    for (int j = 0; j < 11; j++) fprintf(out, "%s%llu", j ? ", " : "", sub_arm[j]);
    fprintf(out, "]},\n \"high_bit_arguments\": {\"compared\": %llu, \"mismatch\": %llu},\n", hb_n, hb_bad);
    ull total_bad = w_lib_cpu + r_lib_cpu + n_lib_cpu + hb_bad + w_lib_spec + n_lib_spec + w_spec_cpu + n_spec_cpu + r_lib_comp + n_highbits;
    fprintf(out, " \"all_equal\": %s\n}\n", total_bad ? "false" : "true");
    fclose(out);
    printf("DONE widen %llu/%llu roundtrip %llu/%llu narrow %llu/%llu highbits %llu/%llu all_equal=%s\n", w_lib_cpu, w_n, r_lib_cpu, r_n, n_lib_cpu, n_n, hb_bad, hb_n, total_bad ? "false" : "true");
    return total_bad ? 1 : 0;
}
