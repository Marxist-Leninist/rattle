#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef uint64_t u;
enum { ARITH_FLAGS = 0x8d5 };
extern u v2_clz(u), v2_ctz(u), v2_shl(u, u), v2_shr(u, u), v2_sar(u, u);
extern u v2_test_flags(u, u, u (*)(u, u), u);

static unsigned clz_ref(u x) {
    unsigned n = 0;
    for (u m = UINT64_C(1) << 63; m && !(x & m); m >>= 1) ++n;
    return n;
}

static unsigned ctz_ref(u x) {
    unsigned n = 0;
    for (u m = 1; m && !(x & m); m <<= 1) ++n;
    return n;
}

static void verify_value(const char *op, u x, u n, u expected, u got) {
    if (got == expected) return;
    fprintf(stderr, "%s: x=%016" PRIx64 " count=%" PRIu64
            " expected=%016" PRIx64 " got=%016" PRIx64 "\n",
            op, x, n, expected, got);
    exit(EXIT_FAILURE);
}

static void verify_values(u x, u n) {
    unsigned k = n & 63;
    u sar = (x >> k) | ((k && (x >> 63)) ? (UINT64_MAX << (64-k)) : 0);
    verify_value("clz", x, n, clz_ref(x), v2_clz(x));
    verify_value("ctz", x, n, ctz_ref(x), v2_ctz(x));
    verify_value("shl", x, n, x << k, v2_shl(x, n));
    verify_value("shr", x, n, x >> k, v2_shr(x, n));
    verify_value("sar", x, n, sar, v2_sar(x, n));
}

static u expand_seed(unsigned seed) {
    static const unsigned bits[] = {0, 2, 4, 6, 7, 11};
    u flags = 0;
    for (unsigned i = 0; i < 6; ++i) flags |= (u)((seed >> i) & 1) << bits[i];
    return flags;
}

static void verify_flags(u x, u n, unsigned seed) {
    const struct { const char *name; u (*fn)(u,u); } shifts[] = {
        {"shl", v2_shl}, {"shr", v2_shr}, {"sar", v2_sar}
    };
    u want = expand_seed(seed);
    for (unsigned i = 0; i < sizeof(shifts) / sizeof(shifts[0]); ++i) {
        u observed = v2_test_flags(x, n, shifts[i].fn, want);
        u before = (observed >> 16) & ARITH_FLAGS, after = observed & ARITH_FLAGS;
        if (before == want && after == want) continue;
        fprintf(stderr, "%s flags: x=%016" PRIx64 " count=%" PRIu64
                " expected=%03" PRIx64 " before=%03" PRIx64 " after=%03" PRIx64 "\n",
                shifts[i].name, x, n, want, before, after);
        exit(EXIT_FAILURE);
    }
}

static void verify_edge(u x, u n) {
    verify_values(x, n);
    for (unsigned seed = 0; seed < 64; ++seed) verify_flags(x, n, seed);
}

int main(void) {
    u s = UINT64_C(0x144def0c194a36f7), edge = 0, generated = 0;
    for (u n = 0; n <= 129; ++n) {
        verify_edge(0, n);
        verify_edge(UINT64_MAX, n);
        edge += 2;
        for (unsigned k = 0; k < 64; ++k) {
            u x = UINT64_C(1) << k;
            verify_edge(x, n);
            verify_edge(~x, n);
            edge += 2;
        }
    }
    for (u i = 0; i < 1048576; ++i) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        verify_values(s, i);
        verify_flags(s, i, i & 63);
        ++generated;
    }
    printf("v2 lowering: %" PRIu64 " edge + %" PRIu64 " generated vectors; "
           "%" PRIu64 " value checks; %" PRIu64 " flag-preservation trials "
           "(64 seed states per edge vector)\n", edge, generated,
           5*(edge+generated), 3*(64*edge+generated));
    return 0;
}
