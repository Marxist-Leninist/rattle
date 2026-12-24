#include <stddef.h>
#include <stdint.h>

// Rattle-derived branchless direct arithmetic (no branches, no LUT, scalar -O3 -fno-tree-vectorize)
__attribute__((noinline))
void k2_branchless_f32(const uint8_t *restrict src, size_t n, uint32_t *restrict dst) {
    uint64_t *d64 = (uint64_t *)dst;
    for (size_t i = 0; i < n; i++) {
        uint64_t b = src[i];
        uint64_t lo_bit = (b >> 3) & 1ULL;
        uint64_t hi_bit = (b >> 7) & 1ULL;
        uint64_t lo = 3212836864ULL - (lo_bit << 31);
        uint64_t hi = 3212836864ULL - (hi_bit << 31);
        d64[i] = lo | (hi << 32);
    }
}

__attribute__((noinline))
void k2_branchless_bf16(const uint8_t *restrict src, size_t n, uint16_t *restrict dst) {
    uint32_t *d32 = (uint32_t *)dst;
    for (size_t i = 0; i < n; i++) {
        uint32_t b = src[i];
        uint32_t lo_bit = (b >> 3) & 1u;
        uint32_t hi_bit = (b >> 7) & 1u;
        uint32_t lo = 49024u - (lo_bit << 15);
        uint32_t hi = 49024u - (hi_bit << 15);
        d32[i] = lo | (hi << 16);
    }
}
