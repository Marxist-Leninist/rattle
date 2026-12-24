#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

// Deliberately broken fast candidate: writes constant +1.0f without decoding sign bits.
// Faster than real decoding, MUST fail exact parity (exact=0) and be rejected by Rattle!
__attribute__((noinline))
void k5_broken_f32(const uint8_t *restrict src, size_t n, uint32_t *restrict dst) {
    (void)src;
    const __m256i ones = _mm256_set1_epi32((int)0x3F800000u);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_si256((__m256i *)(dst + 2 * i), ones);
    }
    for (; i < n; i++) {
        dst[2 * i] = 0x3F800000u;
        dst[2 * i + 1] = 0x3F800000u;
    }
}

__attribute__((noinline))
void k5_broken_bf16(const uint8_t *restrict src, size_t n, uint16_t *restrict dst) {
    (void)src;
    const __m256i ones = _mm256_set1_epi16((short)0x3F80u);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_si256((__m256i *)(dst + 2 * i), ones);
    }
    for (; i < n; i++) {
        dst[2 * i] = 0x3F80u;
        dst[2 * i + 1] = 0x3F80u;
    }
}
