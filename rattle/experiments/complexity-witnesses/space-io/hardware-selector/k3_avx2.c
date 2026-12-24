#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

// AVX2 256-bit SIMD packed-sign4 -> FP32 (8 packed bytes -> 16 FP32 weights per iter)
__attribute__((noinline))
void k3_avx2_f32(const uint8_t *restrict src, size_t n, uint32_t *restrict dst) {
    size_t i = 0;
    const __m256i base = _mm256_set1_epi32((int)0xBF800000u);
    const __m256i m_lo = _mm256_set1_epi32(0x08);
    const __m256i m_hi = _mm256_set1_epi32(0x80);
    for (; i + 8 <= n; i += 8) {
        __m128i b8 = _mm_loadl_epi64((const __m128i *)(src + i));
        __m256i v = _mm256_cvtepu8_epi32(b8);           // 8 x u32
        __m256i lo_s = _mm256_slli_epi32(_mm256_and_si256(v, m_lo), 28);
        __m256i hi_s = _mm256_slli_epi32(_mm256_and_si256(v, m_hi), 24);
        __m256i lo = _mm256_xor_si256(base, lo_s);      // [lo0..lo7]
        __m256i hi = _mm256_xor_si256(base, hi_s);      // [hi0..hi7]
        // Interleave [lo0,hi0,lo1,hi1 | lo4,hi4,lo5,hi5] and [lo2,hi2,lo3,hi3 | lo6,hi6,lo7,hi7]
        __m256i p_lo = _mm256_unpacklo_epi32(lo, hi);
        __m256i p_hi = _mm256_unpackhi_epi32(lo, hi);
        __m256i out0 = _mm256_permute2x128_si256(p_lo, p_hi, 0x20);
        __m256i out1 = _mm256_permute2x128_si256(p_lo, p_hi, 0x31);
        _mm256_storeu_si256((__m256i *)(dst + 2 * i), out0);
        _mm256_storeu_si256((__m256i *)(dst + 2 * i + 8), out1);
    }
    for (; i < n; i++) {
        uint32_t b = src[i];
        dst[2 * i] = 0xBF800000u ^ ((b & 8u) << 28);
        dst[2 * i + 1] = 0xBF800000u ^ ((b & 128u) << 24);
    }
}

// AVX2 256-bit SIMD packed-sign4 -> BF16 (16 packed bytes -> 32 BF16 weights per iter)
__attribute__((noinline))
void k3_avx2_bf16(const uint8_t *restrict src, size_t n, uint16_t *restrict dst) {
    size_t i = 0;
    const __m256i base = _mm256_set1_epi16((short)0xBF80u);
    const __m256i m_lo = _mm256_set1_epi16(0x08);
    const __m256i m_hi = _mm256_set1_epi16(0x80);
    for (; i + 16 <= n; i += 16) {
        __m128i b16 = _mm_loadu_si128((const __m128i *)(src + i));
        __m256i v = _mm256_cvtepu8_epi16(b16);          // 16 x u16
        __m256i lo_s = _mm256_slli_epi16(_mm256_and_si256(v, m_lo), 12);
        __m256i hi_s = _mm256_slli_epi16(_mm256_and_si256(v, m_hi), 8);
        __m256i lo = _mm256_xor_si256(base, lo_s);
        __m256i hi = _mm256_xor_si256(base, hi_s);
        __m256i p_lo = _mm256_unpacklo_epi16(lo, hi);
        __m256i p_hi = _mm256_unpackhi_epi16(lo, hi);
        __m256i out0 = _mm256_permute2x128_si256(p_lo, p_hi, 0x20);
        __m256i out1 = _mm256_permute2x128_si256(p_lo, p_hi, 0x31);
        _mm256_storeu_si256((__m256i *)(dst + 2 * i), out0);
        _mm256_storeu_si256((__m256i *)(dst + 2 * i + 16), out1);
    }
    for (; i < n; i++) {
        uint16_t b = src[i];
        dst[2 * i] = (uint16_t)(0xBF80u ^ ((b & 8u) << 12));
        dst[2 * i + 1] = (uint16_t)(0xBF80u ^ ((b & 128u) << 8));
    }
}
