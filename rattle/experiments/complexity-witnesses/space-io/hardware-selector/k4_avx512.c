#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

// AVX-512 512-bit SIMD packed-sign4 -> FP32 (16 packed bytes -> 32 FP32 weights per iter)
__attribute__((noinline))
void k4_avx512_f32(const uint8_t *restrict src, size_t n, uint32_t *restrict dst) {
    size_t i = 0;
    const __m512i base = _mm512_set1_epi32((int)0xBF800000u);
    const __m512i m_lo = _mm512_set1_epi32(0x08);
    const __m512i m_hi = _mm512_set1_epi32(0x80);
    static const uint32_t idx0_arr[16] = {
        0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23
    };
    static const uint32_t idx1_arr[16] = {
        8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31
    };
    const __m512i idx0 = _mm512_loadu_si512((const __m512i *)idx0_arr);
    const __m512i idx1 = _mm512_loadu_si512((const __m512i *)idx1_arr);
    for (; i + 16 <= n; i += 16) {
        __m128i b16 = _mm_loadu_si128((const __m128i *)(src + i));
        __m512i v = _mm512_cvtepu8_epi32(b16);
        __m512i lo = _mm512_xor_si512(base, _mm512_slli_epi32(_mm512_and_si512(v, m_lo), 28));
        __m512i hi = _mm512_xor_si512(base, _mm512_slli_epi32(_mm512_and_si512(v, m_hi), 24));
        __m512i out0 = _mm512_permutex2var_epi32(lo, idx0, hi);
        __m512i out1 = _mm512_permutex2var_epi32(lo, idx1, hi);
        _mm512_storeu_si512((__m512i *)(dst + 2 * i), out0);
        _mm512_storeu_si512((__m512i *)(dst + 2 * i + 16), out1);
    }
    for (; i < n; i++) {
        uint32_t b = src[i];
        dst[2 * i] = 0xBF800000u ^ ((b & 8u) << 28);
        dst[2 * i + 1] = 0xBF800000u ^ ((b & 128u) << 24);
    }
}

// AVX-512 512-bit SIMD packed-sign4 -> BF16 (32 packed bytes -> 64 BF16 weights per iter)
__attribute__((noinline))
void k4_avx512_bf16(const uint8_t *restrict src, size_t n, uint16_t *restrict dst) {
    size_t i = 0;
    const __m512i base = _mm512_set1_epi16((short)0xBF80u);
    const __m512i m_lo = _mm512_set1_epi16(0x08);
    const __m512i m_hi = _mm512_set1_epi16(0x80);
    static const uint16_t idx0_arr[32] = {
        0,32, 1,33, 2,34, 3,35, 4,36, 5,37, 6,38, 7,39,
        8,40, 9,41, 10,42, 11,43, 12,44, 13,45, 14,46, 15,47
    };
    static const uint16_t idx1_arr[32] = {
        16,48, 17,49, 18,50, 19,51, 20,52, 21,53, 22,54, 23,55,
        24,56, 25,57, 26,58, 27,59, 28,60, 29,61, 30,62, 31,63
    };
    const __m512i idx0 = _mm512_loadu_si512((const __m512i *)idx0_arr);
    const __m512i idx1 = _mm512_loadu_si512((const __m512i *)idx1_arr);
    for (; i + 32 <= n; i += 32) {
        __m256i b32 = _mm256_loadu_si256((const __m256i *)(src + i));
        __m512i v = _mm512_cvtepu8_epi16(b32);
        __m512i lo = _mm512_xor_si512(base, _mm512_slli_epi16(_mm512_and_si512(v, m_lo), 12));
        __m512i hi = _mm512_xor_si512(base, _mm512_slli_epi16(_mm512_and_si512(v, m_hi), 8));
        __m512i out0 = _mm512_permutex2var_epi16(lo, idx0, hi);
        __m512i out1 = _mm512_permutex2var_epi16(lo, idx1, hi);
        _mm512_storeu_si512((__m512i *)(dst + 2 * i), out0);
        _mm512_storeu_si512((__m512i *)(dst + 2 * i + 32), out1);
    }
    for (; i < n; i++) {
        uint16_t b = src[i];
        dst[2 * i] = (uint16_t)(0xBF80u ^ ((b & 8u) << 12));
        dst[2 * i + 1] = (uint16_t)(0xBF80u ^ ((b & 128u) << 8));
    }
}
