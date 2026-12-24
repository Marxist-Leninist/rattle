#include <stddef.h>
#include <stdint.h>

// Deliberate scalar branchy baseline (compiled -O2 -fno-if-conversion -fno-tree-vectorize)
__attribute__((noinline))
void k1_branchy_f32(const uint8_t *restrict src, size_t n, uint32_t *restrict dst) {
    for (size_t i = 0; i < n; i++) {
        uint8_t b = src[i];
        uint32_t lo = b & 0x0Fu;
        uint32_t hi = (b >> 4) & 0x0Fu;
        if (lo >= 8u) {
            dst[2 * i] = 0x3F800000u; // +1.0f
        } else {
            dst[2 * i] = 0xBF800000u; // -1.0f
        }
        if (hi >= 8u) {
            dst[2 * i + 1] = 0x3F800000u;
        } else {
            dst[2 * i + 1] = 0xBF800000u;
        }
    }
}

__attribute__((noinline))
void k1_branchy_bf16(const uint8_t *restrict src, size_t n, uint16_t *restrict dst) {
    for (size_t i = 0; i < n; i++) {
        uint8_t b = src[i];
        uint16_t lo = b & 0x0Fu;
        uint16_t hi = (b >> 4) & 0x0Fu;
        if (lo >= 8u) {
            dst[2 * i] = 0x3F80u;
        } else {
            dst[2 * i] = 0xBF80u;
        }
        if (hi >= 8u) {
            dst[2 * i + 1] = 0x3F80u;
        } else {
            dst[2 * i + 1] = 0xBF80u;
        }
    }
}
