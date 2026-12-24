#include <stdint.h>
#include <stddef.h>
#include <string.h>

int64_t c_mul_schoolbook(uint64_t *work, uint64_t n) {
    if (n < 1 || n > 65536) return -1;
    const uint64_t *a = work;
    const uint64_t *b = work + n;
    uint64_t *out = work + 2 * n;
    memset(out, 0, 2 * n * sizeof(uint64_t));
    for (uint64_t i = 0; i < n; i++) {
        unsigned __int128 ai = a[i];
        unsigned __int128 carry = 0;
        for (uint64_t j = 0; j < n; j++) {
            unsigned __int128 prod = ai * (unsigned __int128)b[j] + out[i + j] + carry;
            out[i + j] = (uint64_t)prod;
            carry = prod >> 64;
        }
        out[i + n] = (uint64_t)carry;
    }
    return 0;
}
