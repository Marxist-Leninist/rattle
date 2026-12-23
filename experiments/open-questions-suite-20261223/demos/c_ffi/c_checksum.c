#include <stdint.h>
uint64_t c_xor_fold(uint64_t a, uint64_t b) {
    return (a ^ b) & 0xFFFFFFFFFFULL;
}
