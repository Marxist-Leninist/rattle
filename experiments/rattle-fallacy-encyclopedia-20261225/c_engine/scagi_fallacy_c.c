#include <stdint.h>
#include <stddef.h>
uint64_t c_fallacy_score_batch(const uint64_t *hits, const uint64_t *weights, uint64_t *out, size_t n) {
    uint64_t flagged = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t h = hits[i], w = weights[i], sc = 0;
        if (h > 0) {
            uint64_t bonus = (h >= 2) ? 12 : 0;
            uint64_t raw = h * w + bonus;
            sc = (raw > 100) ? 100 : raw;
        }
        out[i] = sc;
        if (sc > 0) flagged++;
    }
    return flagged;
}
