/* SPDX-License-Identifier: MIT
 * ScAGI Unified Logic-Patterns & Coding-Obligation C11 Reference Engine
 * Compiled with -O3 -Wall -Wextra -Werror for 4-way bit-parity verification
 * against Pure Rattle (-O3 --no-fallback), Python reference, and Browser JS.
 */
#include <stdint.h>

uint64_t logic_pattern_receipt(uint64_t p, uint64_t c) {
    if (p > 255ULL || c > 255ULL) return 768ULL;
    uint64_t bad = p & (~c & 255ULL);
    if (bad != 0ULL) return bad;
    if (p == 0ULL) return 512ULL;
    return 256ULL;
}

uint64_t logic_pattern_receipt_4(uint64_t p, uint64_t c) {
    if (p > 65535ULL || c > 65535ULL) return 196608ULL;
    uint64_t bad = p & (~c & 65535ULL);
    if (bad != 0ULL) return bad;
    if (p == 0ULL) return 131072ULL;
    return 65536ULL;
}

uint64_t verify_guard_entailment(uint64_t guard_mask, uint64_t obligation_mask) {
    return logic_pattern_receipt_4(guard_mask, obligation_mask);
}

uint64_t verify_branch_refactor_equiv(uint64_t old_cond, uint64_t new_cond) {
    if (old_cond > 65535ULL || new_cond > 65535ULL) return 196608ULL;
    uint64_t iff_mask = (~(old_cond ^ new_cond)) & 65535ULL;
    return logic_pattern_receipt_4(65535ULL, iff_mask);
}

uint64_t verify_auth_fail_closed(uint64_t admit_mask, uint64_t authorized_mask) {
    return logic_pattern_receipt_4(admit_mask, authorized_mask);
}

uint64_t unified_formal_vs_informal_verdict(uint64_t p, uint64_t c, uint64_t heuristic_score) {
    uint64_t rc = logic_pattern_receipt(p, c);
    uint64_t capped = heuristic_score > 100ULL ? 100ULL : heuristic_score;
    return rc + capped * 1024ULL;
}
