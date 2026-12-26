#include <stdint.h>

uint64_t subword_can_attend_2t(uint64_t t_len, uint64_t q, uint64_t k) {
    if (t_len == 0 || t_len > 1000000ULL) return 0;
    uint64_t two_t = t_len + t_len;
    if (q >= two_t || k >= two_t) return 0;
    if (q < t_len) return (k <= q) ? 1 : 0;
    uint64_t q_rel = q - t_len;
    return (k <= q_rel || k == q) ? 1 : 0;
}

uint64_t subword_simplex_euler_norm_milli(uint64_t z_norm_m, uint64_t yhat_norm_m, uint64_t ratio_m) {
    if (ratio_m > 1000ULL || z_norm_m > 13857ULL || yhat_norm_m > 13857ULL) return 0;
    uint64_t inv = 1000ULL - ratio_m;
    return (ratio_m * z_norm_m + inv * yhat_norm_m) / 1000ULL;
}

uint64_t subword_bpb_denominator_ok(uint64_t rt, uint64_t tr_only, uint64_t toks, uint64_t bc, uint64_t bb) {
    if (rt != 1 || tr_only != 1) return 0;
    if (toks == 0 || bc < toks) return 0;
    if (bc != bb) return 0;
    return 1;
}

uint64_t subword_target_free_pass2_ok(uint64_t y0, uint64_t det, uint64_t mask, uint64_t cskip, uint64_t gabs) {
    if (y0 != 0 || det != 1 || mask != 1 || cskip != 1 || gabs > 1000ULL) return 0;
    return 1;
}

uint64_t subword_active_z_nontrivial_ok(uint64_t z_sens, uint64_t min_z) {
    if (min_z == 0 || z_sens < min_z) return 0;
    return 1;
}

uint64_t subword_multistep_drift_ok(uint64_t b1, uint64_t bk, uint64_t md) {
    if (b1 == 0 || b1 > 1000000ULL || bk == 0 || md > 1000000ULL) return 0;
    return (bk <= b1 + md) ? 1 : 0;
}

uint64_t subword_karras_step_ok(uint64_t smin, uint64_t scur, uint64_t snxt, uint64_t smax) {
    if (smin == 0 || smin > smax) return 0;
    if (scur < smin || scur > smax) return 0;
    if (snxt > scur) return 0;
    if (snxt != 0 && snxt < smin) return 0;
    return 1;
}

uint64_t subword_judge_multistep_win(
    uint64_t sm, uint64_t tc, uint64_t tb, uint64_t kb, uint64_t bb,
    uint64_t gb, uint64_t mgb, uint64_t r4, uint64_t mr4, uint64_t zs, uint64_t mzs
) {
    if (sm != 1) return 0;
    if (tc == 0 || tc >= tb) return 0;
    if (kb == 0 || kb > bb) return 0;
    if (gb == 0 || gb > mgb) return 0;
    if (r4 > mr4) return 0;
    if (mzs == 0 || zs < mzs) return 0;
    return 1;
}
