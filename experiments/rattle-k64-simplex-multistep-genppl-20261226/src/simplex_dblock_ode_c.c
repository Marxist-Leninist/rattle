#include <stdint.h>

uint64_t dblock_can_attend_2t(uint64_t t_len, uint64_t q, uint64_t k) {
    if (t_len == 0 || t_len > 1000000ULL) return 0;
    uint64_t two_t = t_len + t_len;
    if (q >= two_t || k >= two_t) return 0;
    if (q < t_len) return (k <= q) ? 1ULL : 0ULL;
    uint64_t q_rel = q - t_len;
    return (k <= q_rel || k == q) ? 1ULL : 0ULL;
}

uint64_t dblock_simplex_euler_norm_milli(uint64_t z_norm_m, uint64_t yhat_norm_m, uint64_t ratio_m) {
    if (ratio_m > 1000ULL || z_norm_m > 11314ULL || yhat_norm_m > 11314ULL) return 0;
    uint64_t inv = 1000ULL - ratio_m;
    return (ratio_m * z_norm_m + inv * yhat_norm_m) / 1000ULL;
}

uint64_t dblock_target_free_pass2_ok(uint64_t z0_has_y0, uint64_t yhat_detached, uint64_t mask_2t_ok, uint64_t sigma_nxt_le_cur, uint64_t c_skip_zero) {
    if (z0_has_y0 != 0 || yhat_detached != 1 || mask_2t_ok != 1 || sigma_nxt_le_cur != 1 || c_skip_zero != 1) return 0;
    return 1;
}

uint64_t dblock_multistep_drift_ok(uint64_t bpb_1step_m, uint64_t bpb_k64_m, uint64_t max_drift_m) {
    if (bpb_1step_m == 0 || bpb_1step_m > 1000000ULL) return 0;
    if (bpb_k64_m == 0 || max_drift_m > 1000000ULL) return 0;
    return (bpb_k64_m <= bpb_1step_m + max_drift_m) ? 1ULL : 0ULL;
}

uint64_t dblock_judge_multistep_gen_win(
    uint64_t t_cand_ms, uint64_t t_base_ms,
    uint64_t k64_ode_bpb_m, uint64_t base_bpb_m,
    uint64_t gen_ppl_cand_x100, uint64_t gen_ppl_max_x100,
    uint64_t repeat4_m, uint64_t max_repeat4_m,
    uint64_t late_drift_m, uint64_t max_late_drift_m,
    uint64_t same_metric_ok
) {
    if (same_metric_ok != 1) return 0;
    if (t_cand_ms == 0 || t_cand_ms >= t_base_ms) return 0;
    if (k64_ode_bpb_m == 0 || k64_ode_bpb_m > base_bpb_m) return 0;
    if (gen_ppl_cand_x100 == 0 || gen_ppl_cand_x100 > gen_ppl_max_x100) return 0;
    if (repeat4_m > max_repeat4_m) return 0;
    if (late_drift_m > max_late_drift_m) return 0;
    return 1;
}

uint64_t dblock_karras_step_ok(uint64_t sigma_min_m, uint64_t sigma_cur_m, uint64_t sigma_nxt_m, uint64_t sigma_max_m) {
    if (sigma_min_m == 0 || sigma_min_m > sigma_max_m) return 0;
    if (sigma_cur_m < sigma_min_m || sigma_cur_m > sigma_max_m) return 0;
    if (sigma_nxt_m > sigma_cur_m) return 0;
    if (sigma_nxt_m != 0 && sigma_nxt_m < sigma_min_m) return 0;
    return 1;
}
