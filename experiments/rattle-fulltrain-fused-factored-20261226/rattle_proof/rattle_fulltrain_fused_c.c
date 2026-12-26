#include <stdint.h>

uint64_t factored_state_elements(uint64_t m, uint64_t n) {
    if (m == 0 || n == 0 || m > 65536 || n > 65536) return 0;
    return m + n;
}

uint64_t unfused_grad_opt_bytes(uint64_t m, uint64_t n) {
    if (m == 0 || n == 0 || m > 65536 || n > 65536) return 0;
    return 32ULL * m * n;
}

uint64_t fused_exact_factored_bytes(uint64_t m, uint64_t n) {
    if (m == 0 || n == 0 || m > 65536 || n > 65536) return 0;
    return 24ULL * m * n + 12ULL * (m + n);
}

uint64_t fused_zerodw_factored_bytes(uint64_t m, uint64_t n) {
    if (m == 0 || n == 0 || m > 65536 || n > 65536) return 0;
    return 16ULL * m * n + 12ULL * (m + n);
}

uint64_t fused_zerodw_adafactor_bytes(uint64_t m, uint64_t n) {
    if (m == 0 || n == 0 || m > 65536 || n > 65536) return 0;
    return 8ULL * m * n + 12ULL * (m + n);
}

uint64_t factored_rms_denom_floor(uint64_t r_q16, uint64_t c_q16, uint64_t mean_r_q16, uint64_t eps_q16) {
    uint64_t eps = (eps_q16 == 0) ? 1ULL : (eps_q16 > 1000000ULL ? 1000000ULL : eps_q16);
    uint64_t rc;
    if (r_q16 > 100000000ULL || c_q16 > 100000000ULL) {
        rc = 100000000ULL;
    } else {
        uint64_t denom = (mean_r_q16 < eps) ? eps : mean_r_q16;
        rc = (r_q16 * c_q16) / denom;
    }
    return (rc < eps) ? eps : rc;
}

uint64_t factored_clipped_step_bound(uint64_t grad_abs_q16, uint64_t denom_q16, uint64_t lr_q16, uint64_t max_step_q16) {
    uint64_t d = (denom_q16 == 0) ? 1ULL : denom_q16;
    if (grad_abs_q16 > 100000000ULL || lr_q16 > 100000000ULL) return max_step_q16;
    uint64_t raw = (lr_q16 * grad_abs_q16) / d;
    return (raw > max_step_q16) ? max_step_q16 : raw;
}

uint64_t scatter_add_bounds_safe(uint64_t n_idx, uint64_t vocab, uint64_t d_model, uint64_t max_idx, uint64_t dst_elems, uint64_t src_elems) {
    if (n_idx == 0 || vocab == 0 || d_model == 0) return 0;
    if (n_idx > 1048576ULL || vocab > 262144ULL || d_model > 16384ULL) return 0;
    if (max_idx >= vocab) return 0;
    if (dst_elems < vocab * d_model) return 0;
    if (src_elems < n_idx * d_model) return 0;
    return 1;
}

uint64_t flat_arena_nonoverlap(uint64_t off_a, uint64_t len_a, uint64_t off_b, uint64_t len_b, uint64_t arena_bytes) {
    if (off_a > 1000000000ULL || len_a > 1000000000ULL || off_b > 1000000000ULL || len_b > 1000000000ULL) return 0;
    if (off_a + len_a > arena_bytes || off_b + len_b > arena_bytes) return 0;
    if (off_a + len_a <= off_b || off_b + len_b <= off_a) return 1;
    return 0;
}

uint64_t looped_k2_gemm32_grid(uint64_t n_unique, uint64_t k_loops, uint64_t layer_idx, uint64_t m, uint64_t n) {
    if (n_unique == 0 || k_loops == 0 || n_unique > 64 || k_loops > 64) return 0;
    if (layer_idx >= n_unique * k_loops) return 0;
    if (m == 0 || n == 0 || m > 65536 || n > 65536) return 0;
    uint64_t gm = (m + 31ULL) / 32ULL;
    uint64_t gn = (n + 31ULL) / 32ULL;
    return gm * gn;
}
