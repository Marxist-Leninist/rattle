#include <stdint.h>

uint64_t ood_graph_split_disjoint_ok(uint64_t btr, uint64_t bva, uint64_t bte, uint64_t ov) {
    if (ov != 0 || btr >= 80 || bva < 80 || bva >= 90 || bte < 90 || bte >= 100) return 0;
    return 1;
}
uint64_t ood_depth_extrapolation_ok(uint64_t htr, uint64_t hood) {
    return (htr > 0 && hood > htr) ? 1 : 0;
}
uint64_t ood_outcome_only_ok(uint64_t im, uint64_t cot, uint64_t cs, uint64_t tl) {
    return (im == 0 && cot == 0 && cs == 0 && tl == 0) ? 1 : 0;
}
uint64_t ood_simplex_step_norm_milli(uint64_t zn, uint64_t yn, uint64_t r) {
    if (r > 1000ULL || zn > 11314ULL || yn > 11314ULL) return 0;
    return (r * zn + (1000ULL - r) * yn) / 1000ULL;
}
uint64_t ood_trunc_vram_o1_ok(uint64_t kt, uint64_t gs, uint64_t kc) {
    if (kt == 0 || kc == 0 || gs == 0 || gs > kc || gs > kt) return 0;
    return 1;
}
uint64_t ood_ttc_scaling_gain_ok(uint64_t kl, uint64_t kh, uint64_t al, uint64_t ah, uint64_t mg) {
    if (kl == 0 || kh <= kl || al > 10000ULL || ah > 10000ULL || mg == 0 || mg > 10000ULL) return 0;
    return (ah >= al + mg) ? 1 : 0;
}
uint64_t ood_judge_depth_wall_win(uint64_t dj, uint64_t oo, uint64_t ac, uint64_t as, uint64_t mm, uint64_t ttc) {
    if (dj != 1 || oo != 1 || ttc != 1) return 0;
    if (ac > 10000ULL || as > 10000ULL || mm == 0 || mm > 10000ULL) return 0;
    return (ac >= as + mm) ? 1 : 0;
}
