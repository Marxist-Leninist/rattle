#include <stdint.h>

uint64_t lastkv_paper_persistent_slots(uint64_t t_len, uint64_t num_layers, uint64_t chunk_size) {
    if (num_layers == 0 || chunk_size == 0 || num_layers > 256 || chunk_size > 65536 || t_len > 1048576) return 0;
    if (t_len < chunk_size) return num_layers * t_len;
    return t_len + (num_layers - 1) * chunk_size;
}

uint64_t lastkv_impl_live_slots(uint64_t t_len, uint64_t num_layers, uint64_t chunk_size) {
    if (num_layers == 0 || chunk_size == 0 || num_layers > 256 || chunk_size > 65536 || t_len > 1048576) return 0;
    uint64_t c = t_len / chunk_size;
    uint64_t r = t_len % chunk_size;
    if (c == 0) return num_layers * r;
    return (c * chunk_size) + (num_layers * chunk_size) + (num_layers * r);
}

uint64_t lastkv_classify_kv_source(uint64_t q_pos, uint64_t k_pos, uint64_t layer_idx, uint64_t num_layers, uint64_t chunk_size) {
    if (chunk_size == 0 || layer_idx >= num_layers || k_pos > q_pos) return 0;
    uint64_t qc = q_pos / chunk_size;
    uint64_t kc = k_pos / chunk_size;
    if (kc == qc) return 1;
    if (kc + 1 == qc) return 2;
    return 3;
}

uint64_t lastkv_can_evict_prev_chunk(uint64_t seen_tokens, uint64_t chunk_size, uint64_t deep_committed_tokens) {
    if (chunk_size == 0 || seen_tokens < chunk_size) return 0;
    if (seen_tokens % chunk_size != 0) return 0;
    if (deep_committed_tokens < seen_tokens) return 0;
    return 1;
}

uint64_t lastkv_dense_attn_ops_per_decode(uint64_t t_len, uint64_t num_layers) {
    if (num_layers == 0 || num_layers > 256 || t_len > 1048576) return 0;
    return num_layers * t_len;
}

uint64_t foldkv_dyadic_bins_sufficient(uint64_t n_tokens, uint64_t base_window, uint64_t fixed_bins) {
    if (base_window == 0 || base_window > 65536) return 0;
    if (fixed_bins >= 30) return 1;
    uint64_t cap = base_window;
    for (uint64_t i = 0; i < fixed_bins; ++i) {
        if (cap >= n_tokens) return 1;
        if (cap > 35184372088832ULL) return 1;
        cap = cap + cap;
    }
    return (cap >= n_tokens) ? 1 : 0;
}

uint64_t foldkv_dyadic_min_bins(uint64_t n_tokens, uint64_t base_window) {
    if (base_window == 0 || base_window > 65536) return 30;
    uint64_t cap = base_window;
    uint64_t bins = 0;
    while (bins < 30 && cap < n_tokens) {
        if (cap > 35184372088832ULL) return bins;
        cap = cap + cap;
        bins += 1;
    }
    return bins;
}

uint64_t foldkv_block_scan_cost(uint64_t n_tokens, uint64_t block_size) {
    if (block_size == 0 || block_size > 65536 || n_tokens > 16777216) return 0;
    if (n_tokens == 0) return 0;
    return (n_tokens + block_size - 1) / block_size;
}

uint64_t foldkv_pigeonhole_lossless_possible(uint64_t n_tokens, uint64_t bits_per_token, uint64_t active_state_bits, uint64_t external_store_bits) {
    if (n_tokens > 16777216 || bits_per_token > 64 || active_state_bits > 1073741824 || external_store_bits > 1073741824) return 0;
    uint64_t req = n_tokens * bits_per_token;
    return (active_state_bits + external_store_bits >= req) ? 1 : 0;
}

uint64_t foldkv_verify_flat_lossless_claim(
    uint64_t n_tokens, uint64_t block_size, uint64_t base_window, uint64_t fixed_bins,
    uint64_t bits_per_token, uint64_t active_state_bits, uint64_t external_store_bits, uint64_t max_scan_ops
) {
    uint64_t scan = foldkv_block_scan_cost(n_tokens, block_size);
    uint64_t bins_ok = foldkv_dyadic_bins_sufficient(n_tokens, base_window, fixed_bins);
    uint64_t loss_ok = foldkv_pigeonhole_lossless_possible(n_tokens, bits_per_token, active_state_bits, external_store_bits);
    if (block_size == 0 || scan > max_scan_ops || bins_ok == 0 || loss_ok == 0) return 0;
    return 1;
}
