/*
 * counts13b_longctx_engine.c
 *
 * Native Ivy-Bridge-safe 32K Long-Context Suffix + Recency-Cache Mixture Engine
 * backed by 17 formally proved Rattle theorems in librattle_counts13b_longctx.so.
 *
 * Composes cleanly on top of ANY 13B CNTFLAT1 backbone (v1 or v2):
 *   - Supports up to 32,768 active context tokens (prompt + generated)
 *   - O(1) incremental 2-gram and 4-gram anchor hash chains (65,536 buckets)
 *   - Bounded 64-probe acyclic chain traversal with match lengths up to 256 tokens
 *   - Hyperbolic recency-weighted suffix kernel + agreement-scaled adaptive mixture
 *   - Exact convex PPB blending with native 13B CNTFLAT1 distribution (0 degradation when unmatched)
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* 13 Formally Proved Rattle C-ABI functions from librattle_counts13b_longctx.so */
extern uint64_t rattle_lc_validate_config(uint64_t max_ctx, uint64_t max_match, uint64_t max_probes, uint64_t hash_buckets);
extern uint64_t rattle_lc_slice_start(uint64_t total_len, uint64_t max_ctx);
extern uint64_t rattle_lc_hash2(uint64_t t0, uint64_t t1);
extern uint64_t rattle_lc_hash4(uint64_t t0, uint64_t t1, uint64_t t2, uint64_t t3);
extern uint64_t rattle_lc_probe_valid(uint64_t step, uint64_t max_probes, uint64_t prev_pos, uint64_t cur_pos, uint64_t ctx_len);
extern uint64_t rattle_lc_match_bounds(uint64_t cur_len, uint64_t cand_pos, uint64_t matched, uint64_t max_match);
extern uint64_t rattle_lc_suffix_weight(uint64_t match_len, uint64_t dist);
extern uint64_t rattle_lc_recency_weight(uint64_t dist);
extern uint64_t rattle_lc_adaptive_lambda(uint64_t best_match_len, uint64_t top_weight, uint64_t total_weight);
extern uint64_t rattle_lc_norm_prob_ppb(uint64_t weight, uint64_t total_weight);
extern uint64_t rattle_lc_convex_blend(uint64_t p_ctx_ppb, uint64_t p_base_ppb, uint64_t lam_bp);
extern uint64_t rattle_lc_cand_better(uint64_t score_a, uint64_t tok_a, uint64_t score_b, uint64_t tok_b);
extern uint64_t rattle_lc_budget_clamp(uint64_t prompt_len, uint64_t req_new, uint64_t max_total);

#define LC_MAX_CTX      32768U
#define LC_MAX_MATCH    256U
#define LC_MAX_PROBES   64U
#define LC_HASH_BUCKETS 65536U
#define LC_VOCAB        201000U
#define LC_NONE         (-1)

typedef struct {
    uint32_t max_ctx;
    uint32_t max_match;
    uint32_t max_probes;
    uint32_t len;
    uint32_t prompt_len;
    uint32_t index_generated;
    uint32_t tokens[LC_MAX_CTX];
    int32_t  head2[LC_HASH_BUCKETS];
    int32_t  prev2[LC_MAX_CTX];
    int32_t  head4[LC_HASH_BUCKETS];
    int32_t  prev4[LC_MAX_CTX];
    /* Stats */
    uint64_t total_queries;
    uint64_t suffix_hits_queries;
    uint64_t long_range_hits; /* hits with dist > 8 */
    uint32_t max_match_seen;
    uint32_t max_dist_seen;
} LongCtx;

static void lc_index_pos(LongCtx *c, uint32_t i) {
    if (i >= 1 && i < c->len) {
        uint32_t t0 = c->tokens[i - 1];
        uint32_t t1 = c->tokens[i];
        if (t0 < LC_VOCAB && t1 < LC_VOCAB) {
            uint64_t b2 = rattle_lc_hash2(t0, t1);
            c->prev2[i] = c->head2[b2];
            c->head2[b2] = (int32_t)i;
        }
    }
    if (i >= 3 && i < c->len) {
        uint32_t t0 = c->tokens[i - 3];
        uint32_t t1 = c->tokens[i - 2];
        uint32_t t2 = c->tokens[i - 1];
        uint32_t t3 = c->tokens[i];
        if (t0 < LC_VOCAB && t1 < LC_VOCAB && t2 < LC_VOCAB && t3 < LC_VOCAB) {
            uint64_t b4 = rattle_lc_hash4(t0, t1, t2, t3);
            c->prev4[i] = c->head4[b4];
            c->head4[b4] = (int32_t)i;
        }
    }
}

static void lc_rebuild_index(LongCtx *c) {
    for (uint32_t b = 0; b < LC_HASH_BUCKETS; b++) {
        c->head2[b] = LC_NONE;
        c->head4[b] = LC_NONE;
    }
    for (uint32_t i = 0; i < c->len; i++) {
        c->prev2[i] = LC_NONE;
        c->prev4[i] = LC_NONE;
    }
    uint32_t limit = c->index_generated ? c->len : (c->prompt_len < c->len ? c->prompt_len : c->len);
    for (uint32_t i = 1; i < limit; i++) {
        lc_index_pos(c, i);
    }
}

void *lc_create(
    const uint32_t *tokens,
    uint32_t total_len,
    uint32_t max_ctx,
    uint32_t max_match,
    uint32_t max_probes,
    uint32_t index_generated
) {
    if (max_ctx == 0) max_ctx = LC_MAX_CTX;
    if (max_match == 0) max_match = LC_MAX_MATCH;
    if (max_probes == 0) max_probes = LC_MAX_PROBES;
    if (!rattle_lc_validate_config(max_ctx, max_match, max_probes, LC_HASH_BUCKETS)) {
        return NULL;
    }
    LongCtx *c = (LongCtx *)malloc(sizeof(LongCtx));
    if (!c) return NULL;
    memset(c, 0, sizeof(LongCtx));
    c->max_ctx = max_ctx;
    c->max_match = max_match;
    c->max_probes = max_probes;
    c->index_generated = index_generated ? 1U : 0U;

    uint64_t start = 0;
    uint32_t copy_len = 0;
    if (tokens && total_len > 0) {
        start = rattle_lc_slice_start(total_len, max_ctx);
        copy_len = (uint32_t)(total_len - start);
        if (copy_len > max_ctx) copy_len = max_ctx;
        memcpy(c->tokens, tokens + start, copy_len * sizeof(uint32_t));
    }
    c->len = copy_len;
    c->prompt_len = copy_len;
    lc_rebuild_index(c);
    return c;
}

void lc_destroy(void *handle) {
    free(handle);
}

uint32_t lc_budget_clamp(uint32_t prompt_len, uint32_t req_new, uint32_t max_total) {
    return (uint32_t)rattle_lc_budget_clamp(prompt_len, req_new, max_total);
}

int lc_append_token(void *handle, uint32_t tok) {
    if (!handle || tok >= LC_VOCAB) return -1;
    LongCtx *c = (LongCtx *)handle;
    if (c->len < c->max_ctx) {
        uint32_t pos = c->len;
        c->tokens[pos] = tok;
        c->prev2[pos] = LC_NONE;
        c->prev4[pos] = LC_NONE;
        c->len = pos + 1;
        if (c->index_generated && pos >= 1) {
            /* Note: we index position pos-1 on next step OR index pos immediately,
               knowing predict skips cand_pos >= cur_len - 1 */
            lc_index_pos(c, pos);
        }
        return (int)c->len;
    }
    /* Context full at max_ctx: shift left by max_ctx/8 (e.g. 4096) and rebuild once */
    uint32_t drop = c->max_ctx / 8;
    if (drop < 1) drop = 1;
    uint32_t keep = c->len - drop;
    memmove(c->tokens, c->tokens + drop, keep * sizeof(uint32_t));
    c->tokens[keep] = tok;
    c->len = keep + 1;
    c->prompt_len = (c->prompt_len > drop) ? (c->prompt_len - drop) : 0;
    lc_rebuild_index(c);
    return (int)c->len;
}

typedef struct {
    uint32_t tok;
    uint64_t weight;
    uint32_t best_len;
    uint32_t best_dist;
} CandVote;

static void add_vote(CandVote *votes, uint32_t *n_votes, uint32_t max_votes,
                     uint32_t tok, uint64_t w, uint32_t mlen, uint32_t dist) {
    for (uint32_t i = 0; i < *n_votes; i++) {
        if (votes[i].tok == tok) {
            votes[i].weight += w;
            if (mlen > votes[i].best_len || (mlen == votes[i].best_len && dist < votes[i].best_dist)) {
                votes[i].best_len = mlen;
                votes[i].best_dist = dist;
            }
            return;
        }
    }
    if (*n_votes < max_votes) {
        uint32_t idx = (*n_votes)++;
        votes[idx].tok = tok;
        votes[idx].weight = w;
        votes[idx].best_len = mlen;
        votes[idx].best_dist = dist;
    }
}

static uint32_t compute_match_len(const LongCtx *c, uint32_t cand_pos, uint32_t cur_end) {
    /* Compare tokens[cand_pos - k] == tokens[cur_end - k] for k = 0 .. max_match-1 */
    uint32_t lim = c->max_match;
    if (cand_pos + 1 < lim) lim = cand_pos + 1;
    if (cur_end + 1 < lim) lim = cur_end + 1;
    uint32_t m = 0;
    while (m < lim && c->tokens[cand_pos - m] == c->tokens[cur_end - m]) {
        m++;
    }
    return m;
}

static int pos_already_seen(const uint32_t *seen, uint32_t n_seen, uint32_t p) {
    for (uint32_t i = 0; i < n_seen; i++) {
        if (seen[i] == p) return 1;
    }
    return 0;
}

int lc_predict_blend(
    void *handle,
    const uint32_t *base_ids,
    const double *base_probs,
    uint32_t base_k,
    uint32_t out_k,
    uint32_t *out_ids,
    double *out_probs,
    uint32_t *out_best_match,
    uint32_t *out_lambda_bp,
    uint32_t *out_hits,
    uint32_t *out_best_dist
) {
    if (!handle || !out_ids || !out_probs || out_k == 0) return 0;
    if (out_k > 64) out_k = 64;
    LongCtx *c = (LongCtx *)handle;
    c->total_queries++;

    uint32_t cur_len = c->len;
    uint32_t seen_pos[128];
    uint32_t n_seen = 0;
    CandVote votes[128];
    uint32_t n_votes = 0;
    uint32_t best_match = 0;
    uint32_t best_dist = 0;
    uint32_t total_hits = 0;

    if (cur_len >= 3) {
        uint32_t cur_end = cur_len - 1;
        uint32_t t1 = c->tokens[cur_end];
        uint32_t t0 = c->tokens[cur_end - 1];

        /* Pass 1: 4-gram hash chain (finds rare long-range phrase/fact matches across 32K) */
        if (cur_len >= 5 && t0 < LC_VOCAB && t1 < LC_VOCAB &&
            c->tokens[cur_end - 2] < LC_VOCAB && c->tokens[cur_end - 3] < LC_VOCAB) {
            uint64_t b4 = rattle_lc_hash4(c->tokens[cur_end - 3], c->tokens[cur_end - 2], t0, t1);
            int32_t cur = c->head4[b4];
            uint32_t step = 0;
            uint32_t upper_bound = cur_len;
            while (cur >= 0 && step < c->max_probes) {
                uint32_t cand = (uint32_t)cur;
                if (cand >= upper_bound) break;
                if (step > 0 && !rattle_lc_probe_valid(step, c->max_probes, cand, upper_bound, cur_len)) {
                    break;
                }
                upper_bound = cand;
                int32_t nxt = c->prev4[cand];
                step++;
                if (cand + 1 < cur_len) {
                    uint32_t m = compute_match_len(c, cand, cur_end);
                    if (m >= 2 && rattle_lc_match_bounds(cur_len, cand, m, c->max_match)) {
                        uint32_t dist = cur_end - cand;
                        uint64_t w = rattle_lc_suffix_weight(m, dist);
                        uint32_t next_tok = c->tokens[cand + 1];
                        if (next_tok < LC_VOCAB) {
                            add_vote(votes, &n_votes, 128, next_tok, w, m, dist);
                            if (n_seen < 128) seen_pos[n_seen++] = cand;
                            total_hits++;
                            if (m > best_match || (m == best_match && dist < best_dist)) {
                                best_match = m;
                                best_dist = dist;
                            }
                        }
                    }
                }
                cur = nxt;
            }
        }

        /* Pass 2: 2-gram hash chain (captures short 2..3-token entity/symbol cues too) */
        if (t0 < LC_VOCAB && t1 < LC_VOCAB) {
            uint64_t b2 = rattle_lc_hash2(t0, t1);
            int32_t cur = c->head2[b2];
            uint32_t step = 0;
            uint32_t upper_bound = cur_len;
            while (cur >= 0 && step < c->max_probes) {
                uint32_t cand = (uint32_t)cur;
                if (cand >= upper_bound) break;
                if (step > 0 && !rattle_lc_probe_valid(step, c->max_probes, cand, upper_bound, cur_len)) {
                    break;
                }
                upper_bound = cand;
                int32_t nxt = c->prev2[cand];
                step++;
                if (cand + 1 < cur_len && !pos_already_seen(seen_pos, n_seen, cand)) {
                    uint32_t m = compute_match_len(c, cand, cur_end);
                    if (m >= 2 && rattle_lc_match_bounds(cur_len, cand, m, c->max_match)) {
                        uint32_t dist = cur_end - cand;
                        uint64_t w = rattle_lc_suffix_weight(m, dist);
                        uint32_t next_tok = c->tokens[cand + 1];
                        if (next_tok < LC_VOCAB) {
                            add_vote(votes, &n_votes, 128, next_tok, w, m, dist);
                            if (n_seen < 128) seen_pos[n_seen++] = cand;
                            total_hits++;
                            if (m > best_match || (m == best_match && dist < best_dist)) {
                                best_match = m;
                                best_dist = dist;
                            }
                        }
                    }
                }
                cur = nxt;
            }
        }
    }

    uint64_t total_w = 0;
    uint64_t top_w = 0;
    for (uint32_t i = 0; i < n_votes; i++) {
        total_w += votes[i].weight;
        if (votes[i].weight > top_w) top_w = votes[i].weight;
    }

    /* Rescale if total_w > 10^10 so norm_prob_ppb precondition always holds */
    uint64_t norm_div = 1;
    while (total_w / norm_div > 10000000000ULL) {
        norm_div *= 2;
    }
    uint64_t scaled_tot = (total_w > 0) ? (total_w / norm_div) : 0;
    uint64_t scaled_top = (top_w > 0) ? (top_w / norm_div) : 0;
    if (scaled_top > scaled_tot) scaled_top = scaled_tot;

    uint64_t lam_bp = rattle_lc_adaptive_lambda(best_match, scaled_top, scaled_tot);

    if (lam_bp > 0) {
        c->suffix_hits_queries++;
        if (best_dist > 8) c->long_range_hits++;
        if (best_match > c->max_match_seen) c->max_match_seen = best_match;
        if (best_dist > c->max_dist_seen) c->max_dist_seen = best_dist;
    }

    if (out_best_match) *out_best_match = best_match;
    if (out_lambda_bp)  *out_lambda_bp  = (uint32_t)lam_bp;
    if (out_hits)       *out_hits       = total_hits;
    if (out_best_dist)  *out_best_dist  = best_dist;

    /* Fast path: lam_bp == 0 -> exact passthrough of 13B CNTFLAT1 distribution */
    if (lam_bp == 0) {
        uint32_t n = base_k < out_k ? base_k : out_k;
        for (uint32_t i = 0; i < n; i++) {
            out_ids[i] = base_ids[i];
            out_probs[i] = base_probs[i];
        }
        return (int)n;
    }

    /* Merge union of base_ids and votes using Rattle-proved convex_blend_ppb */
    uint32_t merged_tok[192];
    uint64_t merged_ppb[192];
    uint32_t n_merged = 0;

    /* Convert base_probs to ppb (clamped to [0, 1e9]) */
    for (uint32_t i = 0; i < base_k && n_merged < 192; i++) {
        uint32_t tok = base_ids[i];
        if (tok >= LC_VOCAB) continue;
        double p = base_probs[i];
        if (p < 0.0) p = 0.0;
        if (p > 1.0) p = 1.0;
        uint64_t p_base_ppb = (uint64_t)(p * 1000000000.0 + 0.5);
        if (p_base_ppb > 1000000000ULL) p_base_ppb = 1000000000ULL;

        uint64_t p_ctx_ppb = 0;
        for (uint32_t j = 0; j < n_votes; j++) {
            if (votes[j].tok == tok) {
                uint64_t sw = votes[j].weight / norm_div;
                if (sw > scaled_tot) sw = scaled_tot;
                p_ctx_ppb = rattle_lc_norm_prob_ppb(sw, scaled_tot);
                break;
            }
        }
        uint64_t blended = rattle_lc_convex_blend(p_ctx_ppb, p_base_ppb, lam_bp);
        merged_tok[n_merged] = tok;
        merged_ppb[n_merged] = blended;
        n_merged++;
    }

    /* Add long-context candidates not already in base_ids */
    for (uint32_t j = 0; j < n_votes && n_merged < 192; j++) {
        uint32_t tok = votes[j].tok;
        int found = 0;
        for (uint32_t i = 0; i < n_merged; i++) {
            if (merged_tok[i] == tok) { found = 1; break; }
        }
        if (found) continue;
        uint64_t sw = votes[j].weight / norm_div;
        if (sw > scaled_tot) sw = scaled_tot;
        uint64_t p_ctx_ppb = rattle_lc_norm_prob_ppb(sw, scaled_tot);
        uint64_t blended = rattle_lc_convex_blend(p_ctx_ppb, 0ULL, lam_bp);
        merged_tok[n_merged] = tok;
        merged_ppb[n_merged] = blended;
        n_merged++;
    }

    /* Deterministic selection sort using Rattle-proved cand_strictly_better_lc */
    uint32_t keep = n_merged < out_k ? n_merged : out_k;
    for (uint32_t i = 0; i < keep; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1; j < n_merged; j++) {
            if (rattle_lc_cand_better(merged_ppb[j], merged_tok[j], merged_ppb[best], merged_tok[best])) {
                best = j;
            }
        }
        if (best != i) {
            uint32_t tt = merged_tok[i]; merged_tok[i] = merged_tok[best]; merged_tok[best] = tt;
            uint64_t tp = merged_ppb[i]; merged_ppb[i] = merged_ppb[best]; merged_ppb[best] = tp;
        }
    }

    double sum = 0.0;
    for (uint32_t i = 0; i < keep; i++) {
        out_ids[i] = merged_tok[i];
        out_probs[i] = (double)merged_ppb[i] / 1000000000.0;
        sum += out_probs[i];
    }
    if (sum > 0.0) {
        for (uint32_t i = 0; i < keep; i++) out_probs[i] /= sum;
    }
    return (int)keep;
}

void lc_stats(
    void *handle,
    uint32_t *cur_len,
    uint32_t *max_ctx,
    uint64_t *total_queries,
    uint64_t *suffix_hits_queries,
    uint64_t *long_range_hits,
    uint32_t *max_match_seen,
    uint32_t *max_dist_seen
) {
    if (!handle) return;
    LongCtx *c = (LongCtx *)handle;
    if (cur_len) *cur_len = c->len;
    if (max_ctx) *max_ctx = c->max_ctx;
    if (total_queries) *total_queries = c->total_queries;
    if (suffix_hits_queries) *suffix_hits_queries = c->suffix_hits_queries;
    if (long_range_hits) *long_range_hits = c->long_range_hits;
    if (max_match_seen) *max_match_seen = c->max_match_seen;
    if (max_dist_seen) *max_dist_seen = c->max_dist_seen;
}
