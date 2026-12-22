#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <math.h>
#include <dlfcn.h>

/* Formally proved Rattle C-ABI functions from librattle_counts13b.so */
extern uint64_t rattle_c13_validate_header(
    uint64_t header_frame_end, uint64_t vocab_size, uint64_t max_order,
    uint64_t num_blocks, uint64_t idx_pos, uint64_t file_size);
extern uint64_t rattle_c13_validate_frame(
    uint64_t depth, uint64_t frame_k, uint64_t tail_pad,
    uint64_t off, uint64_t comp_sz, uint64_t idx_pos,
    uint64_t n_words, uint64_t start_word, uint64_t low_word, uint64_t end_word);
extern uint64_t rattle_c13_bsearch_mid(uint64_t lo, uint64_t hi);
extern uint64_t rattle_c13_span_start(uint64_t lb, uint64_t prev_matches_depth, uint64_t num_blocks);
extern uint64_t rattle_c13_span_valid(uint64_t span_lo, uint64_t span_hi, uint64_t num_blocks, uint64_t max_span);
extern uint64_t rattle_c13_lex_cmp(uint64_t a, uint64_t b);
extern uint64_t rattle_c13_discounted_milli(uint64_t count, uint64_t discount_milli);
extern uint64_t rattle_c13_backoff_blend(uint64_t p_hi, uint64_t p_lo, uint64_t lam_bp);
extern uint64_t rattle_c13_cand_better(uint64_t score_a, uint64_t tok_a, uint64_t score_b, uint64_t tok_b);
extern uint64_t rattle_c13_backoff_depth(uint64_t depth);

/* libzstd.so.1 dynamic symbols */
typedef size_t (*zstd_decomp_fn)(void*, size_t, const void*, size_t);
typedef unsigned (*zstd_iserr_fn)(size_t);
typedef size_t (*zstd_find_fn)(const void*, size_t);

#define C13_SIZE_EXPECTED 78328501550ULL
#define C13_TOKENS_EXPECTED 13000000000ULL
#define C13_VOCAB 201000U
#define C13_BLOCKS 19371171ULL
#define C13_FNV64_EXPECTED 0xf7c57988cafe68e7ULL
#define C13_MAX_SPAN 512ULL
#define C13_CACHE_SLOTS 2048U

typedef struct __attribute__((packed)) {
    uint64_t off;
    uint64_t start;
    uint32_t size;
    uint32_t n;
    uint32_t k;
    uint32_t keys[9];
} IdxRec;

_Static_assert(sizeof(IdxRec) == 64, "IdxRec must be 64 bytes");

typedef struct {
    uint64_t blk_id; /* UINT64_MAX if empty */
    uint32_t n_words;
    uint32_t words[4096];
} CacheSlot;

typedef struct {
    int fd;
    uint64_t file_size;
    uint64_t idx_pos;
    uint64_t ends[9]; /* byte ends of depths 0..8 */
    void *mm_base;
    size_t mm_len;
    const IdxRec *idx;
    uint32_t uni[C13_VOCAB];
    uint32_t prior64[64];
    void *zstd_handle;
    zstd_decomp_fn z_decomp;
    zstd_iserr_fn z_iserr;
    zstd_find_fn z_find;
    CacheSlot *cache;
    uint64_t disk_reads;
    uint64_t cache_hits;
    uint64_t disk_bytes;
} C13Engine;

static int read_exact(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static uint64_t load_u64_le(const uint8_t *p) {
    uint64_t v = 0;
    memcpy(&v, p, 8);
    return v;
}
static uint32_t load_u32_le(const uint8_t *p) {
    uint32_t v = 0;
    memcpy(&v, p, 4);
    return v;
}
static double load_f64_le(const uint8_t *p) {
    double v = 0.0;
    memcpy(&v, p, 8);
    return v;
}

/* Rattle-proved lexicographic comparator: compare block record b against query (depth, q[0..depth-1]).
 * Returns 0 if rec < query, 1 if rec == query (on first depth keys), 2 if rec > query. */
static uint64_t cmp_rec_to_query(const IdxRec *r, uint32_t depth, const uint32_t *q) {
    uint64_t c = rattle_c13_lex_cmp((uint64_t)r->k, (uint64_t)depth);
    if (c != 1) return c;
    for (uint32_t i = 0; i < depth; i++) {
        c = rattle_c13_lex_cmp((uint64_t)r->keys[i], (uint64_t)q[i]);
        if (c != 1) return c;
    }
    return 1;
}

/* Decompress and cache block b at expected depth d, gated by Rattle's proved validate_frame_meta. */
static const uint32_t *load_block(C13Engine *e, uint64_t b, uint32_t d, uint32_t *out_n) {
    if (b >= C13_BLOCKS || d > 8) return NULL;
    uint32_t slot_idx = (uint32_t)((b * 11400714819323198485ULL) >> (64 - 11)) & (C13_CACHE_SLOTS - 1);
    CacheSlot *s = &e->cache[slot_idx];
    if (s->blk_id == b) {
        e->cache_hits++;
        *out_n = s->n_words;
        return s->words;
    }
    const IdxRec *r = &e->idx[b];
    uint64_t low_word = (d >= 1) ? (e->ends[d - 1] / 4ULL) : 0ULL;
    uint64_t end_word = e->ends[d] / 4ULL;
    if (!rattle_c13_validate_frame(
            (uint64_t)d, (uint64_t)r->k, (uint64_t)r->keys[8],
            r->off, (uint64_t)r->size, e->idx_pos,
            (uint64_t)r->n, r->start, low_word, end_word)) {
        return NULL;
    }
    uint8_t comp[32768];
    if (read_exact(e->fd, comp, r->size, r->off) != 0) return NULL;
    size_t dec = e->z_decomp(s->words, (size_t)r->n * 4ULL, comp, r->size);
    if (e->z_iserr(dec) || dec != (size_t)r->n * 4ULL) {
        s->blk_id = UINT64_MAX;
        return NULL;
    }
    /* Verify frame first key matches index record */
    uint32_t a = (d == 0) ? 1U : d;
    for (uint32_t i = 0; i < a; i++) {
        if (s->words[i] != r->keys[i]) {
            s->blk_id = UINT64_MAX;
            return NULL;
        }
    }
    s->blk_id = b;
    s->n_words = r->n;
    e->disk_reads++;
    e->disk_bytes += r->size;
    *out_n = r->n;
    return s->words;
}

typedef struct { uint32_t tok; uint32_t cnt; } UniPair;
static int cmp_uni_desc(const void *a, const void *b) {
    const UniPair *pa = (const UniPair *)a, *pb = (const UniPair *)b;
    if (pa->cnt != pb->cnt) return (pa->cnt < pb->cnt) ? 1 : -1;
    return (pa->tok < pb->tok) ? -1 : (pa->tok > pb->tok ? 1 : 0);
}

void *c13_open(const char *path) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || (uint64_t)st.st_size != C13_SIZE_EXPECTED) {
        close(fd);
        return NULL;
    }
    void *zh = dlopen("libzstd.so.1", RTLD_LAZY);
    if (!zh) { close(fd); return NULL; }
    zstd_decomp_fn zd = (zstd_decomp_fn)dlsym(zh, "ZSTD_decompress");
    zstd_iserr_fn ze = (zstd_iserr_fn)dlsym(zh, "ZSTD_isError");
    zstd_find_fn zf = (zstd_find_fn)dlsym(zh, "ZSTD_findFrameCompressedSize");
    if (!zd || !ze || !zf) { dlclose(zh); close(fd); return NULL; }

    uint8_t slot[512];
    if (read_exact(fd, slot, 512, 0) != 0) { dlclose(zh); close(fd); return NULL; }
    size_t hend = zf(slot, 512);
    if (ze(hend) || hend == 0 || hend > 504) { dlclose(zh); close(fd); return NULL; }
    uint8_t hdr[136];
    size_t hrc = zd(hdr, 136, slot, hend);
    if (ze(hrc) || hrc != 136) { dlclose(zh); close(fd); return NULL; }
    if (memcmp(hdr, "CNTFLAT1", 8) != 0) { dlclose(zh); close(fd); return NULL; }
    uint64_t trained = load_u64_le(hdr + 8);
    uint64_t entries = load_u64_le(hdr + 16);
    uint64_t vocab = load_u64_le(hdr + 24);
    uint64_t max_ord = load_u64_le(hdr + 32);
    double alpha = load_f64_le(hdr + 40);
    double beta = load_f64_le(hdr + 48);
    uint64_t fnv64 = load_u64_le(hdr + 128);
    if (trained != C13_TOKENS_EXPECTED || entries != C13_TOKENS_EXPECTED ||
        vocab != C13_VOCAB || max_ord != 8 || fabs(alpha - 0.1) > 1e-9 ||
        fabs(beta - 0.35) > 1e-9 || fnv64 != C13_FNV64_EXPECTED) {
        dlclose(zh); close(fd); return NULL;
    }

    uint8_t loc[24];
    if (read_exact(fd, loc, 24, C13_SIZE_EXPECTED - 24) != 0) { dlclose(zh); close(fd); return NULL; }
    uint32_t lm = load_u32_le(loc), ln = load_u32_le(loc + 4);
    uint64_t idx_pos = load_u64_le(loc + 16);
    if (lm != 0x184d2a50U || ln != 16U || memcmp(loc + 8, "CNTLOC01", 8) != 0) {
        dlclose(zh); close(fd); return NULL;
    }
    uint8_t idxhdr[24];
    if (read_exact(fd, idxhdr, 24, idx_pos) != 0) { dlclose(zh); close(fd); return NULL; }
    uint64_t num_blocks = load_u64_le(idxhdr + 16);
    if (memcmp(idxhdr + 8, "CNTIDX01", 8) != 0) { dlclose(zh); close(fd); return NULL; }

    /* Formally proved Rattle header & tail layout verification */
    if (!rattle_c13_validate_header(
            (uint64_t)hend, vocab, max_ord, num_blocks, idx_pos, C13_SIZE_EXPECTED)) {
        dlclose(zh); close(fd); return NULL;
    }

    C13Engine *e = (C13Engine *)calloc(1, sizeof(C13Engine));
    if (!e) { dlclose(zh); close(fd); return NULL; }
    e->fd = fd;
    e->file_size = C13_SIZE_EXPECTED;
    e->idx_pos = idx_pos;
    for (int i = 0; i < 9; i++) e->ends[i] = load_u64_le(hdr + 56 + i * 8);
    e->zstd_handle = zh;
    e->z_decomp = zd;
    e->z_iserr = ze;
    e->z_find = zf;

    e->cache = (CacheSlot *)malloc(sizeof(CacheSlot) * C13_CACHE_SLOTS);
    if (!e->cache) { free(e); dlclose(zh); close(fd); return NULL; }
    for (uint32_t i = 0; i < C13_CACHE_SLOTS; i++) e->cache[i].blk_id = UINT64_MAX;

    long pgsz = sysconf(_SC_PAGESIZE);
    uint64_t idx_data_off = idx_pos + 24ULL;
    uint64_t delta = idx_data_off % (uint64_t)pgsz;
    uint64_t map_off = idx_data_off - delta;
    size_t map_len = (size_t)(C13_BLOCKS * 64ULL + delta);
    void *mm = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, (off_t)map_off);
    if (mm == MAP_FAILED) {
        free(e->cache); free(e); dlclose(zh); close(fd); return NULL;
    }
    madvise(mm, map_len, MADV_RANDOM);
    e->mm_base = mm;
    e->mm_len = map_len;
    e->idx = (const IdxRec *)((const uint8_t *)mm + delta);

    /* Load unigram blocks [0, 92) */
    UniPair *pairs = (UniPair *)malloc(sizeof(UniPair) * C13_VOCAB);
    uint32_t seen = 0;
    uint64_t total_uni = 0;
    for (uint64_t b = 0; b < 92; b++) {
        uint32_t nw = 0;
        const uint32_t *w = load_block(e, b, 0, &nw);
        if (!w || (nw & 1U)) {
            free(pairs); munmap(mm, map_len); free(e->cache); free(e); dlclose(zh); close(fd); return NULL;
        }
        for (uint32_t i = 0; i < nw; i += 2) {
            uint32_t tok = w[i], cnt = w[i + 1];
            if (tok >= C13_VOCAB || cnt == 0) continue;
            e->uni[tok] = cnt;
            pairs[seen].tok = tok;
            pairs[seen].cnt = cnt;
            seen++;
            total_uni += cnt;
        }
    }
    if (total_uni != C13_TOKENS_EXPECTED) {
        free(pairs); munmap(mm, map_len); free(e->cache); free(e); dlclose(zh); close(fd); return NULL;
    }
    qsort(pairs, seen, sizeof(UniPair), cmp_uni_desc);
    for (uint32_t i = 0; i < 64 && i < seen; i++) e->prior64[i] = pairs[i].tok;
    free(pairs);
    return e;
}

void c13_close(void *handle) {
    if (!handle) return;
    C13Engine *e = (C13Engine *)handle;
    if (e->mm_base) munmap(e->mm_base, e->mm_len);
    free(e->cache);
    if (e->zstd_handle) dlclose(e->zstd_handle);
    if (e->fd >= 0) close(e->fd);
    free(e);
}

/* Binary search for exact block span [span_lo, span_hi) using Rattle's proved midpoint,
 * lexicographic comparator, boundary backup, and span width gate. */
static int find_block_span(const C13Engine *e, uint32_t depth, const uint32_t *q,
                           uint64_t *out_lo, uint64_t *out_hi) {
    /* Lower bound: first block with rec >= query */
    uint64_t lo = 0, hi = C13_BLOCKS;
    while (lo < hi) {
        uint64_t mid = rattle_c13_bsearch_mid(lo, hi);
        if (cmp_rec_to_query(&e->idx[mid], depth, q) == 0) lo = mid + 1;
        else hi = mid;
    }
    uint64_t lb = lo;
    /* Upper bound: first block with rec > query */
    lo = lb; hi = C13_BLOCKS;
    while (lo < hi) {
        uint64_t mid = rattle_c13_bsearch_mid(lo, hi);
        if (cmp_rec_to_query(&e->idx[mid], depth, q) <= 1) lo = mid + 1;
        else hi = mid;
    }
    uint64_t ub = lo;
    uint64_t prev_match = (lb > 0 && e->idx[lb - 1].k == depth) ? 1ULL : 0ULL;
    uint64_t span_lo = rattle_c13_span_start(lb, prev_match, C13_BLOCKS);
    if (!rattle_c13_span_valid(span_lo, ub, C13_BLOCKS, C13_MAX_SPAN)) {
        return -1;
    }
    *out_lo = span_lo;
    *out_hi = ub;
    return 0;
}

/* Query highest matching order <= 8 and return deterministic top-K candidates + discounted
 * probability scores (in parts-per-billion 0..1e9), calling Rattle proved kernels on every step. */
int c13_predict_topk(
    void *handle,
    const uint32_t *ctx_chron, /* chronological context tokens */
    uint32_t ctx_len,
    uint32_t top_k,
    uint32_t *out_ids,
    double *out_probs,
    uint32_t *out_depth,
    uint64_t *out_total_count,
    uint32_t *out_distinct
) {
    if (!handle || !out_ids || !out_probs || top_k == 0 || top_k > 64) return -1;
    C13Engine *e = (C13Engine *)handle;
    uint32_t max_d = ctx_len > 8 ? 8 : ctx_len;
    uint32_t q[8];
    for (uint32_t i = 0; i < max_d; i++) {
        q[i] = ctx_chron[ctx_len - 1 - i]; /* reversed context: q[0] = most recent token */
    }

    uint32_t top_tok[64];
    uint64_t top_cnt[64];
    uint64_t top_score[64];

    uint32_t d = max_d;
    while (d > 0) {
        uint64_t slo = 0, shi = 0;
        if (find_block_span(e, d, q, &slo, &shi) == 0 && slo < shi) {
            uint32_t k_found = 0;
            uint64_t total_c = 0;
            uint32_t distinct_c = 0;
            uint32_t stride = d + 2;

            for (uint64_t b = slo; b < shi; b++) {
                uint32_t nw = 0;
                const uint32_t *w = load_block(e, b, d, &nw);
                if (!w) continue;
                uint32_t nrec = nw / stride;
                for (uint32_t i = 0; i < nrec; i++) {
                    const uint32_t *rec = w + (size_t)i * stride;
                    int match = 1;
                    for (uint32_t j = 0; j < d; j++) {
                        if (rec[j] != q[j]) { match = 0; break; }
                    }
                    if (!match) {
                        if (distinct_c > 0) goto done_scan; /* sorted group ended */
                        continue;
                    }
                    uint32_t ntok = rec[d];
                    uint32_t cnt = rec[d + 1];
                    if (ntok >= C13_VOCAB || cnt == 0) continue;
                    total_c += cnt;
                    distinct_c++;

                    /* Rattle-proved absolute discounting (beta = 0.35 -> 350 milli) */
                    uint64_t disc = rattle_c13_discounted_milli((uint64_t)cnt, 350ULL);
                    /* Insert into sorted top-K via Rattle-proved deterministic tie-breaker */
                    if (k_found < top_k) {
                        uint32_t pos = k_found++;
                        while (pos > 0 && rattle_c13_cand_better(disc, ntok, top_score[pos - 1], top_tok[pos - 1])) {
                            top_score[pos] = top_score[pos - 1];
                            top_tok[pos] = top_tok[pos - 1];
                            top_cnt[pos] = top_cnt[pos - 1];
                            pos--;
                        }
                        top_score[pos] = disc;
                        top_tok[pos] = ntok;
                        top_cnt[pos] = cnt;
                    } else if (rattle_c13_cand_better(disc, ntok, top_score[top_k - 1], top_tok[top_k - 1])) {
                        uint32_t pos = top_k - 1;
                        while (pos > 0 && rattle_c13_cand_better(disc, ntok, top_score[pos - 1], top_tok[pos - 1])) {
                            top_score[pos] = top_score[pos - 1];
                            top_tok[pos] = top_tok[pos - 1];
                            top_cnt[pos] = top_cnt[pos - 1];
                            pos--;
                        }
                        top_score[pos] = disc;
                        top_tok[pos] = ntok;
                        top_cnt[pos] = cnt;
                    }
                }
            }
        done_scan:
            if (distinct_c > 0 && total_c > 0 && k_found > 0) {
                /* Compute exact absolute-discounted + unigram backoff blend via Rattle backoff_blend_bp */
                uint64_t total_milli = total_c * 1000ULL;
                uint64_t disc_mass = (uint64_t)distinct_c * 350ULL;
                uint64_t lam_bp = (disc_mass < total_milli)
                    ? ((total_milli - disc_mass) * 10000ULL) / total_milli
                    : 5000ULL;
                if (lam_bp > 10000ULL) lam_bp = 10000ULL;

                double sum_p = 0.0;
                for (uint32_t i = 0; i < k_found; i++) {
                    uint64_t p_hi_ppb = (top_score[i] * 1000000000ULL) / total_milli;
                    if (p_hi_ppb > 1000000000ULL) p_hi_ppb = 1000000000ULL;
                    uint64_t p_lo_ppb = ((uint64_t)e->uni[top_tok[i]] * 1000000000ULL) / C13_TOKENS_EXPECTED;
                    if (p_lo_ppb > 1000000000ULL) p_lo_ppb = 1000000000ULL;
                    uint64_t blended = rattle_c13_backoff_blend(p_hi_ppb, p_lo_ppb, lam_bp);
                    out_ids[i] = top_tok[i];
                    out_probs[i] = (double)blended * 1e-9;
                    sum_p += out_probs[i];
                }
                if (sum_p > 0.0) {
                    for (uint32_t i = 0; i < k_found; i++) out_probs[i] /= sum_p;
                }
                if (out_depth) *out_depth = d;
                if (out_total_count) *out_total_count = total_c;
                if (out_distinct) *out_distinct = distinct_c;
                return (int)k_found;
            }
        }
        d = (uint32_t)rattle_c13_backoff_depth((uint64_t)d);
    }

    /* Depth 0 unigram fallback */
    double sum_u = 0.0;
    for (uint32_t i = 0; i < top_k; i++) {
        out_ids[i] = e->prior64[i];
        out_probs[i] = (double)e->uni[e->prior64[i]] / (double)C13_TOKENS_EXPECTED;
        sum_u += out_probs[i];
    }
    if (sum_u > 0.0) {
        for (uint32_t i = 0; i < top_k; i++) out_probs[i] /= sum_u;
    }
    if (out_depth) *out_depth = 0;
    if (out_total_count) *out_total_count = C13_TOKENS_EXPECTED;
    if (out_distinct) *out_distinct = 186792;
    return (int)top_k;
}

void c13_stats(void *handle, uint64_t *disk_reads, uint64_t *cache_hits, uint64_t *disk_bytes) {
    if (!handle) return;
    C13Engine *e = (C13Engine *)handle;
    if (disk_reads) *disk_reads = e->disk_reads;
    if (cache_hits) *cache_hits = e->cache_hits;
    if (disk_bytes) *disk_bytes = e->disk_bytes;
}
