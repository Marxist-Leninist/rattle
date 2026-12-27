// SPDX-License-Identifier: Apache-2.0
// Formally-Gated Multi-Threaded AVX2 + FMA + F16C + Saturation-Free Q8_0 CPU Inference Engine
// for AGILLM-3 700M v21 (+ Mix25 Simplex Refiner & Sparse Chat Rows).
//
// Every shape/alignment, Q8_0 saturation/overflow bound, lock-free thread shard, KV-cache bound,
// and buffer non-aliasing contract is checked at runtime against `rattle_700m_infer_proved.so`
// (compiled with Pure-Rattle `-O3 --no-fallback`, ZERO `--unproved`, ZERO global axioms).
//
// Modes:
//   0 = Exact FP32 AVX2+FMA (bitwise-level parity, exact ReLU zero-skip column-major ff.2)
//   1 = F16C FP16 AVX2+FMA  (2.0x DRAM reduction, hardware _mm256_cvtph_ps, exact ReLU zero-skip)
//   2 = Saturation-Free Q8_0 Group-128 AVX2 INT8 (3.8x DRAM reduction, vpabsb+vpsignb+vpmaddubsw+vpmaddwd)

#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define R700_N_LAYERS 24
#define R700_D_MODEL  1024
#define R700_N_HEADS  16
#define R700_HEAD_DIM 64
#define R700_U_DIM    128
#define R700_D_FF     4096
#define R700_Q8_GRP   128
#define R700_MAX_SEQ_CAP 512

// Proved Pure-Rattle gate function pointers
typedef int64_t (*fn_verify_gemv_shape_t)(int64_t rows, int64_t cols, int64_t n_threads, int64_t mode);
typedef int64_t (*fn_verify_q8_bounds_t)(int64_t cols, int64_t max_abs_w, int64_t max_abs_x);
typedef int64_t (*fn_thread_slice_t)(int64_t rows, int64_t n_threads, int64_t tid, int64_t *out_bounds);
typedef int64_t (*fn_verify_kv_write_t)(int64_t layer, int64_t kv_pos, int64_t n_new, int64_t max_seq, int64_t max_layers);
typedef int64_t (*fn_verify_disjoint_t)(int64_t w_ptr, int64_t w_bytes, int64_t x_ptr, int64_t x_bytes, int64_t y_ptr, int64_t y_bytes);
typedef int64_t (*fn_selfopt_select_t)(int64_t n_cands, const int64_t *gate_ok, const int64_t *median_ns);
typedef int64_t (*fn_selfopt_admit_t)(int64_t winner_idx, int64_t winner_gate_ok, int64_t winner_ns, int64_t baseline_ns);
typedef int64_t (*fn_spec_width_t)(int64_t avail, int64_t left);
typedef int64_t (*fn_spec_accept_t)(int64_t p0, int64_t p1, int64_t p2, int64_t d0, int64_t d1, int64_t d2);
typedef int64_t (*fn_spec_keep_t)(int64_t prior, int64_t take, int64_t width, int64_t max_seq);
typedef int64_t (*fn_verify_kv_rollback_t)(int64_t cur_len, int64_t keep_len, int64_t max_seq);
typedef int64_t (*fn_verify_ff2_overlay_t)(int64_t rank, int64_t d_ff, int64_t d_model);
typedef int64_t (*fn_verify_prefix_reuse_t)(int64_t cached_len, int64_t lcp_len, int64_t new_prompt_len, int64_t max_seq);
typedef int64_t (*fn_verify_chat_mask_t)(int64_t think_start, int64_t think_end, int64_t vocab);

typedef struct {
    void *dl;
    fn_verify_gemv_shape_t   verify_gemv_shape;
    fn_verify_q8_bounds_t    verify_q8_bounds;
    fn_thread_slice_t        thread_slice;
    fn_verify_kv_write_t     verify_kv_write;
    fn_verify_disjoint_t     verify_disjoint;
    fn_selfopt_select_t      selfopt_select;
    fn_selfopt_admit_t       selfopt_admit;
    fn_spec_width_t          spec_width;
    fn_spec_accept_t         spec_accept;
    fn_spec_keep_t           spec_keep;
    fn_verify_kv_rollback_t  verify_kv_rollback;
    fn_verify_ff2_overlay_t  verify_ff2_overlay;
    fn_verify_prefix_reuse_t verify_prefix_reuse;
    fn_verify_chat_mask_t    verify_chat_mask;
    int initialized;
} RattleGates;

static RattleGates g_gates = {0};

static void *aligned_alloc64(size_t nbytes) {
    void *p = NULL;
    size_t sz = (nbytes < 64) ? 64 : ((nbytes + 63) & ~(size_t)63);
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    return p;
}

int rattle_700m_init_gates(const char *proved_so_path) {
    if (g_gates.initialized) return 0;
    if (!proved_so_path) return -1;
    void *h = dlopen(proved_so_path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "[rattle_700m_avx2] dlopen(%s) failed: %s\n", proved_so_path, dlerror());
        return -2;
    }
    g_gates.dl = h;
    g_gates.verify_gemv_shape   = (fn_verify_gemv_shape_t)dlsym(h, "rattle_700m_verify_gemv_shape");
    g_gates.verify_q8_bounds    = (fn_verify_q8_bounds_t)dlsym(h, "rattle_700m_verify_q8_bounds");
    g_gates.thread_slice        = (fn_thread_slice_t)dlsym(h, "rattle_700m_thread_slice");
    g_gates.verify_kv_write     = (fn_verify_kv_write_t)dlsym(h, "rattle_700m_verify_kv_write");
    g_gates.verify_disjoint     = (fn_verify_disjoint_t)dlsym(h, "rattle_700m_verify_disjoint");
    g_gates.selfopt_select      = (fn_selfopt_select_t)dlsym(h, "rattle_700m_selfopt_select");
    g_gates.selfopt_admit       = (fn_selfopt_admit_t)dlsym(h, "rattle_700m_selfopt_admit_winner");
    g_gates.spec_width          = (fn_spec_width_t)dlsym(h, "rattle_700m_spec_width");
    g_gates.spec_accept         = (fn_spec_accept_t)dlsym(h, "rattle_700m_spec_accept");
    g_gates.spec_keep           = (fn_spec_keep_t)dlsym(h, "rattle_700m_spec_keep");
    g_gates.verify_kv_rollback  = (fn_verify_kv_rollback_t)dlsym(h, "rattle_700m_verify_kv_rollback");
    g_gates.verify_ff2_overlay  = (fn_verify_ff2_overlay_t)dlsym(h, "rattle_700m_verify_ff2_overlay");
    g_gates.verify_prefix_reuse = (fn_verify_prefix_reuse_t)dlsym(h, "rattle_700m_verify_prefix_reuse");
    g_gates.verify_chat_mask    = (fn_verify_chat_mask_t)dlsym(h, "rattle_700m_verify_chat_mask");
    if (!g_gates.verify_gemv_shape || !g_gates.verify_q8_bounds || !g_gates.thread_slice ||
        !g_gates.verify_kv_write || !g_gates.verify_disjoint || !g_gates.selfopt_select ||
        !g_gates.selfopt_admit || !g_gates.spec_width || !g_gates.spec_accept ||
        !g_gates.spec_keep || !g_gates.verify_kv_rollback || !g_gates.verify_ff2_overlay ||
        !g_gates.verify_prefix_reuse || !g_gates.verify_chat_mask) {
        fprintf(stderr, "[rattle_700m_avx2] missing proved Rattle symbol in %s\n", proved_so_path);
        return -3;
    }
    g_gates.initialized = 1;
    return 0;
}

// ============================================================================
// Low-level AVX2 + FMA + F16C + Q8_0 Math Primitives
// ============================================================================

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline void layernorm_1024(const float *x, const float *gamma, const float *beta, float *out) {
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    for (int i = 0; i < R700_D_MODEL; i += 8) {
        s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm_loadu_ps(x + i)));
        s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4)));
    }
    __m256d s = _mm256_add_pd(s0, s1);
    double sd[4];
    _mm256_storeu_pd(sd, s);
    double mean = (sd[0] + sd[1] + sd[2] + sd[3]) * (1.0 / (double)R700_D_MODEL);

    __m256d vmean = _mm256_set1_pd(mean);
    __m256d v0 = _mm256_setzero_pd();
    __m256d v1 = _mm256_setzero_pd();
    for (int i = 0; i < R700_D_MODEL; i += 8) {
        __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(x + i)), vmean);
        __m256d d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(x + i + 4)), vmean);
        v0 = _mm256_fmadd_pd(d0, d0, v0);
        v1 = _mm256_fmadd_pd(d1, d1, v1);
    }
    __m256d vtot = _mm256_add_pd(v0, v1);
    double vd[4];
    _mm256_storeu_pd(vd, vtot);
    double var = (vd[0] + vd[1] + vd[2] + vd[3]) * (1.0 / (double)R700_D_MODEL);

    float mu = (float)mean;
    float inv_std = (float)(1.0 / sqrt(var + 1e-5));
    __m256 vmu = _mm256_set1_ps(mu);
    __m256 vinv = _mm256_set1_ps(inv_std);
    for (int i = 0; i < R700_D_MODEL; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vg = _mm256_loadu_ps(gamma + i);
        __m256 vb = _mm256_loadu_ps(beta + i);
        __m256 vn = _mm256_mul_ps(_mm256_sub_ps(vx, vmu), vinv);
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(vn, vg, vb));
    }
}

// Quantize float vector x[0..K-1] into group-128 symmetric Q8_0 (values strictly in [-127, 127]).
// Returns max(|xq|) (always <= 127). Fully AVX2 vectorized.
static int quantize_vec_q8_g128(const float *x, int K, int8_t *xq, float *x_scales) {
    int n_grp = K / R700_Q8_GRP;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i vmin127 = _mm256_set1_epi32(-127);
    const __m256i vmax127 = _mm256_set1_epi32(127);
    __m256i vmax_abs_b = _mm256_setzero_si256();

    for (int g = 0; g < n_grp; g++) {
        const float *xg = x + g * R700_Q8_GRP;
        int8_t *qg = xq + g * R700_Q8_GRP;
        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < R700_Q8_GRP; i += 8) {
            __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xg + i));
            vmax = _mm256_max_ps(vmax, v);
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float amax = _mm_cvtss_f32(m128);

        if (amax < 1e-30f) {
            x_scales[g] = 0.0f;
            memset(qg, 0, R700_Q8_GRP);
        } else {
            x_scales[g] = amax / 127.0f;
            __m256 vinv = _mm256_set1_ps(127.0f / amax);
            for (int i = 0; i < R700_Q8_GRP; i += 32) {
                __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xg + i +  0), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xg + i +  8), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xg + i + 16), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xg + i + 24), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                i0 = _mm256_min_epi32(vmax127, _mm256_max_epi32(vmin127, i0));
                i1 = _mm256_min_epi32(vmax127, _mm256_max_epi32(vmin127, i1));
                i2 = _mm256_min_epi32(vmax127, _mm256_max_epi32(vmin127, i2));
                i3 = _mm256_min_epi32(vmax127, _mm256_max_epi32(vmin127, i3));
                __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                __m256i q32 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
                _mm256_storeu_si256((__m256i *)(qg + i), q32);
                vmax_abs_b = _mm256_max_epu8(vmax_abs_b, _mm256_abs_epi8(q32));
            }
        }
    }
    uint8_t mb[32];
    _mm256_storeu_si256((__m256i *)mb, vmax_abs_b);
    int max_abs_q = 0;
    for (int i = 0; i < 32; i++) if (mb[i] > max_abs_q) max_abs_q = mb[i];
    return max_abs_q;
}

// Fast AVX2 ReLU > 0 sparsity scanner (skips 8 zeros per cycle via movemask_ps)
static inline int collect_relu_nz_4096(const float *buf_ff, int *nz_idx, float *nz_val) {
    int nnz = 0;
    const __m256 vzero = _mm256_setzero_ps();
    for (int k = 0; k < R700_D_FF; k += 8) {
        __m256 v = _mm256_loadu_ps(buf_ff + k);
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, vzero, _CMP_GT_OQ));
        while (mask) {
            int bit = __builtin_ctz(mask);
            nz_idx[nnz] = k + bit;
            nz_val[nnz] = buf_ff[k + bit];
            nnz++;
            mask &= mask - 1;
        }
    }
    return nnz;
}

// ============================================================================
// Packed Matrix Storage (supports FP32 / F16C / Q8_0 Group-128)
// ============================================================================

typedef struct {
    int rows;
    int cols;
    int mode;        // 0=FP32, 1=F16C, 2=Q8_0_G128
    size_t w_bytes;
    float    *w_fp32;   // [rows * cols]
    uint16_t *w_f16;    // [rows * cols]
    int8_t   *w_q8;     // [rows * cols]
    float    *w_scales; // [rows * (cols / 128)]
    float    *bias;     // [rows] or NULL
} PackedLinear;

// Column-major storage for ff.2 [4096, 1024] enabling exact ReLU zero-skipping
typedef struct {
    int rows;        // 1024 (output dim)
    int cols;        // 4096 (input dim = ReLU hidden dim)
    int mode;        // 0=FP32, 1=F16C, 2=Q8_0 per-column
    size_t w_bytes;
    float    *w_fp32;     // [cols * rows] (col-major: col k at k*rows + r)
    uint16_t *w_f16;      // [cols * rows]
    int8_t   *w_q8;       // [cols * rows]
    float    *col_scales; // [cols]
    float    *bias;       // [rows]
} PackedColMajorFF2;

static void free_packed_linear(PackedLinear *m) {
    free(m->w_fp32);   m->w_fp32 = NULL;
    free(m->w_f16);    m->w_f16 = NULL;
    free(m->w_q8);     m->w_q8 = NULL;
    free(m->w_scales); m->w_scales = NULL;
    free(m->bias);     m->bias = NULL;
}

static void free_packed_ff2(PackedColMajorFF2 *m) {
    free(m->w_fp32);     m->w_fp32 = NULL;
    free(m->w_f16);      m->w_f16 = NULL;
    free(m->w_q8);       m->w_q8 = NULL;
    free(m->col_scales); m->col_scales = NULL;
    free(m->bias);       m->bias = NULL;
}

static int pack_linear(PackedLinear *m, const float *src_w, const float *src_b,
                       int rows, int cols, int mode, int n_threads) {
    if (!g_gates.initialized) return -1;
    if (g_gates.verify_gemv_shape(rows, cols, n_threads, mode) != 1) return -2;
    memset(m, 0, sizeof(*m));
    m->rows = rows;
    m->cols = cols;
    m->mode = mode;

    if (src_b) {
        m->bias = (float *)aligned_alloc64((size_t)rows * sizeof(float));
        if (!m->bias) return -3;
        memcpy(m->bias, src_b, (size_t)rows * sizeof(float));
    }

    if (mode == 0) {
        m->w_bytes = (size_t)rows * (size_t)cols * sizeof(float);
        m->w_fp32 = (float *)aligned_alloc64(m->w_bytes);
        if (!m->w_fp32) return -3;
        // NUMA first-touch matching inference thread slicing
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = omp_get_thread_num();
            int64_t b[2] = {0, 0};
            if (g_gates.thread_slice(rows, n_threads, tid, b) == 1) {
                for (int64_t r = b[0]; r < b[1]; r++) {
                    memcpy(m->w_fp32 + r * cols, src_w + r * cols, (size_t)cols * sizeof(float));
                }
            }
        }
    } else if (mode == 1) {
        m->w_bytes = (size_t)rows * (size_t)cols * sizeof(uint16_t);
        m->w_f16 = (uint16_t *)aligned_alloc64(m->w_bytes);
        if (!m->w_f16) return -3;
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = omp_get_thread_num();
            int64_t b[2] = {0, 0};
            if (g_gates.thread_slice(rows, n_threads, tid, b) == 1) {
                for (int64_t r = b[0]; r < b[1]; r++) {
                    const float *sr = src_w + r * cols;
                    uint16_t *dr = m->w_f16 + r * cols;
                    for (int k = 0; k < cols; k += 8) {
                        __m256 vf = _mm256_loadu_ps(sr + k);
                        __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                        _mm_storeu_si128((__m128i *)(dr + k), vh);
                    }
                }
            }
        }
    } else if (mode == 2) {
        if ((cols % R700_Q8_GRP) != 0) return -4;
        int n_grp = cols / R700_Q8_GRP;
        m->w_bytes = (size_t)rows * (size_t)cols * sizeof(int8_t);
        m->w_q8 = (int8_t *)aligned_alloc64(m->w_bytes);
        m->w_scales = (float *)aligned_alloc64((size_t)rows * (size_t)n_grp * sizeof(float));
        if (!m->w_q8 || !m->w_scales) return -3;
        int global_max_q = 0;
        #pragma omp parallel num_threads(n_threads) reduction(max:global_max_q)
        {
            int tid = omp_get_thread_num();
            int64_t b[2] = {0, 0};
            if (g_gates.thread_slice(rows, n_threads, tid, b) == 1) {
                for (int64_t r = b[0]; r < b[1]; r++) {
                    int mq = quantize_vec_q8_g128(
                        src_w + r * cols, cols,
                        m->w_q8 + r * cols,
                        m->w_scales + r * n_grp
                    );
                    if (mq > global_max_q) global_max_q = mq;
                }
            }
        }
        if (g_gates.verify_q8_bounds(cols, global_max_q, 127) != 1) return -5;
    } else {
        return -6;
    }
    return 0;
}

// Pack ff.2 weight [1024, 4096] (row-major from PyTorch) into column-major [4096, 1024]
static int pack_colmajor_ff2(PackedColMajorFF2 *m, const float *src_w_rowmajor,
                             const float *src_b, int rows, int cols, int mode, int n_threads) {
    if (!g_gates.initialized) return -1;
    if (g_gates.verify_gemv_shape(rows, cols, n_threads, mode) != 1) return -2;
    memset(m, 0, sizeof(*m));
    m->rows = rows; // 1024
    m->cols = cols; // 4096
    m->mode = mode;

    m->bias = (float *)aligned_alloc64((size_t)rows * sizeof(float));
    if (!m->bias) return -3;
    memcpy(m->bias, src_b, (size_t)rows * sizeof(float));

    if (mode == 0) {
        m->w_bytes = (size_t)cols * (size_t)rows * sizeof(float);
        m->w_fp32 = (float *)aligned_alloc64(m->w_bytes);
        if (!m->w_fp32) return -3;
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int k = 0; k < cols; k++) {
            float *dst = m->w_fp32 + (size_t)k * rows;
            for (int r = 0; r < rows; r++) {
                dst[r] = src_w_rowmajor[(size_t)r * cols + k];
            }
        }
    } else if (mode == 1) {
        m->w_bytes = (size_t)cols * (size_t)rows * sizeof(uint16_t);
        m->w_f16 = (uint16_t *)aligned_alloc64(m->w_bytes);
        if (!m->w_f16) return -3;
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int k = 0; k < cols; k++) {
            float col_tmp[R700_D_MODEL];
            for (int r = 0; r < rows; r++) col_tmp[r] = src_w_rowmajor[(size_t)r * cols + k];
            uint16_t *dst = m->w_f16 + (size_t)k * rows;
            for (int r = 0; r < rows; r += 8) {
                __m256 vf = _mm256_loadu_ps(col_tmp + r);
                _mm_storeu_si128((__m128i *)(dst + r),
                                 _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            }
        }
    } else if (mode == 2) {
        m->w_bytes = (size_t)cols * (size_t)rows * sizeof(int8_t);
        m->w_q8 = (int8_t *)aligned_alloc64(m->w_bytes);
        m->col_scales = (float *)aligned_alloc64((size_t)cols * sizeof(float));
        if (!m->w_q8 || !m->col_scales) return -3;
        int global_max_q = 0;
        #pragma omp parallel for num_threads(n_threads) schedule(static) reduction(max:global_max_q)
        for (int k = 0; k < cols; k++) {
            float amax = 0.0f;
            for (int r = 0; r < rows; r++) {
                float a = fabsf(src_w_rowmajor[(size_t)r * cols + k]);
                if (a > amax) amax = a;
            }
            int8_t *dst = m->w_q8 + (size_t)k * rows;
            if (amax < 1e-30f) {
                m->col_scales[k] = 0.0f;
                memset(dst, 0, (size_t)rows);
            } else {
                m->col_scales[k] = amax / 127.0f;
                float inv = 127.0f / amax;
                for (int r = 0; r < rows; r++) {
                    int q = (int)lrintf(src_w_rowmajor[(size_t)r * cols + k] * inv);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    dst[r] = (int8_t)q;
                    int aq = q < 0 ? -q : q;
                    if (aq > global_max_q) global_max_q = aq;
                }
            }
        }
        if (g_gates.verify_q8_bounds(rows, global_max_q, 127) != 1) return -5;
    } else {
        return -6;
    }
    return 0;
}

// ============================================================================
// Thread-Slice GEMV (B=1) and Prefill GEMM (B>1) Kernels
// ============================================================================

static void gemv_slice_fp32(const PackedLinear *m, const float *x, float *y,
                            int64_t r0, int64_t r1, int add_res, int do_relu) {
    const int K = m->cols;
    const float *bias = m->bias;
    int64_t r = r0;
    for (; r + 3 < r1; r += 4) {
        const float *w0 = m->w_fp32 + (size_t)(r + 0) * K;
        const float *w1 = m->w_fp32 + (size_t)(r + 1) * K;
        const float *w2 = m->w_fp32 + (size_t)(r + 2) * K;
        const float *w3 = m->w_fp32 + (size_t)(r + 3) * K;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (int k = 0; k < K; k += 8) {
            __m256 vx = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), vx, a3);
        }
        float v[4] = { hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3) };
        for (int u = 0; u < 4; u++) {
            float val = v[u] + (bias ? bias[r + u] : 0.0f);
            if (do_relu && val < 0.0f) val = 0.0f;
            if (add_res) y[r + u] += val; else y[r + u] = val;
        }
    }
    for (; r < r1; r++) {
        const float *w0 = m->w_fp32 + (size_t)r * K;
        __m256 a0 = _mm256_setzero_ps();
        for (int k = 0; k < K; k += 8) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), _mm256_loadu_ps(x + k), a0);
        }
        float val = hsum256_ps(a0) + (bias ? bias[r] : 0.0f);
        if (do_relu && val < 0.0f) val = 0.0f;
        if (add_res) y[r] += val; else y[r] = val;
    }
}

static void gemv_slice_f16c(const PackedLinear *m, const float *x, float *y,
                            int64_t r0, int64_t r1, int add_res, int do_relu) {
    const int K = m->cols;
    const float *bias = m->bias;
    int64_t r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint16_t *w0 = m->w_f16 + (size_t)(r + 0) * K;
        const uint16_t *w1 = m->w_f16 + (size_t)(r + 1) * K;
        const uint16_t *w2 = m->w_f16 + (size_t)(r + 2) * K;
        const uint16_t *w3 = m->w_f16 + (size_t)(r + 3) * K;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (int k = 0; k < K; k += 8) {
            __m256 vx = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + k))), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + k))), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + k))), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w3 + k))), vx, a3);
        }
        float v[4] = { hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3) };
        for (int u = 0; u < 4; u++) {
            float val = v[u] + (bias ? bias[r + u] : 0.0f);
            if (do_relu && val < 0.0f) val = 0.0f;
            if (add_res) y[r + u] += val; else y[r + u] = val;
        }
    }
    for (; r < r1; r++) {
        const uint16_t *w0 = m->w_f16 + (size_t)r * K;
        __m256 a0 = _mm256_setzero_ps();
        for (int k = 0; k < K; k += 8) {
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + k))),
                                 _mm256_loadu_ps(x + k), a0);
        }
        float val = hsum256_ps(a0) + (bias ? bias[r] : 0.0f);
        if (do_relu && val < 0.0f) val = 0.0f;
        if (add_res) y[r] += val; else y[r] = val;
    }
}

// Formally proved saturation-free AVX2 Q8_0 Group-128 GEMV:
// vpabsb(|w|) in [0,127] + vpsignb(x, w) in [-127,127] => vpmaddubsw max 32258 < 32768 (ZERO SAT!)
static void gemv_slice_q8(const PackedLinear *m, const int8_t *xq, const float *x_scales,
                          float *y, int64_t r0, int64_t r1, int add_res, int do_relu) {
    const int K = m->cols;
    const int n_grp = K / R700_Q8_GRP;
    const float *bias = m->bias;
    const __m256i ones16 = _mm256_set1_epi16(1);
    int64_t r = r0;

    for (; r + 3 < r1; r += 4) {
        const int8_t *w0 = m->w_q8 + (size_t)(r + 0) * K;
        const int8_t *w1 = m->w_q8 + (size_t)(r + 1) * K;
        const int8_t *w2 = m->w_q8 + (size_t)(r + 2) * K;
        const int8_t *w3 = m->w_q8 + (size_t)(r + 3) * K;
        const float *s0 = m->w_scales + (size_t)(r + 0) * n_grp;
        const float *s1 = m->w_scales + (size_t)(r + 1) * n_grp;
        const float *s2 = m->w_scales + (size_t)(r + 2) * n_grp;
        const float *s3 = m->w_scales + (size_t)(r + 3) * n_grp;

        __m128 accf = _mm_setzero_ps();
        for (int g = 0; g < n_grp; g++) {
            int base = g * R700_Q8_GRP;
            __m256i i0 = _mm256_setzero_si256();
            __m256i i1 = _mm256_setzero_si256();
            __m256i i2 = _mm256_setzero_si256();
            __m256i i3 = _mm256_setzero_si256();

            for (int off = 0; off < R700_Q8_GRP; off += 32) {
                __m256i vx = _mm256_loadu_si256((const __m256i *)(xq + base + off));

                __m256i vw0 = _mm256_loadu_si256((const __m256i *)(w0 + base + off));
                __m256i p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw0), _mm256_sign_epi8(vx, vw0));
                i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(p0, ones16));

                __m256i vw1 = _mm256_loadu_si256((const __m256i *)(w1 + base + off));
                __m256i p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw1), _mm256_sign_epi8(vx, vw1));
                i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(p1, ones16));

                __m256i vw2 = _mm256_loadu_si256((const __m256i *)(w2 + base + off));
                __m256i p2 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw2), _mm256_sign_epi8(vx, vw2));
                i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(p2, ones16));

                __m256i vw3 = _mm256_loadu_si256((const __m256i *)(w3 + base + off));
                __m256i p3 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw3), _mm256_sign_epi8(vx, vw3));
                i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(p3, ones16));
            }
            // 4-way SIMD horizontal reduction -> 4 floats in 5 instructions
            __m256i h01 = _mm256_hadd_epi32(i0, i1);
            __m256i h23 = _mm256_hadd_epi32(i2, i3);
            __m256i h0123 = _mm256_hadd_epi32(h01, h23);
            __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123),
                                         _mm256_extracti128_si256(h0123, 1));
            __m128 f4 = _mm_cvtepi32_ps(sum4);
            __m128 sc4 = _mm_mul_ps(_mm_set_ps(s3[g], s2[g], s1[g], s0[g]),
                                    _mm_set1_ps(x_scales[g]));
            accf = _mm_fmadd_ps(f4, sc4, accf);
        }
        float v[4];
        _mm_storeu_ps(v, accf);
        for (int u = 0; u < 4; u++) {
            float val = v[u] + (bias ? bias[r + u] : 0.0f);
            if (do_relu && val < 0.0f) val = 0.0f;
            if (add_res) y[r + u] += val; else y[r + u] = val;
        }
    }

    for (; r < r1; r++) {
        const int8_t *w0 = m->w_q8 + (size_t)r * K;
        const float *s0 = m->w_scales + (size_t)r * n_grp;
        float acc = 0.0f;
        for (int g = 0; g < n_grp; g++) {
            int base = g * R700_Q8_GRP;
            __m256i i0 = _mm256_setzero_si256();
            for (int off = 0; off < R700_Q8_GRP; off += 32) {
                __m256i vx = _mm256_loadu_si256((const __m256i *)(xq + base + off));
                __m256i vw = _mm256_loadu_si256((const __m256i *)(w0 + base + off));
                __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(vw), _mm256_sign_epi8(vx, vw));
                i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(p, ones16));
            }
            acc += (float)hsum256_epi32(i0) * (s0[g] * x_scales[g]);
        }
        float val = acc + (bias ? bias[r] : 0.0f);
        if (do_relu && val < 0.0f) val = 0.0f;
        if (add_res) y[r] += val; else y[r] = val;
    }
}

// Prefill GEMM (B > 1): reads each weight row ONCE from DRAM and dots against all B tokens!
static void gemm_batch_slice(const PackedLinear *m, const float *X, const int8_t *Xq,
                             const float *X_scales, float *Y, int B,
                             int64_t r0, int64_t r1, int add_res, int do_relu) {
    const int K = m->cols;
    const int M = m->rows;
    const float *bias = m->bias;

    if (m->mode == 0 || m->mode == 1) {
        float w_buf[R700_D_FF]; // max K = 4096 -> 16 KB on stack
        for (int64_t r = r0; r < r1; r++) {
            const float *wr;
            if (m->mode == 0) {
                wr = m->w_fp32 + (size_t)r * K;
            } else {
                const uint16_t *wh = m->w_f16 + (size_t)r * K;
                for (int k = 0; k < K; k += 8) {
                    _mm256_storeu_ps(w_buf + k, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wh + k))));
                }
                wr = w_buf;
            }
            float br = bias ? bias[r] : 0.0f;
            int b = 0;
            for (; b + 3 < B; b += 4) {
                const float *x0 = X + (size_t)(b + 0) * K;
                const float *x1 = X + (size_t)(b + 1) * K;
                const float *x2 = X + (size_t)(b + 2) * K;
                const float *x3 = X + (size_t)(b + 3) * K;
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                for (int k = 0; k < K; k += 8) {
                    __m256 vw = _mm256_loadu_ps(wr + k);
                    a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + k), a0);
                    a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + k), a1);
                    a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2 + k), a2);
                    a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3 + k), a3);
                }
                float v[4] = { hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3) };
                for (int u = 0; u < 4; u++) {
                    float val = v[u] + br;
                    if (do_relu && val < 0.0f) val = 0.0f;
                    if (add_res) Y[(size_t)(b + u) * M + r] += val;
                    else         Y[(size_t)(b + u) * M + r]  = val;
                }
            }
            for (; b < B; b++) {
                const float *x0 = X + (size_t)b * K;
                __m256 a0 = _mm256_setzero_ps();
                for (int k = 0; k < K; k += 8) {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(x0 + k), a0);
                }
                float val = hsum256_ps(a0) + br;
                if (do_relu && val < 0.0f) val = 0.0f;
                if (add_res) Y[(size_t)b * M + r] += val;
                else         Y[(size_t)b * M + r]  = val;
            }
        }
    } else {
        // Q8_0 Group-128 prefill: read W_row ONCE into L1 and dot against 4 tokens at a time!
        const int n_grp = K / R700_Q8_GRP;
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int64_t r = r0; r < r1; r++) {
            const int8_t *wr = m->w_q8 + (size_t)r * K;
            const float *ws = m->w_scales + (size_t)r * n_grp;
            float br = bias ? bias[r] : 0.0f;
            int b = 0;
            for (; b + 3 < B; b += 4) {
                const int8_t *x0 = Xq + (size_t)(b + 0) * K;
                const int8_t *x1 = Xq + (size_t)(b + 1) * K;
                const int8_t *x2 = Xq + (size_t)(b + 2) * K;
                const int8_t *x3 = Xq + (size_t)(b + 3) * K;
                const float *xs0 = X_scales + (size_t)(b + 0) * n_grp;
                const float *xs1 = X_scales + (size_t)(b + 1) * n_grp;
                const float *xs2 = X_scales + (size_t)(b + 2) * n_grp;
                const float *xs3 = X_scales + (size_t)(b + 3) * n_grp;
                __m128 accf = _mm_setzero_ps();
                for (int g = 0; g < n_grp; g++) {
                    int base = g * R700_Q8_GRP;
                    __m256i i0 = _mm256_setzero_si256();
                    __m256i i1 = _mm256_setzero_si256();
                    __m256i i2 = _mm256_setzero_si256();
                    __m256i i3 = _mm256_setzero_si256();
                    for (int off = 0; off < R700_Q8_GRP; off += 32) {
                        __m256i vw = _mm256_loadu_si256((const __m256i *)(wr + base + off));
                        __m256i aw = _mm256_abs_epi8(vw);
                        __m256i p0 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x0 + base + off)), vw));
                        __m256i p1 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x1 + base + off)), vw));
                        __m256i p2 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x2 + base + off)), vw));
                        __m256i p3 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x3 + base + off)), vw));
                        i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(p0, ones16));
                        i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(p1, ones16));
                        i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(p2, ones16));
                        i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(p3, ones16));
                    }
                    __m256i h01 = _mm256_hadd_epi32(i0, i1);
                    __m256i h23 = _mm256_hadd_epi32(i2, i3);
                    __m256i h0123 = _mm256_hadd_epi32(h01, h23);
                    __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123),
                                                 _mm256_extracti128_si256(h0123, 1));
                    __m128 f4 = _mm_cvtepi32_ps(sum4);
                    __m128 sc4 = _mm_mul_ps(_mm_set_ps(xs3[g], xs2[g], xs1[g], xs0[g]),
                                            _mm_set1_ps(ws[g]));
                    accf = _mm_fmadd_ps(f4, sc4, accf);
                }
                float v[4];
                _mm_storeu_ps(v, accf);
                for (int u = 0; u < 4; u++) {
                    float val = v[u] + br;
                    if (do_relu && val < 0.0f) val = 0.0f;
                    if (add_res) Y[(size_t)(b + u) * M + r] += val;
                    else         Y[(size_t)(b + u) * M + r]  = val;
                }
            }
            for (; b < B; b++) {
                const int8_t *x0 = Xq + (size_t)b * K;
                const float *xs0 = X_scales + (size_t)b * n_grp;
                float acc = 0.0f;
                for (int g = 0; g < n_grp; g++) {
                    int base = g * R700_Q8_GRP;
                    __m256i i0 = _mm256_setzero_si256();
                    for (int off = 0; off < R700_Q8_GRP; off += 32) {
                        __m256i vw = _mm256_loadu_si256((const __m256i *)(wr + base + off));
                        __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(vw),
                                                          _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x0 + base + off)), vw));
                        i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(p, ones16));
                    }
                    acc += (float)hsum256_epi32(i0) * (ws[g] * xs0[g]);
                }
                float val = acc + br;
                if (do_relu && val < 0.0f) val = 0.0f;
                if (add_res) Y[(size_t)b * M + r] += val;
                else         Y[(size_t)b * M + r]  = val;
            }
        }
    }
}

// Exact ReLU zero-skipping column-major ff.2 slice for B=1 (fuses residual add + bias in registers!)
static void ff2_sparse_slice_b1(const PackedColMajorFF2 *m, const int *nz_idx, const float *nz_val,
                                int nnz, float *x_res, int64_t r0, int64_t r1) {
    const int D = m->rows; // 1024
    const float *bias = m->bias;

    // Process 64 outputs at a time (8 YMM registers resident!) for zero inner-loop memory writes
    int64_t r = r0;
    for (; r + 63 < r1; r += 64) {
        __m256 a0 = _mm256_add_ps(_mm256_loadu_ps(x_res + r +  0), _mm256_loadu_ps(bias + r +  0));
        __m256 a1 = _mm256_add_ps(_mm256_loadu_ps(x_res + r +  8), _mm256_loadu_ps(bias + r +  8));
        __m256 a2 = _mm256_add_ps(_mm256_loadu_ps(x_res + r + 16), _mm256_loadu_ps(bias + r + 16));
        __m256 a3 = _mm256_add_ps(_mm256_loadu_ps(x_res + r + 24), _mm256_loadu_ps(bias + r + 24));
        __m256 a4 = _mm256_add_ps(_mm256_loadu_ps(x_res + r + 32), _mm256_loadu_ps(bias + r + 32));
        __m256 a5 = _mm256_add_ps(_mm256_loadu_ps(x_res + r + 40), _mm256_loadu_ps(bias + r + 40));
        __m256 a6 = _mm256_add_ps(_mm256_loadu_ps(x_res + r + 48), _mm256_loadu_ps(bias + r + 48));
        __m256 a7 = _mm256_add_ps(_mm256_loadu_ps(x_res + r + 56), _mm256_loadu_ps(bias + r + 56));

        if (m->mode == 0) {
            for (int j = 0; j < nnz; j++) {
                const float *wc = m->w_fp32 + (size_t)nz_idx[j] * D + r;
                __m256 vv = _mm256_set1_ps(nz_val[j]);
                a0 = _mm256_fmadd_ps(vv, _mm256_loadu_ps(wc +  0), a0);
                a1 = _mm256_fmadd_ps(vv, _mm256_loadu_ps(wc +  8), a1);
                a2 = _mm256_fmadd_ps(vv, _mm256_loadu_ps(wc + 16), a2);
                a3 = _mm256_fmadd_ps(vv, _mm256_loadu_ps(wc + 24), a3);
                a4 = _mm256_fmadd_ps(vv, _mm256_loadu_ps(wc + 32), a4);
                a5 = _mm256_fmadd_ps(vv, _mm256_loadu_ps(wc + 40), a5);
                a6 = _mm256_fmadd_ps(vv, _mm256_loadu_ps(wc + 48), a6);
                a7 = _mm256_fmadd_ps(vv, _mm256_loadu_ps(wc + 56), a7);
            }
        } else if (m->mode == 1) {
            for (int j = 0; j < nnz; j++) {
                const uint16_t *wc = m->w_f16 + (size_t)nz_idx[j] * D + r;
                __m256 vv = _mm256_set1_ps(nz_val[j]);
                a0 = _mm256_fmadd_ps(vv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wc +  0))), a0);
                a1 = _mm256_fmadd_ps(vv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wc +  8))), a1);
                a2 = _mm256_fmadd_ps(vv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wc + 16))), a2);
                a3 = _mm256_fmadd_ps(vv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wc + 24))), a3);
                a4 = _mm256_fmadd_ps(vv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wc + 32))), a4);
                a5 = _mm256_fmadd_ps(vv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wc + 40))), a5);
                a6 = _mm256_fmadd_ps(vv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wc + 48))), a6);
                a7 = _mm256_fmadd_ps(vv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wc + 56))), a7);
            }
        } else {
            for (int j = 0; j < nnz; j++) {
                int k = nz_idx[j];
                const int8_t *wc = m->w_q8 + (size_t)k * D + r;
                __m256 vv = _mm256_set1_ps(nz_val[j] * m->col_scales[k]);
                a0 = _mm256_fmadd_ps(vv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wc +  0)))), a0);
                a1 = _mm256_fmadd_ps(vv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wc +  8)))), a1);
                a2 = _mm256_fmadd_ps(vv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wc + 16)))), a2);
                a3 = _mm256_fmadd_ps(vv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wc + 24)))), a3);
                a4 = _mm256_fmadd_ps(vv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wc + 32)))), a4);
                a5 = _mm256_fmadd_ps(vv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wc + 40)))), a5);
                a6 = _mm256_fmadd_ps(vv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wc + 48)))), a6);
                a7 = _mm256_fmadd_ps(vv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wc + 56)))), a7);
            }
        }
        _mm256_storeu_ps(x_res + r +  0, a0);
        _mm256_storeu_ps(x_res + r +  8, a1);
        _mm256_storeu_ps(x_res + r + 16, a2);
        _mm256_storeu_ps(x_res + r + 24, a3);
        _mm256_storeu_ps(x_res + r + 32, a4);
        _mm256_storeu_ps(x_res + r + 40, a5);
        _mm256_storeu_ps(x_res + r + 48, a6);
        _mm256_storeu_ps(x_res + r + 56, a7);
    }

    // 8-wide AVX2 loop for slices smaller than 64 (e.g. 32 threads -> 32 outputs/thread)
    for (; r + 7 < r1; r += 8) {
        __m256 a0 = _mm256_add_ps(_mm256_loadu_ps(x_res + r), _mm256_loadu_ps(bias + r));
        if (m->mode == 0) {
            for (int j = 0; j < nnz; j++) {
                const float *wc = m->w_fp32 + (size_t)nz_idx[j] * D + r;
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(nz_val[j]), _mm256_loadu_ps(wc), a0);
            }
        } else if (m->mode == 1) {
            for (int j = 0; j < nnz; j++) {
                const uint16_t *wc = m->w_f16 + (size_t)nz_idx[j] * D + r;
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(nz_val[j]),
                                     _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)wc)), a0);
            }
        } else {
            for (int j = 0; j < nnz; j++) {
                int k = nz_idx[j];
                const int8_t *wc = m->w_q8 + (size_t)k * D + r;
                __m256 vv = _mm256_set1_ps(nz_val[j] * m->col_scales[k]);
                a0 = _mm256_fmadd_ps(vv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)wc))), a0);
            }
        }
        _mm256_storeu_ps(x_res + r, a0);
    }

    // Scalar tail for arbitrary non-multiple-of-8 thread slices
    for (; r < r1; r++) {
        float acc = x_res[r] + bias[r];
        if (m->mode == 0) {
            for (int j = 0; j < nnz; j++) acc += nz_val[j] * m->w_fp32[(size_t)nz_idx[j] * D + r];
        } else if (m->mode == 1) {
            for (int j = 0; j < nnz; j++) {
                uint16_t h = m->w_f16[(size_t)nz_idx[j] * D + r];
                float wf = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
                acc += nz_val[j] * wf;
            }
        } else {
            for (int j = 0; j < nnz; j++) {
                int k = nz_idx[j];
                acc += (nz_val[j] * m->col_scales[k]) * (float)m->w_q8[(size_t)k * D + r];
            }
        }
        x_res[r] = acc;
    }
}

// Prefill exact ReLU zero-skipping column-major ff.2 for B > 1:
// Reads each active column W_col[k][r0..r1) ONCE across all B tokens!
static void ff2_sparse_slice_batch(const PackedColMajorFF2 *m, const float *H_ff,
                                   float *X_res, int B, int64_t r0, int64_t r1) {
    const int D = m->rows;    // 1024
    const int K = m->cols;    // 4096
    const float *bias = m->bias;

    for (int b = 0; b < B; b++) {
        float *xr = X_res + (size_t)b * D;
        for (int64_t r = r0; r < r1; r++) xr[r] += bias[r];
    }

    float col_f32[R700_D_MODEL];
    int active_b[R700_MAX_SEQ_CAP];
    float active_v[R700_MAX_SEQ_CAP];
    int64_t len = r1 - r0;

    for (int k = 0; k < K; k++) {
        int n_act = 0;
        for (int b = 0; b < B; b++) {
            float v = H_ff[(size_t)b * K + k];
            if (v > 0.0f) {
                active_b[n_act] = b;
                active_v[n_act] = v;
                n_act++;
            }
        }
        if (n_act == 0) continue;

        const float *wc;
        if (m->mode == 0) {
            wc = m->w_fp32 + (size_t)k * D + r0;
        } else if (m->mode == 1) {
            const uint16_t *wh = m->w_f16 + (size_t)k * D + r0;
            int64_t i = 0;
            for (; i + 7 < len; i += 8) {
                _mm256_storeu_ps(col_f32 + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wh + i))));
            }
            for (; i < len; i++) col_f32[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)wh[i])));
            wc = col_f32;
        } else {
            const int8_t *wq = m->w_q8 + (size_t)k * D + r0;
            int64_t i = 0;
            for (; i + 7 < len; i += 8) {
                __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wq + i))));
                _mm256_storeu_ps(col_f32 + i, wf);
            }
            for (; i < len; i++) col_f32[i] = (float)wq[i];
            wc = col_f32;
        }

        const float scale_k = (m->mode == 2) ? m->col_scales[k] : 1.0f;
        for (int a = 0; a < n_act; a++) {
            float *xr = X_res + (size_t)active_b[a] * D + r0;
            const float av = (m->mode == 2) ? (active_v[a] * scale_k) : active_v[a];
            __m256 vv = _mm256_set1_ps(av);
            int64_t i = 0;
            for (; i + 7 < len; i += 8) {
                __m256 vx = _mm256_loadu_ps(xr + i);
                _mm256_storeu_ps(xr + i, _mm256_fmadd_ps(vv, _mm256_loadu_ps(wc + i), vx));
            }
            for (; i < len; i++) xr[i] += av * wc[i];
        }
    }
}

// Exact sparse AVX2 Layer-23 AlphaEdit low-rank overlay (B @ (A @ ReLU(ff.0))) for B=1:
// Reuses the 97.3%-sparse nz_idx/nz_val already computed for ff.2! (<1 us per token, zero barriers)
static void ff2_overlay_sparse_slice_b1(
    const float *A_col, const float *B_mat, int rank,
    const int *nz_idx, const float *nz_val, int nnz,
    float *x_res, int64_t r0, int64_t r1
) {
    float tmp[128];
    memset(tmp, 0, (size_t)rank * sizeof(float));
    for (int j = 0; j < nnz; j++) {
        const float *ac = A_col + (size_t)nz_idx[j] * rank;
        __m256 vv = _mm256_set1_ps(nz_val[j]);
        int u = 0;
        for (; u + 7 < rank; u += 8) {
            _mm256_storeu_ps(tmp + u, _mm256_fmadd_ps(vv, _mm256_loadu_ps(ac + u), _mm256_loadu_ps(tmp + u)));
        }
        for (; u < rank; u++) tmp[u] += nz_val[j] * ac[u];
    }
    for (int64_t r = r0; r < r1; r++) {
        const float *br = B_mat + (size_t)r * rank;
        __m256 acc = _mm256_setzero_ps();
        int u = 0;
        for (; u + 7 < rank; u += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(br + u), _mm256_loadu_ps(tmp + u), acc);
        }
        float s = hsum256_ps(acc);
        for (; u < rank; u++) s += br[u] * tmp[u];
        x_res[r] += s;
    }
}

// Exact sparse AVX2 Layer-23 AlphaEdit low-rank overlay for B > 1 (prefill / speculative verify)
static void ff2_overlay_sparse_slice_batch(
    const float *A_col, const float *B_mat, int rank,
    const float *H_ff, float *X_res, int B, int64_t r0, int64_t r1
) {
    float tmp[128];
    for (int b = 0; b < B; b++) {
        const float *hf = H_ff + (size_t)b * R700_D_FF;
        memset(tmp, 0, (size_t)rank * sizeof(float));
        for (int k = 0; k < R700_D_FF; k++) {
            float v = hf[k];
            if (v > 0.0f) {
                const float *ac = A_col + (size_t)k * rank;
                __m256 vv = _mm256_set1_ps(v);
                int u = 0;
                for (; u + 7 < rank; u += 8) {
                    _mm256_storeu_ps(tmp + u, _mm256_fmadd_ps(vv, _mm256_loadu_ps(ac + u), _mm256_loadu_ps(tmp + u)));
                }
                for (; u < rank; u++) tmp[u] += v * ac[u];
            }
        }
        float *xr = X_res + (size_t)b * R700_D_MODEL;
        for (int64_t r = r0; r < r1; r++) {
            const float *br = B_mat + (size_t)r * rank;
            __m256 acc = _mm256_setzero_ps();
            int u = 0;
            for (; u + 7 < rank; u += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(br + u), _mm256_loadu_ps(tmp + u), acc);
            }
            float s = hsum256_ps(acc);
            for (; u < rank; u++) s += br[u] * tmp[u];
            xr[r] += s;
        }
    }
}

// ============================================================================
// Full 24-Layer AGILLM-3 700M Engine State
// ============================================================================

typedef struct {
    float ln1_w[R700_D_MODEL];
    float ln1_b[R700_D_MODEL];
    float ln2_w[R700_D_MODEL];
    float ln2_b[R700_D_MODEL];
    float mha_U[R700_HEAD_DIM * R700_U_DIM]; // [64, 128]
    PackedLinear qkv;   // [3072, 1024]
    PackedLinear oproj; // [1024, 1024]
    PackedLinear ff0;   // [4096, 1024]
    PackedColMajorFF2 ff2; // [4096, 1024] col-major
} LayerWeights;

typedef struct {
    int n_threads;
    int mode;     // backbone mode: 0=FP32, 1=F16C, 2=Q8_0
    int ar_mode;  // LM head mode:  0=FP32, 1=F16C, 2=Q8_0
    int vocab;    // 128815
    int max_seq;  // <= 512

    LayerWeights layers[R700_N_LAYERS];
    float final_ln_w[R700_D_MODEL];
    float final_ln_b[R700_D_MODEL];
    PackedLinear ar_proj; // [vocab, 1024]
    float ar_think_delta[2 * R700_D_MODEL];
    float ar_think_bias[2];

    // Optional runtime-toggleable Layer-23 AlphaEdit low-rank overlay (B @ A) & chat <think> mask
    int    ff2_ov_rank;          // 0 if unloaded, 1..128 if loaded
    float *ff2_ov_A_col;         // [4096, rank] column-major FP32
    float *ff2_ov_B;             // [1024, rank] row-major FP32
    int    chat_overlay_enabled; // 0 = untouched reasoning, 1 = chat AlphaEdit + <think> mask

    // Pre-allocated KV Cache:
    //   K: [24, 16, max_seq, 128]
    //   V: [24, 16, max_seq,  64]
    float *k_cache;
    float *v_cache;
    int kv_len;

    // Reusable scratch buffers (zero malloc during decode!)
    float  *buf_x;      // [max_seq * 1024]
    float  *buf_h;      // [max_seq * 1024]
    float  *buf_qkv;    // [max_seq * 3072]
    float  *buf_z;      // [max_seq * 1024]
    float  *buf_ff;     // [max_seq * 4096]
    int8_t *buf_xq;     // [max_seq * 1024]
    float  *buf_xsc;    // [max_seq * (1024/128)]
    int     nz_idx[R700_D_FF];
    float   nz_val[R700_D_FF];

    // Telemetry
    uint64_t ff2_total_neurons;
    uint64_t ff2_active_neurons;
    uint64_t total_decode_steps;
    uint64_t total_prefill_tokens;
} Rattle700mEngine;

Rattle700mEngine *rattle_700m_create(int vocab, int max_seq, int mode, int ar_mode, int n_threads) {
    if (!g_gates.initialized) return NULL;
    if (max_seq < 1 || max_seq > R700_MAX_SEQ_CAP) return NULL;
    if (g_gates.verify_gemv_shape(vocab, R700_D_MODEL, n_threads, ar_mode) != 1) return NULL;
    if (g_gates.verify_gemv_shape(R700_D_FF, R700_D_MODEL, n_threads, mode) != 1) return NULL;

    Rattle700mEngine *e = (Rattle700mEngine *)calloc(1, sizeof(Rattle700mEngine));
    if (!e) return NULL;
    e->vocab = vocab;
    e->max_seq = max_seq;
    e->mode = mode;
    e->ar_mode = ar_mode;
    e->n_threads = n_threads;

    size_t k_elems = (size_t)R700_N_LAYERS * R700_N_HEADS * max_seq * R700_U_DIM;
    size_t v_elems = (size_t)R700_N_LAYERS * R700_N_HEADS * max_seq * R700_HEAD_DIM;
    e->k_cache = (float *)aligned_alloc64(k_elems * sizeof(float));
    e->v_cache = (float *)aligned_alloc64(v_elems * sizeof(float));
    e->buf_x   = (float *)aligned_alloc64((size_t)max_seq * R700_D_MODEL * sizeof(float));
    e->buf_h   = (float *)aligned_alloc64((size_t)max_seq * R700_D_MODEL * sizeof(float));
    e->buf_qkv = (float *)aligned_alloc64((size_t)max_seq * (3 * R700_D_MODEL) * sizeof(float));
    e->buf_z   = (float *)aligned_alloc64((size_t)max_seq * R700_D_MODEL * sizeof(float));
    e->buf_ff  = (float *)aligned_alloc64((size_t)max_seq * R700_D_FF * sizeof(float));
    e->buf_xq  = (int8_t *)aligned_alloc64((size_t)max_seq * R700_D_MODEL * sizeof(int8_t));
    e->buf_xsc = (float *)aligned_alloc64((size_t)max_seq * (R700_D_MODEL / R700_Q8_GRP) * sizeof(float));
    if (!e->k_cache || !e->v_cache || !e->buf_x || !e->buf_h || !e->buf_qkv ||
        !e->buf_z || !e->buf_ff || !e->buf_xq || !e->buf_xsc) {
        free(e);
        return NULL;
    }
    return e;
}

void rattle_700m_destroy(Rattle700mEngine *e) {
    if (!e) return;
    for (int i = 0; i < R700_N_LAYERS; i++) {
        free_packed_linear(&e->layers[i].qkv);
        free_packed_linear(&e->layers[i].oproj);
        free_packed_linear(&e->layers[i].ff0);
        free_packed_ff2(&e->layers[i].ff2);
    }
    free_packed_linear(&e->ar_proj);
    free(e->ff2_ov_A_col);
    free(e->ff2_ov_B);
    free(e->k_cache);
    free(e->v_cache);
    free(e->buf_x);
    free(e->buf_h);
    free(e->buf_qkv);
    free(e->buf_z);
    free(e->buf_ff);
    free(e->buf_xq);
    free(e->buf_xsc);
    free(e);
}

int rattle_700m_set_threads(Rattle700mEngine *e, int n_threads) {
    if (!e || n_threads < 1 || n_threads > 32) return -1;
    if (g_gates.verify_gemv_shape(e->vocab, R700_D_MODEL, n_threads, e->ar_mode) != 1) return -2;
    e->n_threads = n_threads;
    return 0;
}

void rattle_700m_reset_kv(Rattle700mEngine *e) {
    if (e) e->kv_len = 0;
}

int rattle_700m_get_kv_len(const Rattle700mEngine *e) {
    return e ? e->kv_len : -1;
}

int rattle_700m_rollback_kv(Rattle700mEngine *e, int keep_len) {
    if (!e || !g_gates.initialized) return -1;
    if (g_gates.verify_kv_rollback(e->kv_len, keep_len, e->max_seq) != 1) return -2;
    e->kv_len = keep_len;
    return 0;
}

int rattle_700m_load_ff2_overlay(
    Rattle700mEngine *e, int rank, const float *A_rowmajor, const float *B_rowmajor
) {
    if (!e || !g_gates.initialized || !A_rowmajor || !B_rowmajor) return -1;
    if (g_gates.verify_ff2_overlay(rank, R700_D_FF, R700_D_MODEL) != 1) return -2;
    float *A_col = (float *)aligned_alloc64((size_t)R700_D_FF * (size_t)rank * sizeof(float));
    float *B_mat = (float *)aligned_alloc64((size_t)R700_D_MODEL * (size_t)rank * sizeof(float));
    if (!A_col || !B_mat) {
        free(A_col);
        free(B_mat);
        return -3;
    }
    for (int k = 0; k < R700_D_FF; k++) {
        for (int j = 0; j < rank; j++) {
            A_col[(size_t)k * rank + j] = A_rowmajor[(size_t)j * R700_D_FF + k];
        }
    }
    memcpy(B_mat, B_rowmajor, (size_t)R700_D_MODEL * (size_t)rank * sizeof(float));
    free(e->ff2_ov_A_col);
    free(e->ff2_ov_B);
    e->ff2_ov_A_col = A_col;
    e->ff2_ov_B = B_mat;
    e->ff2_ov_rank = rank;
    return 0;
}

int rattle_700m_set_chat_overlay(Rattle700mEngine *e, int enabled) {
    if (!e || !g_gates.initialized || (enabled != 0 && enabled != 1)) return -1;
    if (enabled == 1) {
        if (g_gates.verify_chat_mask(128798, 128799, e->vocab) != 1) return -2;
    }
    e->chat_overlay_enabled = enabled;
    return 0;
}

void rattle_700m_reset_stats(Rattle700mEngine *e) {
    if (!e) return;
    e->ff2_total_neurons = 0;
    e->ff2_active_neurons = 0;
    e->total_decode_steps = 0;
    e->total_prefill_tokens = 0;
}

void rattle_700m_get_stats(const Rattle700mEngine *e, uint64_t *out4) {
    if (!e || !out4) return;
    out4[0] = e->ff2_total_neurons;
    out4[1] = e->ff2_active_neurons;
    out4[2] = e->total_decode_steps;
    out4[3] = e->total_prefill_tokens;
}

int rattle_700m_get_layer23_tap(
    const Rattle700mEngine *e, int B, float *out_x23, float *out_ff23
) {
    if (!e || !g_gates.initialized || B < 1 || B > e->max_seq) return -1;
    if (out_x23) {
        memcpy(out_x23, e->buf_x, (size_t)B * R700_D_MODEL * sizeof(float));
    }
    if (out_ff23) {
        memcpy(out_ff23, e->buf_ff, (size_t)B * R700_D_FF * sizeof(float));
    }
    return 0;
}

int rattle_700m_load_layer(
    Rattle700mEngine *e, int layer_idx,
    const float *ln1_w, const float *ln1_b,
    const float *qkv_w, const float *mha_U, const float *oproj_w,
    const float *ln2_w, const float *ln2_b,
    const float *ff0_w, const float *ff0_b,
    const float *ff2_w, const float *ff2_b
) {
    if (!e || layer_idx < 0 || layer_idx >= R700_N_LAYERS) return -1;
    LayerWeights *L = &e->layers[layer_idx];
    memcpy(L->ln1_w, ln1_w, R700_D_MODEL * sizeof(float));
    memcpy(L->ln1_b, ln1_b, R700_D_MODEL * sizeof(float));
    memcpy(L->ln2_w, ln2_w, R700_D_MODEL * sizeof(float));
    memcpy(L->ln2_b, ln2_b, R700_D_MODEL * sizeof(float));
    memcpy(L->mha_U, mha_U, R700_HEAD_DIM * R700_U_DIM * sizeof(float));
    int rc;
    if ((rc = pack_linear(&L->qkv, qkv_w, NULL, 3 * R700_D_MODEL, R700_D_MODEL, e->mode, e->n_threads)) != 0) return rc * 10 - 1;
    if ((rc = pack_linear(&L->oproj, oproj_w, NULL, R700_D_MODEL, R700_D_MODEL, e->mode, e->n_threads)) != 0) return rc * 10 - 2;
    if ((rc = pack_linear(&L->ff0, ff0_w, ff0_b, R700_D_FF, R700_D_MODEL, e->mode, e->n_threads)) != 0) return rc * 10 - 3;
    if ((rc = pack_colmajor_ff2(&L->ff2, ff2_w, ff2_b, R700_D_MODEL, R700_D_FF, e->mode, e->n_threads)) != 0) return rc * 10 - 4;
    return 0;
}

int rattle_700m_load_tail(
    Rattle700mEngine *e,
    const float *final_ln_w, const float *final_ln_b,
    const float *ar_w, const float *ar_b,
    const float *ar_think_delta, const float *ar_think_bias
) {
    if (!e) return -1;
    memcpy(e->final_ln_w, final_ln_w, R700_D_MODEL * sizeof(float));
    memcpy(e->final_ln_b, final_ln_b, R700_D_MODEL * sizeof(float));
    memcpy(e->ar_think_delta, ar_think_delta, 2 * R700_D_MODEL * sizeof(float));
    memcpy(e->ar_think_bias, ar_think_bias, 2 * sizeof(float));
    return pack_linear(&e->ar_proj, ar_w, ar_b, e->vocab, R700_D_MODEL, e->ar_mode, e->n_threads);
}

// Helper: project 64-dim head vector by mha_U [64, 128] -> 128-dim output in L1 cache
static inline void project_head_U(const float *src64, const float *U64x128, float *dst128) {
    __m256 o[16];
    for (int j = 0; j < 16; j++) o[j] = _mm256_setzero_ps();
    for (int k = 0; k < R700_HEAD_DIM; k++) {
        __m256 vs = _mm256_set1_ps(src64[k]);
        const float *uk = U64x128 + k * R700_U_DIM;
        for (int j = 0; j < 16; j++) {
            o[j] = _mm256_fmadd_ps(vs, _mm256_loadu_ps(uk + j * 8), o[j]);
        }
    }
    for (int j = 0; j < 16; j++) _mm256_storeu_ps(dst128 + j * 8, o[j]);
}

// ============================================================================
// Single-Parallel-Region 24-Layer Backbone Forward (B=1 decode OR B>1 prefill)
// ============================================================================
// Inputs:
//   x_in:  [B, 1024] = emb[ids].float() + td
//   td_in: [B, 1024] = think delta added again at layer 8 (matches reasoner.py:91-92)
// Output:
//   h_out: [B, 1024] = final_ln(x_after_24_layers)
int rattle_700m_backbone_forward(
    Rattle700mEngine *e, int B,
    const float *x_in, const float *td_in, float *h_out
) {
    if (!e || !g_gates.initialized || B < 1) return -1;
    const int start_pos = e->kv_len;
    if (g_gates.verify_kv_write(R700_N_LAYERS - 1, start_pos, B, e->max_seq, 28) != 1) return -2;

    const int n_threads = e->n_threads;
    const int mode = e->mode;
    const int n_grp = R700_D_MODEL / R700_Q8_GRP;

    memcpy(e->buf_x, x_in, (size_t)B * R700_D_MODEL * sizeof(float));

    int q8_gate_err = 0;

    if (B == 1) {
        // Ultra-low-barrier B=1 decode fast path: 5 barriers/layer (down from 9 -> 96 fewer barriers/token!)
        // Every thread computes 1024-float LayerNorm, Q8 quantize, and AVX2 ReLU scan directly in L1 stack
        // buffers, completely eliminating single-thread stalls and cross-socket barriers on tiny vectors.
        #pragma omp parallel num_threads(n_threads)
        {
            const int tid = omp_get_thread_num();
            int64_t b_qkv[2] = {0, 0}, b_d[2] = {0, 0}, b_ff[2] = {0, 0};
            g_gates.thread_slice(3 * R700_D_MODEL, n_threads, tid, b_qkv);
            g_gates.thread_slice(R700_D_MODEL,     n_threads, tid, b_d);
            g_gates.thread_slice(R700_D_FF,        n_threads, tid, b_ff);

            float  h_loc[R700_D_MODEL];
            int8_t xq_loc[R700_D_MODEL];
            float  xsc_loc[R700_D_MODEL / R700_Q8_GRP];
            int    nz_idx_loc[R700_D_FF];
            float  nz_val_loc[R700_D_FF];

            for (int layer = 0; layer < R700_N_LAYERS; layer++) {
                const LayerWeights *L = &e->layers[layer];

                // 1. Thread-local L1 ln1 (+ Q8 quantize) -> Fused QKV [3072, 1024]
                layernorm_1024(e->buf_x, L->ln1_w, L->ln1_b, h_loc);
                if (mode == 2) {
                    int mq = quantize_vec_q8_g128(h_loc, R700_D_MODEL, xq_loc, xsc_loc);
                    if (tid == 0 && g_gates.verify_q8_bounds(R700_D_MODEL, 127, mq) != 1) {
                        #pragma omp atomic write
                        q8_gate_err = 1;
                    }
                    gemv_slice_q8(&L->qkv, xq_loc, xsc_loc, e->buf_qkv, b_qkv[0], b_qkv[1], 0, 0);
                } else if (mode == 1) {
                    gemv_slice_f16c(&L->qkv, h_loc, e->buf_qkv, b_qkv[0], b_qkv[1], 0, 0);
                } else {
                    gemv_slice_fp32(&L->qkv, h_loc, e->buf_qkv, b_qkv[0], b_qkv[1], 0, 0);
                }
                #pragma omp barrier

                // 2. Per-head mha.U projection + KV cache write + causal attention (/8)
                const size_t k_layer_off = (size_t)layer * R700_N_HEADS * e->max_seq * R700_U_DIM;
                const size_t v_layer_off = (size_t)layer * R700_N_HEADS * e->max_seq * R700_HEAD_DIM;
                const int seq_tot = start_pos + 1;

                #pragma omp for schedule(static)
                for (int hd = 0; hd < R700_N_HEADS; hd++) {
                    float *k_hd_base = e->k_cache + k_layer_off + (size_t)hd * e->max_seq * R700_U_DIM;
                    float *v_hd_base = e->v_cache + v_layer_off + (size_t)hd * e->max_seq * R700_HEAD_DIM;
                    float q_proj[R700_U_DIM];
                    float scores[R700_MAX_SEQ_CAP];

                    const float *q_raw = e->buf_qkv + 0 * R700_D_MODEL + hd * R700_HEAD_DIM;
                    const float *k_raw = e->buf_qkv + 1 * R700_D_MODEL + hd * R700_HEAD_DIM;
                    const float *v_raw = e->buf_qkv + 2 * R700_D_MODEL + hd * R700_HEAD_DIM;

                    project_head_U(q_raw, L->mha_U, q_proj);
                    project_head_U(k_raw, L->mha_U, k_hd_base + (size_t)start_pos * R700_U_DIM);
                    memcpy(v_hd_base + (size_t)start_pos * R700_HEAD_DIM, v_raw, R700_HEAD_DIM * sizeof(float));

                    float max_s = -1e30f;
                    for (int s = 0; s < seq_tot; s++) {
                        const float *ks = k_hd_base + (size_t)s * R700_U_DIM;
                        __m256 acc0 = _mm256_setzero_ps();
                        __m256 acc1 = _mm256_setzero_ps();
                        for (int d = 0; d < R700_U_DIM; d += 16) {
                            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_proj + d),     _mm256_loadu_ps(ks + d),     acc0);
                            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_proj + d + 8), _mm256_loadu_ps(ks + d + 8), acc1);
                        }
                        float sc = hsum256_ps(_mm256_add_ps(acc0, acc1)) * 0.125f;
                        scores[s] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float sum_e = 0.0f;
                    for (int s = 0; s < seq_tot; s++) {
                        float w = expf(scores[s] - max_s);
                        scores[s] = w;
                        sum_e += w;
                    }
                    float inv_sum = 1.0f / sum_e;
                    __m256 out_v[8];
                    for (int j = 0; j < 8; j++) out_v[j] = _mm256_setzero_ps();
                    for (int s = 0; s < seq_tot; s++) {
                        __m256 vp = _mm256_set1_ps(scores[s] * inv_sum);
                        const float *vs = v_hd_base + (size_t)s * R700_HEAD_DIM;
                        for (int j = 0; j < 8; j++) {
                            out_v[j] = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vs + j * 8), out_v[j]);
                        }
                    }
                    float *z_dst = e->buf_z + hd * R700_HEAD_DIM;
                    for (int j = 0; j < 8; j++) _mm256_storeu_ps(z_dst + j * 8, out_v[j]);
                }
                // Implicit barrier at end of omp for

                // 3. Thread-local Q8 quantize of buf_z -> mha.proj [1024, 1024] + residual
                if (mode == 2) {
                    int mq = quantize_vec_q8_g128(e->buf_z, R700_D_MODEL, xq_loc, xsc_loc);
                    if (tid == 0 && g_gates.verify_q8_bounds(R700_D_MODEL, 127, mq) != 1) {
                        #pragma omp atomic write
                        q8_gate_err = 1;
                    }
                    gemv_slice_q8(&L->oproj, xq_loc, xsc_loc, e->buf_x, b_d[0], b_d[1], 1, 0);
                } else if (mode == 1) {
                    gemv_slice_f16c(&L->oproj, e->buf_z, e->buf_x, b_d[0], b_d[1], 1, 0);
                } else {
                    gemv_slice_fp32(&L->oproj, e->buf_z, e->buf_x, b_d[0], b_d[1], 1, 0);
                }
                #pragma omp barrier

                // 4. Thread-local L1 ln2 (+ Q8 quantize) -> ff.0 [4096, 1024] + bias + ReLU
                layernorm_1024(e->buf_x, L->ln2_w, L->ln2_b, h_loc);
                if (mode == 2) {
                    int mq = quantize_vec_q8_g128(h_loc, R700_D_MODEL, xq_loc, xsc_loc);
                    if (tid == 0 && g_gates.verify_q8_bounds(R700_D_MODEL, 127, mq) != 1) {
                        #pragma omp atomic write
                        q8_gate_err = 1;
                    }
                    gemv_slice_q8(&L->ff0, xq_loc, xsc_loc, e->buf_ff, b_ff[0], b_ff[1], 0, 1);
                } else if (mode == 1) {
                    gemv_slice_f16c(&L->ff0, h_loc, e->buf_ff, b_ff[0], b_ff[1], 0, 1);
                } else {
                    gemv_slice_fp32(&L->ff0, h_loc, e->buf_ff, b_ff[0], b_ff[1], 0, 1);
                }
                #pragma omp barrier

                // 5. Thread-local AVX2 ReLU > 0 scan -> Exact ReLU Zero-Skip col-major ff.2 + residual
                int nnz = collect_relu_nz_4096(e->buf_ff, nz_idx_loc, nz_val_loc);
                if (tid == 0) {
                    e->ff2_total_neurons += R700_D_FF;
                    e->ff2_active_neurons += (uint64_t)nnz;
                }
                ff2_sparse_slice_b1(&L->ff2, nz_idx_loc, nz_val_loc, nnz, e->buf_x, b_d[0], b_d[1]);
                if (layer == R700_N_LAYERS - 1 && e->chat_overlay_enabled && e->ff2_ov_rank > 0) {
                    ff2_overlay_sparse_slice_b1(
                        e->ff2_ov_A_col, e->ff2_ov_B, e->ff2_ov_rank,
                        nz_idx_loc, nz_val_loc, nnz, e->buf_x, b_d[0], b_d[1]
                    );
                }

                // Race-free layer-8 think-delta re-injection (matches reasoner.py:91-92)
                if (layer == 7 && td_in) {
                    for (int64_t r = b_d[0]; r < b_d[1]; r++) e->buf_x[r] += td_in[r];
                }
                #pragma omp barrier
            }

            if (tid == 0) {
                layernorm_1024(e->buf_x, e->final_ln_w, e->final_ln_b, h_out);
            }
        }
    } else {
        // Prefill path (B > 1): reads every weight row ONCE across all B prompt tokens!
        #pragma omp parallel num_threads(n_threads)
        {
            const int tid = omp_get_thread_num();
            int64_t b_qkv[2] = {0, 0}, b_d[2] = {0, 0}, b_ff[2] = {0, 0};
            g_gates.thread_slice(3 * R700_D_MODEL, n_threads, tid, b_qkv);
            g_gates.thread_slice(R700_D_MODEL,     n_threads, tid, b_d);
            g_gates.thread_slice(R700_D_FF,        n_threads, tid, b_ff);

            for (int layer = 0; layer < R700_N_LAYERS; layer++) {
                const LayerWeights *L = &e->layers[layer];

                #pragma omp for schedule(static)
                for (int b = 0; b < B; b++) {
                    float *xb = e->buf_x + (size_t)b * R700_D_MODEL;
                    if (layer == 8 && td_in) {
                        const float *tdb = td_in + (size_t)b * R700_D_MODEL;
                        for (int i = 0; i < R700_D_MODEL; i++) xb[i] += tdb[i];
                    }
                    float *hb = e->buf_h + (size_t)b * R700_D_MODEL;
                    layernorm_1024(xb, L->ln1_w, L->ln1_b, hb);
                    if (mode == 2) {
                        int mq = quantize_vec_q8_g128(hb, R700_D_MODEL,
                                                      e->buf_xq + (size_t)b * R700_D_MODEL,
                                                      e->buf_xsc + (size_t)b * n_grp);
                        if (g_gates.verify_q8_bounds(R700_D_MODEL, 127, mq) != 1) {
                            #pragma omp atomic write
                            q8_gate_err = 1;
                        }
                    }
                }

                gemm_batch_slice(&L->qkv, e->buf_h, e->buf_xq, e->buf_xsc, e->buf_qkv, B, b_qkv[0], b_qkv[1], 0, 0);
                #pragma omp barrier

                const size_t k_layer_off = (size_t)layer * R700_N_HEADS * e->max_seq * R700_U_DIM;
                const size_t v_layer_off = (size_t)layer * R700_N_HEADS * e->max_seq * R700_HEAD_DIM;

                #pragma omp for schedule(static)
                for (int hd = 0; hd < R700_N_HEADS; hd++) {
                    float *k_hd_base = e->k_cache + k_layer_off + (size_t)hd * e->max_seq * R700_U_DIM;
                    float *v_hd_base = e->v_cache + v_layer_off + (size_t)hd * e->max_seq * R700_HEAD_DIM;
                    float q_proj[R700_U_DIM];
                    float scores[R700_MAX_SEQ_CAP];

                    for (int t = 0; t < B; t++) {
                        const float *qkv_t = e->buf_qkv + (size_t)t * (3 * R700_D_MODEL);
                        const float *q_raw = qkv_t + 0 * R700_D_MODEL + hd * R700_HEAD_DIM;
                        const float *k_raw = qkv_t + 1 * R700_D_MODEL + hd * R700_HEAD_DIM;
                        const float *v_raw = qkv_t + 2 * R700_D_MODEL + hd * R700_HEAD_DIM;
                        const int cur_pos = start_pos + t;

                        project_head_U(q_raw, L->mha_U, q_proj);
                        project_head_U(k_raw, L->mha_U, k_hd_base + (size_t)cur_pos * R700_U_DIM);
                        memcpy(v_hd_base + (size_t)cur_pos * R700_HEAD_DIM, v_raw, R700_HEAD_DIM * sizeof(float));

                        const int seq_tot = cur_pos + 1;
                        float max_s = -1e30f;
                        for (int s = 0; s < seq_tot; s++) {
                            const float *ks = k_hd_base + (size_t)s * R700_U_DIM;
                            __m256 acc0 = _mm256_setzero_ps();
                            __m256 acc1 = _mm256_setzero_ps();
                            for (int d = 0; d < R700_U_DIM; d += 16) {
                                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_proj + d),     _mm256_loadu_ps(ks + d),     acc0);
                                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_proj + d + 8), _mm256_loadu_ps(ks + d + 8), acc1);
                            }
                            float sc = hsum256_ps(_mm256_add_ps(acc0, acc1)) * 0.125f;
                            scores[s] = sc;
                            if (sc > max_s) max_s = sc;
                        }
                        float sum_e = 0.0f;
                        for (int s = 0; s < seq_tot; s++) {
                            float w = expf(scores[s] - max_s);
                            scores[s] = w;
                            sum_e += w;
                        }
                        float inv_sum = 1.0f / sum_e;
                        __m256 out_v[8];
                        for (int j = 0; j < 8; j++) out_v[j] = _mm256_setzero_ps();
                        for (int s = 0; s < seq_tot; s++) {
                            __m256 vp = _mm256_set1_ps(scores[s] * inv_sum);
                            const float *vs = v_hd_base + (size_t)s * R700_HEAD_DIM;
                            for (int j = 0; j < 8; j++) {
                                out_v[j] = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vs + j * 8), out_v[j]);
                            }
                        }
                        float *z_dst = e->buf_z + (size_t)t * R700_D_MODEL + hd * R700_HEAD_DIM;
                        for (int j = 0; j < 8; j++) _mm256_storeu_ps(z_dst + j * 8, out_v[j]);
                    }
                }

                if (mode == 2) {
                    #pragma omp for schedule(static)
                    for (int b = 0; b < B; b++) {
                        int mq = quantize_vec_q8_g128(e->buf_z + (size_t)b * R700_D_MODEL, R700_D_MODEL,
                                                      e->buf_xq + (size_t)b * R700_D_MODEL,
                                                      e->buf_xsc + (size_t)b * n_grp);
                        if (g_gates.verify_q8_bounds(R700_D_MODEL, 127, mq) != 1) {
                            #pragma omp atomic write
                            q8_gate_err = 1;
                        }
                    }
                }

                gemm_batch_slice(&L->oproj, e->buf_z, e->buf_xq, e->buf_xsc, e->buf_x, B, b_d[0], b_d[1], 1, 0);
                #pragma omp barrier

                #pragma omp for schedule(static)
                for (int b = 0; b < B; b++) {
                    float *hb = e->buf_h + (size_t)b * R700_D_MODEL;
                    layernorm_1024(e->buf_x + (size_t)b * R700_D_MODEL, L->ln2_w, L->ln2_b, hb);
                    if (mode == 2) {
                        int mq = quantize_vec_q8_g128(hb, R700_D_MODEL,
                                                      e->buf_xq + (size_t)b * R700_D_MODEL,
                                                      e->buf_xsc + (size_t)b * n_grp);
                        if (g_gates.verify_q8_bounds(R700_D_MODEL, 127, mq) != 1) {
                            #pragma omp atomic write
                            q8_gate_err = 1;
                        }
                    }
                }

                gemm_batch_slice(&L->ff0, e->buf_h, e->buf_xq, e->buf_xsc, e->buf_ff, B, b_ff[0], b_ff[1], 0, 1);
                #pragma omp barrier

                if (tid == 0) {
                    uint64_t act = 0;
                    for (int idx = 0; idx < B * R700_D_FF; idx++) {
                        if (e->buf_ff[idx] > 0.0f) act++;
                    }
                    e->ff2_total_neurons += (uint64_t)B * R700_D_FF;
                    e->ff2_active_neurons += act;
                }
                ff2_sparse_slice_batch(&L->ff2, e->buf_ff, e->buf_x, B, b_d[0], b_d[1]);
                if (layer == R700_N_LAYERS - 1 && e->chat_overlay_enabled && e->ff2_ov_rank > 0) {
                    ff2_overlay_sparse_slice_batch(
                        e->ff2_ov_A_col, e->ff2_ov_B, e->ff2_ov_rank,
                        e->buf_ff, e->buf_x, B, b_d[0], b_d[1]
                    );
                }
                #pragma omp barrier
            }

            #pragma omp for schedule(static)
            for (int b = 0; b < B; b++) {
                layernorm_1024(e->buf_x + (size_t)b * R700_D_MODEL, e->final_ln_w, e->final_ln_b,
                               h_out + (size_t)b * R700_D_MODEL);
            }
        }
    }

    if (q8_gate_err) return -3;
    e->kv_len = start_pos + B;
    if (B == 1) e->total_decode_steps += 1;
    else        e->total_prefill_tokens += (uint64_t)B;
    return 0;
}

// ============================================================================
// LM Head (ar.proj [128815, 1024] + ar_think_deltas + fused argmax)
// ============================================================================
int rattle_700m_ar_head(
    Rattle700mEngine *e, const float *h_last, float *out_logits, int64_t *out_argmax
) {
    if (!e || !g_gates.initialized || !h_last || !out_logits) return -1;
    const int n_threads = e->n_threads;
    const int ar_mode = e->ar_mode;
    const int vocab = e->vocab;
    const int mask_think = e->chat_overlay_enabled;

    if (g_gates.verify_disjoint(
            (int64_t)(uintptr_t)(ar_mode == 0 ? (void *)e->ar_proj.w_fp32 :
                                 ar_mode == 1 ? (void *)e->ar_proj.w_f16 : (void *)e->ar_proj.w_q8),
            (int64_t)e->ar_proj.w_bytes,
            (int64_t)(uintptr_t)h_last, (int64_t)(R700_D_MODEL * sizeof(float)),
            (int64_t)(uintptr_t)out_logits, (int64_t)((size_t)vocab * sizeof(float))) != 1) {
        return -2;
    }

    int8_t hq[R700_D_MODEL];
    float hsc[R700_D_MODEL / R700_Q8_GRP];
    if (ar_mode == 2) {
        int mq = quantize_vec_q8_g128(h_last, R700_D_MODEL, hq, hsc);
        if (g_gates.verify_q8_bounds(R700_D_MODEL, 127, mq) != 1) return -3;
    }

    // Compute ar_think_deltas on tokens 128798 and 128799 (skipped when chat_overlay_enabled masks them)
    float td0 = 0.0f, td1 = 0.0f;
    if (!mask_think) {
        td0 = e->ar_think_bias[0];
        td1 = e->ar_think_bias[1];
        for (int i = 0; i < R700_D_MODEL; i++) {
            td0 += h_last[i] * e->ar_think_delta[i];
            td1 += h_last[i] * e->ar_think_delta[R700_D_MODEL + i];
        }
    }

    float best_v_t[32];
    int64_t best_i_t[32];

    #pragma omp parallel num_threads(n_threads)
    {
        const int tid = omp_get_thread_num();
        int64_t b[2] = {0, 0};
        g_gates.thread_slice(vocab, n_threads, tid, b);

        if (ar_mode == 0)      gemv_slice_fp32(&e->ar_proj, h_last, out_logits, b[0], b[1], 0, 0);
        else if (ar_mode == 1) gemv_slice_f16c(&e->ar_proj, h_last, out_logits, b[0], b[1], 0, 0);
        else                   gemv_slice_q8  (&e->ar_proj, hq, hsc, out_logits, b[0], b[1], 0, 0);

        if (mask_think) {
            if (128798 >= b[0] && 128798 < b[1]) out_logits[128798] = -1e30f;
            if (128799 >= b[0] && 128799 < b[1]) out_logits[128799] = -1e30f;
        } else {
            if (128798 >= b[0] && 128798 < b[1]) out_logits[128798] += td0;
            if (128799 >= b[0] && 128799 < b[1]) out_logits[128799] += td1;
        }

        float bv = -1e30f;
        int64_t bi = b[0];
        for (int64_t r = b[0]; r < b[1]; r++) {
            float v = out_logits[r];
            if (v > bv) { bv = v; bi = r; }
        }
        best_v_t[tid] = bv;
        best_i_t[tid] = bi;
    }

    if (out_argmax) {
        float bv = best_v_t[0];
        int64_t bi = best_i_t[0];
        for (int t = 1; t < n_threads; t++) {
            if (best_v_t[t] > bv || (best_v_t[t] == bv && best_i_t[t] < bi)) {
                bv = best_v_t[t];
                bi = best_i_t[t];
            }
        }
        *out_argmax = bi;
    }
    return 0;
}

// ============================================================================
// Single-Read Multi-Token LM Head (B in 1..8) for Speculative Verification
// Reads each of the 128,815 LM-head rows ONCE from DRAM across all B tokens!
// If out_logits_opt == NULL, computes exact argmax purely in registers (zero 2MB write).
// ============================================================================
int rattle_700m_ar_head_batch(
    Rattle700mEngine *e, int B, const float *H_last,
    float *out_logits_opt, int64_t *out_argmax_B
) {
    if (!e || !g_gates.initialized || !H_last || !out_argmax_B || B < 1 || B > 8) return -1;
    if (B == 1 && out_logits_opt != NULL) {
        return rattle_700m_ar_head(e, H_last, out_logits_opt, out_argmax_B);
    }

    const int n_threads = e->n_threads;
    const int ar_mode = e->ar_mode;
    const int vocab = e->vocab;
    const int K = R700_D_MODEL;
    const int n_grp = K / R700_Q8_GRP;
    const int mask_think = e->chat_overlay_enabled;

    if (out_logits_opt != NULL) {
        if (g_gates.verify_disjoint(
                (int64_t)(uintptr_t)(ar_mode == 0 ? (void *)e->ar_proj.w_fp32 :
                                     ar_mode == 1 ? (void *)e->ar_proj.w_f16 : (void *)e->ar_proj.w_q8),
                (int64_t)e->ar_proj.w_bytes,
                (int64_t)(uintptr_t)H_last, (int64_t)((size_t)B * K * sizeof(float)),
                (int64_t)(uintptr_t)out_logits_opt, (int64_t)((size_t)B * (size_t)vocab * sizeof(float))) != 1) {
            return -2;
        }
    }

    int8_t hq[8][R700_D_MODEL];
    float hsc[8][R700_D_MODEL / R700_Q8_GRP];
    if (ar_mode == 2) {
        for (int b = 0; b < B; b++) {
            int mq = quantize_vec_q8_g128(H_last + (size_t)b * K, K, hq[b], hsc[b]);
            if (g_gates.verify_q8_bounds(K, 127, mq) != 1) return -3;
        }
    }

    float td0[8] = {0}, td1[8] = {0};
    if (!mask_think) {
        for (int b = 0; b < B; b++) {
            const float *hb = H_last + (size_t)b * K;
            float s0 = e->ar_think_bias[0];
            float s1 = e->ar_think_bias[1];
            for (int i = 0; i < K; i++) {
                s0 += hb[i] * e->ar_think_delta[i];
                s1 += hb[i] * e->ar_think_delta[K + i];
            }
            td0[b] = s0;
            td1[b] = s1;
        }
    }

    float best_v_t[32][8];
    int64_t best_i_t[32][8];

    #pragma omp parallel num_threads(n_threads)
    {
        const int tid = omp_get_thread_num();
        int64_t bounds[2] = {0, 0};
        g_gates.thread_slice(vocab, n_threads, tid, bounds);
        const int64_t r0 = bounds[0], r1 = bounds[1];

        float bv[8];
        int64_t bi[8];
        for (int b = 0; b < B; b++) { bv[b] = -1e30f; bi[b] = r0; }

        const float *bias = e->ar_proj.bias;

        if (ar_mode == 0 || ar_mode == 1) {
            float w_buf[R700_D_MODEL];
            for (int64_t r = r0; r < r1; r++) {
                const float *wr;
                if (ar_mode == 0) {
                    wr = e->ar_proj.w_fp32 + (size_t)r * K;
                } else {
                    const uint16_t *wh = e->ar_proj.w_f16 + (size_t)r * K;
                    for (int k = 0; k < K; k += 8) {
                        _mm256_storeu_ps(w_buf + k, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wh + k))));
                    }
                    wr = w_buf;
                }
                const float br = bias ? bias[r] : 0.0f;
                float vals[8];

                int b = 0;
                for (; b + 3 < B; b += 4) {
                    const float *h0 = H_last + (size_t)(b + 0) * K;
                    const float *h1 = H_last + (size_t)(b + 1) * K;
                    const float *h2 = H_last + (size_t)(b + 2) * K;
                    const float *h3 = H_last + (size_t)(b + 3) * K;
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    for (int k = 0; k < K; k += 8) {
                        __m256 vw = _mm256_loadu_ps(wr + k);
                        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h0 + k), a0);
                        a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h1 + k), a1);
                        a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h2 + k), a2);
                        a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h3 + k), a3);
                    }
                    vals[b + 0] = hsum256_ps(a0) + br;
                    vals[b + 1] = hsum256_ps(a1) + br;
                    vals[b + 2] = hsum256_ps(a2) + br;
                    vals[b + 3] = hsum256_ps(a3) + br;
                }
                if (b + 2 < B) {
                    const float *h0 = H_last + (size_t)(b + 0) * K;
                    const float *h1 = H_last + (size_t)(b + 1) * K;
                    const float *h2 = H_last + (size_t)(b + 2) * K;
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
                    for (int k = 0; k < K; k += 8) {
                        __m256 vw = _mm256_loadu_ps(wr + k);
                        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h0 + k), a0);
                        a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h1 + k), a1);
                        a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h2 + k), a2);
                    }
                    vals[b + 0] = hsum256_ps(a0) + br;
                    vals[b + 1] = hsum256_ps(a1) + br;
                    vals[b + 2] = hsum256_ps(a2) + br;
                    b += 3;
                } else if (b + 1 < B) {
                    const float *h0 = H_last + (size_t)(b + 0) * K;
                    const float *h1 = H_last + (size_t)(b + 1) * K;
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    for (int k = 0; k < K; k += 8) {
                        __m256 vw = _mm256_loadu_ps(wr + k);
                        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h0 + k), a0);
                        a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h1 + k), a1);
                    }
                    vals[b + 0] = hsum256_ps(a0) + br;
                    vals[b + 1] = hsum256_ps(a1) + br;
                    b += 2;
                }
                for (; b < B; b++) {
                    const float *h0 = H_last + (size_t)b * K;
                    __m256 a0 = _mm256_setzero_ps();
                    for (int k = 0; k < K; k += 8) {
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(h0 + k), a0);
                    }
                    vals[b] = hsum256_ps(a0) + br;
                }

                if (mask_think) {
                    if (r == 128798 || r == 128799) { for (int u = 0; u < B; u++) vals[u] = -1e30f; }
                } else {
                    if (r == 128798) { for (int u = 0; u < B; u++) vals[u] += td0[u]; }
                    else if (r == 128799) { for (int u = 0; u < B; u++) vals[u] += td1[u]; }
                }

                for (int u = 0; u < B; u++) {
                    if (out_logits_opt) out_logits_opt[(size_t)u * vocab + r] = vals[u];
                    if (vals[u] > bv[u]) { bv[u] = vals[u]; bi[u] = r; }
                }
            }
        } else {
            const __m256i ones16 = _mm256_set1_epi16(1);
            for (int64_t r = r0; r < r1; r++) {
                const int8_t *wr = e->ar_proj.w_q8 + (size_t)r * K;
                const float *ws = e->ar_proj.w_scales + (size_t)r * n_grp;
                const float br = bias ? bias[r] : 0.0f;
                float vals[8];

                int b = 0;
                for (; b + 3 < B; b += 4) {
                    __m128 accf = _mm_setzero_ps();
                    for (int g = 0; g < n_grp; g++) {
                        int base = g * R700_Q8_GRP;
                        __m256i i0 = _mm256_setzero_si256(), i1 = _mm256_setzero_si256();
                        __m256i i2 = _mm256_setzero_si256(), i3 = _mm256_setzero_si256();
                        for (int off = 0; off < R700_Q8_GRP; off += 32) {
                            __m256i vw = _mm256_loadu_si256((const __m256i *)(wr + base + off));
                            __m256i aw = _mm256_abs_epi8(vw);
                            __m256i p0 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(hq[b+0] + base + off)), vw));
                            __m256i p1 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(hq[b+1] + base + off)), vw));
                            __m256i p2 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(hq[b+2] + base + off)), vw));
                            __m256i p3 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(hq[b+3] + base + off)), vw));
                            i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(p0, ones16));
                            i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(p1, ones16));
                            i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(p2, ones16));
                            i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(p3, ones16));
                        }
                        __m256i h01 = _mm256_hadd_epi32(i0, i1);
                        __m256i h23 = _mm256_hadd_epi32(i2, i3);
                        __m256i h0123 = _mm256_hadd_epi32(h01, h23);
                        __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123),
                                                     _mm256_extracti128_si256(h0123, 1));
                        __m128 f4 = _mm_cvtepi32_ps(sum4);
                        __m128 sc4 = _mm_mul_ps(_mm_set_ps(hsc[b+3][g], hsc[b+2][g], hsc[b+1][g], hsc[b+0][g]),
                                                _mm_set1_ps(ws[g]));
                        accf = _mm_fmadd_ps(f4, sc4, accf);
                    }
                    float v4[4];
                    _mm_storeu_ps(v4, accf);
                    for (int u = 0; u < 4; u++) vals[b + u] = v4[u] + br;
                }
                for (; b < B; b++) {
                    float acc = 0.0f;
                    for (int g = 0; g < n_grp; g++) {
                        int base = g * R700_Q8_GRP;
                        __m256i i0 = _mm256_setzero_si256();
                        for (int off = 0; off < R700_Q8_GRP; off += 32) {
                            __m256i vw = _mm256_loadu_si256((const __m256i *)(wr + base + off));
                            __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(vw),
                                                              _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(hq[b] + base + off)), vw));
                            i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(p, ones16));
                        }
                        acc += (float)hsum256_epi32(i0) * (ws[g] * hsc[b][g]);
                    }
                    vals[b] = acc + br;
                }

                if (mask_think) {
                    if (r == 128798 || r == 128799) { for (int u = 0; u < B; u++) vals[u] = -1e30f; }
                } else {
                    if (r == 128798) { for (int u = 0; u < B; u++) vals[u] += td0[u]; }
                    else if (r == 128799) { for (int u = 0; u < B; u++) vals[u] += td1[u]; }
                }

                for (int u = 0; u < B; u++) {
                    if (out_logits_opt) out_logits_opt[(size_t)u * vocab + r] = vals[u];
                    if (vals[u] > bv[u]) { bv[u] = vals[u]; bi[u] = r; }
                }
            }
        }

        for (int b = 0; b < B; b++) {
            best_v_t[tid][b] = bv[b];
            best_i_t[tid][b] = bi[b];
        }
    }

    for (int b = 0; b < B; b++) {
        float bv = best_v_t[0][b];
        int64_t bi = best_i_t[0][b];
        for (int t = 1; t < n_threads; t++) {
            if (best_v_t[t][b] > bv || (best_v_t[t][b] == bv && best_i_t[t][b] < bi)) {
                bv = best_v_t[t][b];
                bi = best_i_t[t][b];
            }
        }
        out_argmax_B[b] = bi;
    }
    return 0;
}

// ============================================================================
// Standalone Unit-Test Exports (for direct kernel verification + poison-fill)
// ============================================================================

int rattle_700m_unit_gemv(
    const float *W, const float *bias, const float *x, float *y,
    int rows, int cols, int mode, int n_threads
) {
    if (!g_gates.initialized) return -1;
    if (g_gates.verify_gemv_shape(rows, cols, n_threads, mode) != 1) return -2;
    PackedLinear m;
    int rc = pack_linear(&m, W, bias, rows, cols, mode, n_threads);
    if (rc != 0) return rc;

    if (g_gates.verify_disjoint(
            (int64_t)(uintptr_t)(mode == 0 ? (void *)m.w_fp32 : mode == 1 ? (void *)m.w_f16 : (void *)m.w_q8),
            (int64_t)m.w_bytes,
            (int64_t)(uintptr_t)x, (int64_t)((size_t)cols * sizeof(float)),
            (int64_t)(uintptr_t)y, (int64_t)((size_t)rows * sizeof(float))) != 1) {
        free_packed_linear(&m);
        return -3;
    }

    int8_t xq[R700_D_FF];
    float xsc[R700_D_FF / R700_Q8_GRP];
    if (mode == 2) {
        int mq = quantize_vec_q8_g128(x, cols, xq, xsc);
        if (g_gates.verify_q8_bounds(cols, 127, mq) != 1) {
            free_packed_linear(&m);
            return -4;
        }
    }

    #pragma omp parallel num_threads(n_threads)
    {
        int tid = omp_get_thread_num();
        int64_t b[2] = {0, 0};
        g_gates.thread_slice(rows, n_threads, tid, b);
        if (mode == 0)      gemv_slice_fp32(&m, x, y, b[0], b[1], 0, 0);
        else if (mode == 1) gemv_slice_f16c(&m, x, y, b[0], b[1], 0, 0);
        else                gemv_slice_q8  (&m, xq, xsc, y, b[0], b[1], 0, 0);
    }

    free_packed_linear(&m);
    return 0;
}
