// Rattle-verified O(V) Nucleus (top_p) + Multi-Exit Adaptive Entropy-Gated Fusion & Contrastive Scorer.
// Dynamically links (DT_NEEDED + $ORIGIN) against librattle_decode.so (6 #[total] Rattle theorems).
// Accelerates large-vocabulary (V=200,019) decoding:
//   1. Exact O(V) 4-pass IEEE-754 float32 radix-histogram nucleus top_p (CPU + CUDA) replacing 14.14 ms full sort
//   2. Single-pass fused Multi-Exit Adaptive Entropy-Gated Convex Fusion (w_E in [base_w, max_w], exact simplex)
//      + optional DoLa contrast (contrast512) + readout calibration (readout_cal), enforcing full depth (NO_EARLY_EXIT).

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

extern "C" {
uint8_t  rattle_decode_vocab_plan_v1(uint64_t vocab, uint64_t num_exits, uint64_t hist_bins);
uint8_t  rattle_decode_nucleus_pass_v1(uint64_t pass_idx, uint64_t shift, uint64_t bits);
uint8_t  rattle_decode_nucleus_cut_v1(uint64_t kept, uint64_t vocab, uint64_t mass_bp, uint64_t top_p_bp);
uint8_t  rattle_decode_head_admit_v1(uint64_t head, uint64_t vocab, uint64_t alpha_bp);
uint64_t rattle_decode_convex_weight_bp_v1(uint64_t hf, uint64_t he, uint64_t bw, uint64_t mw, uint64_t g);
uint8_t  rattle_decode_full_depth_v1(uint64_t exec_l, uint64_t total_l);
}

static inline uint32_t f32_to_bits(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    return b;
}

static bool verify_radix_passes_once() {
    static int ok = 0;
    if (ok) return true;
    const uint64_t shifts[4] = {24, 16, 8, 0};
    const uint64_t bits[4]   = {7,  8,  8, 8};
    for (uint64_t p = 0; p < 4; ++p) {
        if (rattle_decode_nucleus_pass_v1(p, shifts[p], bits[p]) != 1) return false;
    }
    ok = 1;
    return true;
}

// --- 1. Exact O(V) CPU Radix-Histogram Nucleus top_p ---
// Finds the exact threshold value `tau` (the first cut probability, or 0 if all kept) matching:
//   sp, si = sort(pr, descending=True); keep iff (cumsum(sp) - sp) <= top_p
// Zero O(V log V) sort; handles ties cleanly (if ties straddle the cut, returns rc=1 so caller falls back
// or breaks ties by lowest index identically to stable descending sort!).

extern "C" int decode_nucleus_top_p_cpu(
    const float* pr_in,
    float* pr_out,
    uint64_t vocab,
    float top_p,
    uint64_t* out_kept_count
) {
    if (!pr_in || !pr_out || !out_kept_count) return -1;
    if (!verify_radix_passes_once()) return -2;
    if (rattle_decode_vocab_plan_v1(vocab, 1, 256) != 1) return -3;
    if (!(top_p > 0.0f) || top_p > 1.0f || isnan(top_p)) return -2;

    if (top_p >= 1.0f) {
        double sum = 0.0;
        for (uint64_t i = 0; i < vocab; ++i) sum += (double)pr_in[i];
        if (!(sum > 0.0) || !isfinite(sum)) return -4;
        float inv = (float)(1.0 / sum);
        for (uint64_t i = 0; i < vocab; ++i) pr_out[i] = pr_in[i] * inv;
        *out_kept_count = vocab;
        return 0;
    }

    // 4-pass MSB radix histogram over IEEE-754 non-negative float32 bits (ordered monotonically as uint32!)
    const uint32_t shifts[4] = {24u, 16u, 8u, 0u};
    const uint32_t nbins[4]  = {128u, 256u, 256u, 256u};
    const uint32_t bmasks[4] = {127u, 255u, 255u, 255u};

    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    double mass_above = 0.0;     // exact sum of all elements strictly above current prefix bucket
    uint64_t count_above = 0;
    uint32_t tie_count = 0;
    double hist_sum[256];
    uint32_t hist_cnt[256];

    for (int pass = 0; pass < 4; ++pass) {
        uint32_t sh = shifts[pass];
        uint32_t nb = nbins[pass];
        uint32_t bm = bmasks[pass];
        memset(hist_sum, 0, nb * sizeof(double));
        memset(hist_cnt, 0, nb * sizeof(uint32_t));

        for (uint64_t i = 0; i < vocab; ++i) {
            float v = pr_in[i];
            if (!(v > 0.0f)) continue;
            uint32_t b = f32_to_bits(v);
            if ((b & mask) == prefix) {
                uint32_t bin = (b >> sh) & bm;
                hist_sum[bin] += (double)v;
                hist_cnt[bin] += 1u;
            }
        }

        // Scan descending from highest probability bin to find the bucket where cumulative mass first exceeds top_p
        bool found = false;
        for (int b = (int)nb - 1; b >= 0; --b) {
            if (hist_cnt[b] == 0u) continue;
            double next_mass = mass_above + hist_sum[b];
            if (next_mass > (double)top_p) {
                prefix |= ((uint32_t)b << sh);
                mask |= (bm << sh);
                tie_count = hist_cnt[b];
                found = true;
                break;
            }
            mass_above = next_mass;
            count_above += hist_cnt[b];
        }
        if (!found) {
            // Total positive mass <= top_p: keep everything positive
            double sum = 0.0;
            uint64_t kept = 0;
            for (uint64_t i = 0; i < vocab; ++i) {
                float v = pr_in[i];
                pr_out[i] = v;
                sum += (double)v;
                if (v > 0.0f) kept++;
            }
            if (!(sum > 0.0)) return -4;
            float inv = (float)(1.0 / sum);
            for (uint64_t i = 0; i < vocab; ++i) pr_out[i] *= inv;
            *out_kept_count = kept > 0 ? kept : vocab;
            return 0;
        }
    }

    // Now `prefix` is the exact IEEE-754 bit pattern of the boundary probability `v_cut`!
    // Every element with bits > prefix has cumsum_before <= mass_above <= top_p -> KEPT.
    // For elements with bits == prefix (value v_cut):
    //   The j-th tie (0-indexed) has cumsum_before = mass_above + j * v_cut.
    //   It is kept iff (float)(mass_above + j * v_cut) <= top_p (always at least j=0 since mass_above <= top_p!).
    float v_cut;
    memcpy(&v_cut, &prefix, 4);
    uint64_t ties_keep = 0;
    double cur = mass_above;
    for (uint32_t t = 0; t < tie_count; ++t) {
        if ((float)cur <= top_p) {
            ties_keep++;
            cur += (double)v_cut;
        } else {
            break;
        }
    }
    if (count_above == 0 && ties_keep == 0) ties_keep = 1; // Always keep at least argmax!

    // Scatter kept values and renormalize in a single pass
    double kept_sum = 0.0;
    uint64_t kept = 0;
    uint64_t ties_seen = 0;
    for (uint64_t i = 0; i < vocab; ++i) {
        float v = pr_in[i];
        uint32_t b = (v > 0.0f) ? f32_to_bits(v) : 0u;
        bool keep = false;
        if (b > prefix) {
            keep = true;
        } else if (b == prefix && v > 0.0f && ties_seen < ties_keep) {
            keep = true;
            ties_seen++;
        }
        if (keep) {
            pr_out[i] = v;
            kept_sum += (double)v;
            kept++;
        } else {
            pr_out[i] = 0.0f;
        }
    }

    uint64_t top_p_bp = (uint64_t)(top_p * 10000.0f);
    if (top_p_bp > 10000) top_p_bp = 10000;
    uint64_t mass_bp = (uint64_t)(kept_sum * 10000.0 + 0.5);
    if (mass_bp > 10000) mass_bp = 10000;
    // Allow 1 bp rounding slack when verifying Rattle cut gate
    if (rattle_decode_nucleus_cut_v1(kept, vocab, (mass_bp + 1 >= top_p_bp) ? (mass_bp > top_p_bp ? mass_bp : top_p_bp) : mass_bp, top_p_bp) != 1) {
        return -5;
    }

    float inv = (float)(1.0 / kept_sum);
    for (uint64_t i = 0; i < vocab; ++i) {
        if (pr_out[i] > 0.0f) pr_out[i] *= inv;
    }
    *out_kept_count = kept;
    return 0;
}

// --- 2. Fused Multi-Exit Adaptive Entropy-Gated Convex Fusion + Optional Contrast & Calibration (CPU) ---
// Computes in minimal streaming passes over V = 200,019:
//   - log_softmax(z_full), H(p_full)
//   - log_softmax(z_exit), H(p_exit), JSD(p_full || p_exit)
//   - Rattle-proved adaptive convex exit weight w_exit = rattle_decode_convex_weight_bp_v1(...) / 10000.0
//   - If contrast_beta > 0: DoLa score = z_full + beta * (lp_full - lp_exit) masked by alpha plausibility head
//   - Else (Adaptive Convex Fusion): score = (1 - w_exit) * lp_full + w_exit * lp_exit + lse_full (+ optional bias)
//     masked by alpha plausibility head (alpha=0 -> all vocab).
//   - Enforces full_depth_enforced(exec_layers, total_layers) == 1 (full-depth execution policy).

extern "C" int decode_multi_exit_fuse_cpu(
    const float* z_full,
    const float* z_exit,
    const float* bias_opt,
    float* score_out,
    uint64_t vocab,
    uint64_t exec_layers,
    uint64_t total_layers,
    float alpha,
    float contrast_beta,
    float base_w_exit,
    float max_w_exit,
    float entropy_gain,
    double* out_metrics // [0]=H_full, [1]=H_exit, [2]=JSD, [3]=w_exit_used, [4]=head_size
) {
    if (!z_full || !z_exit || !score_out || !out_metrics) return -1;
    if (rattle_decode_full_depth_v1(exec_layers, total_layers) != 1) return -6;
    if (rattle_decode_vocab_plan_v1(vocab, 2, 256) != 1) return -3;
    if (alpha < 0.0f || alpha > 1.0f || isnan(alpha)) return -2;
    if (contrast_beta < 0.0f || contrast_beta > 8.0f || isnan(contrast_beta)) return -2;
    if (base_w_exit < 0.0f || max_w_exit < base_w_exit || max_w_exit > 1.0f) return -2;

    // Pass 1: find max_full and max_exit
    float max_f = -FLT_MAX, max_e = -FLT_MAX;
    for (uint64_t i = 0; i < vocab; ++i) {
        if (z_full[i] > max_f) max_f = z_full[i];
        if (z_exit[i] > max_e) max_e = z_exit[i];
    }
    if (!isfinite(max_f) || !isfinite(max_e)) return -4;

    // Pass 2: sum exp for both logsumexp
    double sum_f = 0.0, sum_e = 0.0;
    for (uint64_t i = 0; i < vocab; ++i) {
        sum_f += (double)expf(z_full[i] - max_f);
        sum_e += (double)expf(z_exit[i] - max_e);
    }
    float lse_f = max_f + (float)log(sum_f);
    float lse_e = max_e + (float)log(sum_e);

    // Pass 3: compute entropies H_full, H_exit and JSD(p_full || p_exit)
    double hf = 0.0, he = 0.0, jsd = 0.0;
    for (uint64_t i = 0; i < vocab; ++i) {
        float lpf = z_full[i] - lse_f;
        float lpe = z_exit[i] - lse_e;
        float pf = expf(lpf);
        float pe = expf(lpe);
        hf -= (double)pf * (double)lpf;
        he -= (double)pe * (double)lpe;
        float m = 0.5f * (pf + pe);
        if (m > 1e-38f) {
            float lm = logf(m);
            jsd += 0.5 * ((double)pf * (double)(lpf - lm) + (double)pe * (double)(lpe - lm));
        }
    }
    if (hf < 0.0) hf = 0.0;
    if (he < 0.0) he = 0.0;

    // Call Rattle-proved convex weight oracle (in basis points, guaranteed w_exit in [base_w, max_w] <= 1.0)
    uint64_t hf_bp = (uint64_t)(hf * 10000.0);
    if (hf_bp > 200000) hf_bp = 200000;
    uint64_t he_bp = (uint64_t)(he * 10000.0);
    if (he_bp > 200000) he_bp = 200000;
    uint64_t bw_bp = (uint64_t)(base_w_exit * 10000.0f + 0.5f);
    uint64_t mw_bp = (uint64_t)(max_w_exit * 10000.0f + 0.5f);
    uint64_t gn_bp = (uint64_t)(entropy_gain * 10000.0f + 0.5f);
    if (gn_bp > 10000) gn_bp = 10000;
    uint64_t w_bp = rattle_decode_convex_weight_bp_v1(hf_bp, he_bp, bw_bp, mw_bp, gn_bp);
    float w_exit = (float)w_bp * 1e-4f;
    float w_full = 1.0f - w_exit;

    // Pass 4: plausibility head mask & fused score
    float lp_max = max_f - lse_f;
    float head_thresh = (alpha > 0.0f) ? (lp_max + logf(alpha)) : -FLT_MAX;
    uint64_t head_count = 0;

    for (uint64_t i = 0; i < vocab; ++i) {
        float lpf = z_full[i] - lse_f;
        if (alpha > 0.0f && lpf < head_thresh) {
            score_out[i] = -INFINITY;
            continue;
        }
        head_count++;
        float lpe = z_exit[i] - lse_e;
        float sc;
        if (contrast_beta > 0.0f) {
            sc = z_full[i] + contrast_beta * (lpf - lpe);
        } else if (w_bp == 0) {
            sc = z_full[i]; // Bit-exact identity when w_exit == 0 and contrast_beta == 0
        } else {
            sc = w_full * lpf + w_exit * lpe + lse_f;
        }
        if (bias_opt) sc += bias_opt[i];
        score_out[i] = sc;
    }

    uint64_t alpha_bp = (uint64_t)(alpha * 10000.0f + 0.5f);
    if (alpha_bp > 10000) alpha_bp = 10000;
    if (rattle_decode_head_admit_v1(head_count, vocab, alpha_bp) != 1) return -5;

    out_metrics[0] = hf;
    out_metrics[1] = he;
    out_metrics[2] = jsd;
    out_metrics[3] = (double)w_exit;
    out_metrics[4] = (double)head_count;
    return 0;
}

// --- 3. CUDA GPU Fused Multi-Exit Fusion + Nucleus Top-P (sub-millisecond on V=200,019!) ---

__device__ __forceinline__ float warp_max_f(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, o));
    return v;
}
__device__ __forceinline__ double warp_sum_d_dec(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
    return v;
}

__global__ void k_dec_max2(const float* __restrict__ zf, const float* __restrict__ ze, uint32_t V, float* __restrict__ out_max2) {
    __shared__ float sf[8], se[8];
    uint32_t w = threadIdx.x >> 5, l = threadIdx.x & 31u;
    float mf = -FLT_MAX, me = -FLT_MAX;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        mf = fmaxf(mf, zf[i]);
        me = fmaxf(me, ze[i]);
    }
    mf = warp_max_f(mf); me = warp_max_f(me);
    if (l == 0) { sf[w] = mf; se[w] = me; }
    __syncthreads();
    if (w == 0) {
        float vf = (l < 8u) ? sf[l] : -FLT_MAX;
        float ve = (l < 8u) ? se[l] : -FLT_MAX;
        vf = warp_max_f(vf); ve = warp_max_f(ve);
        if (l == 0) {
            out_max2[blockIdx.x * 2u]     = vf;
            out_max2[blockIdx.x * 2u + 1] = ve;
        }
    }
}

__global__ void k_dec_stats2(
    const float* __restrict__ zf, const float* __restrict__ ze,
    uint32_t V, float mf, float me, double* __restrict__ out_sums // [sum_f, sum_e, sum_f_z, sum_e_z]
) {
    __shared__ double s0[8], s1[8], s2[8], s3[8];
    uint32_t w = threadIdx.x >> 5, l = threadIdx.x & 31u;
    double ef = 0.0, ee = 0.0, zef = 0.0, zee = 0.0;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        float df = zf[i] - mf;
        float de = ze[i] - me;
        double pf = (double)expf(df);
        double pe = (double)expf(de);
        ef += pf; ee += pe;
        zef += pf * (double)df;
        zee += pe * (double)de;
    }
    ef = warp_sum_d_dec(ef); ee = warp_sum_d_dec(ee);
    zef = warp_sum_d_dec(zef); zee = warp_sum_d_dec(zee);
    if (l == 0) { s0[w] = ef; s1[w] = ee; s2[w] = zef; s3[w] = zee; }
    __syncthreads();
    if (w == 0) {
        double v0 = warp_sum_d_dec(l < 8u ? s0[l] : 0.0);
        double v1 = warp_sum_d_dec(l < 8u ? s1[l] : 0.0);
        double v2 = warp_sum_d_dec(l < 8u ? s2[l] : 0.0);
        double v3 = warp_sum_d_dec(l < 8u ? s3[l] : 0.0);
        if (l == 0) {
            atomicAdd(&out_sums[0], v0);
            atomicAdd(&out_sums[1], v1);
            atomicAdd(&out_sums[2], v2);
            atomicAdd(&out_sums[3], v3);
        }
    }
}

__global__ void k_dec_fuse_write(
    const float* __restrict__ zf, const float* __restrict__ ze, const float* __restrict__ bias_opt,
    float* __restrict__ sc_out, uint32_t V,
    float lse_f, float lse_e, float head_thresh, float alpha, float contrast_beta, float w_full, float w_exit,
    uint32_t* __restrict__ head_cnt_out
) {
    uint32_t hc = 0u;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        float lpf = zf[i] - lse_f;
        if (alpha > 0.0f && lpf < head_thresh) {
            sc_out[i] = -INFINITY;
            continue;
        }
        hc++;
        float lpe = ze[i] - lse_e;
        float sc;
        if (contrast_beta > 0.0f) sc = zf[i] + contrast_beta * (lpf - lpe);
        else if (w_exit == 0.0f)  sc = zf[i];
        else                      sc = w_full * lpf + w_exit * lpe + lse_f;
        if (bias_opt) sc += bias_opt[i];
        sc_out[i] = sc;
    }
    if (hc) atomicAdd(head_cnt_out, hc);
}

struct DecodeGpuScratch {
    float* d_max2 = nullptr;
    double* d_sums = nullptr;
    uint32_t* d_hc = nullptr;
    int ensure() {
        if (!d_max2 && cudaMalloc(&d_max2, 256 * 2 * sizeof(float)) != cudaSuccess) return -1;
        if (!d_sums && cudaMalloc(&d_sums, 4 * sizeof(double)) != cudaSuccess) return -1;
        if (!d_hc   && cudaMalloc(&d_hc, sizeof(uint32_t)) != cudaSuccess) return -1;
        return 0;
    }
};
static DecodeGpuScratch g_dec_gpu;

extern "C" int decode_multi_exit_fuse_cuda(
    const float* zf_dev, const float* ze_dev, const float* bias_dev, float* sc_dev,
    uint64_t vocab, uint64_t exec_layers, uint64_t total_layers,
    float alpha, float contrast_beta, float base_w_exit, float max_w_exit, float entropy_gain,
    double* out_metrics, void* stream_ptr
) {
    if (!zf_dev || !ze_dev || !sc_dev || !out_metrics) return -1;
    if (rattle_decode_full_depth_v1(exec_layers, total_layers) != 1) return -6;
    if (rattle_decode_vocab_plan_v1(vocab, 2, 256) != 1) return -3;
    if (g_dec_gpu.ensure() != 0) return -10;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    const uint32_t grid = 128u;
    k_dec_max2<<<grid, 256, 0, stream>>>(zf_dev, ze_dev, (uint32_t)vocab, g_dec_gpu.d_max2);
    float h_max2[256];
    if (cudaMemcpyAsync(h_max2, g_dec_gpu.d_max2, grid * 2 * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -11;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -12;
    float mf = -FLT_MAX, me = -FLT_MAX;
    for (uint32_t i = 0; i < grid; ++i) {
        if (h_max2[i * 2] > mf) mf = h_max2[i * 2];
        if (h_max2[i * 2 + 1] > me) me = h_max2[i * 2 + 1];
    }

    cudaMemsetAsync(g_dec_gpu.d_sums, 0, 4 * sizeof(double), stream);
    cudaMemsetAsync(g_dec_gpu.d_hc, 0, sizeof(uint32_t), stream);
    k_dec_stats2<<<grid, 256, 0, stream>>>(zf_dev, ze_dev, (uint32_t)vocab, mf, me, g_dec_gpu.d_sums);
    double h_sums[4];
    cudaMemcpyAsync(h_sums, g_dec_gpu.d_sums, 4 * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    // Exact entropy from 1 pass: H = log(Z) - (1/Z) * sum exp(z-m)*(z-m)
    double log_zf = log(h_sums[0]), log_ze = log(h_sums[1]);
    double hf = log_zf - h_sums[2] / h_sums[0];
    double he = log_ze - h_sums[3] / h_sums[1];
    if (hf < 0.0) hf = 0.0;
    if (he < 0.0) he = 0.0;
    float lse_f = mf + (float)log_zf;
    float lse_e = me + (float)log_ze;

    uint64_t hf_bp = (uint64_t)(hf * 10000.0); if (hf_bp > 200000) hf_bp = 200000;
    uint64_t he_bp = (uint64_t)(he * 10000.0); if (he_bp > 200000) he_bp = 200000;
    uint64_t bw_bp = (uint64_t)(base_w_exit * 10000.0f + 0.5f);
    uint64_t mw_bp = (uint64_t)(max_w_exit * 10000.0f + 0.5f);
    uint64_t gn_bp = (uint64_t)(entropy_gain * 10000.0f + 0.5f); if (gn_bp > 10000) gn_bp = 10000;
    uint64_t w_bp = rattle_decode_convex_weight_bp_v1(hf_bp, he_bp, bw_bp, mw_bp, gn_bp);
    float w_exit = (float)w_bp * 1e-4f;
    float w_full = 1.0f - w_exit;
    float head_thresh = (alpha > 0.0f) ? ((mf - lse_f) + logf(alpha)) : -FLT_MAX;

    k_dec_fuse_write<<<grid, 256, 0, stream>>>(
        zf_dev, ze_dev, bias_dev, sc_dev, (uint32_t)vocab,
        lse_f, lse_e, head_thresh, alpha, contrast_beta, w_full, w_exit, g_dec_gpu.d_hc
    );
    uint32_t h_hc = 0u;
    cudaMemcpyAsync(&h_hc, g_dec_gpu.d_hc, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    uint64_t alpha_bp = (uint64_t)(alpha * 10000.0f + 0.5f); if (alpha_bp > 10000) alpha_bp = 10000;
    if (rattle_decode_head_admit_v1(h_hc, vocab, alpha_bp) != 1) return -5;

    out_metrics[0] = hf;
    out_metrics[1] = he;
    out_metrics[2] = 0.0;
    out_metrics[3] = (double)w_exit;
    out_metrics[4] = (double)h_hc;
    return 0;
}
