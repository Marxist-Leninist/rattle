// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Vec = std::vector<float>;

constexpr int L = 4;
constexpr int W = 128;
constexpr int H = 256;
constexpr int V = 256;
constexpr int T = 256;
constexpr int NH = 4;
constexpr int HD = 32;
static_assert(NH * HD == W, "NH * HD == W");

constexpr int E_OFF = 0;
constexpr int E_SZ = V * W; // 32,768

// Per-layer layout (132,480 params per layer, identical for Dyadic & Transformer)
constexpr int L_LN1_W = 0;                 // 128
constexpr int L_LN1_B = L_LN1_W + W;       // 128
constexpr int L_MIX_W = L_LN1_B + W;       // 3*W * W = 49,152
constexpr int L_MIX_B = L_MIX_W + 3*W*W;   // 3*W = 384
constexpr int L_PRJ_W = L_MIX_B + 3*W;     // W * W = 16,384
constexpr int L_PRJ_B = L_PRJ_W + W*W;     // W = 128
constexpr int L_LN2_W = L_PRJ_B + W;       // 128
constexpr int L_LN2_B = L_LN2_W + W;       // 128
constexpr int L_UP_W  = L_LN2_B + W;       // H * W = 32,768
constexpr int L_UP_B  = L_UP_W + H*W;      // H = 256
constexpr int L_DN_W  = L_UP_B + H;        // W * H = 32,768
constexpr int L_DN_B  = L_DN_W + W*H;      // W = 128
constexpr int L_TAP_W = L_DN_B + W;        // 8 * W = 1,024 learned per-channel dyadic tap weights
constexpr int LAYER_STRIDE = L_TAP_W + 8*W; // 133,504
static_assert(LAYER_STRIDE == 133504, "layer stride");

constexpr int FLN_W = E_SZ + L * LAYER_STRIDE; // 566,784
constexpr int FLN_B = FLN_W + W;               // 566,912
constexpr int P = FLN_B + W;                   // 567,040
static_assert(P == 567040, "exact 567,040 params (2215 * 256)");
static_assert(P % 256 == 0, "divisible by 256");

constexpr int DYADIC_DELAYS[8] = {1, 2, 4, 8, 16, 32, 64, 128};

inline void req(bool b, const char* msg) {
    if (!b) throw std::runtime_error(msg);
}

inline int layer_base(int l) { return E_SZ + l * LAYER_STRIDE; }

// Bits 0..3: layer attention mask (0 = Rattle Weighted Dyadic, 1 = Causal Attention)
// Bit 4 (16): use_rope (apply RoPE to Q/K in Attention layers, zero additive pos)
inline bool layer_is_dyadic(int mode, int l) { return ((mode >> l) & 1) == 0; }
inline bool mode_uses_rope(int mode) { return (mode & 16) != 0; }
inline int mode_attn_mask(int mode) { return mode & 15; }

inline int parse_mode_mask(const std::string& s) {
    if (s == "dyadic")           return 0;   // WD-WD-WD-WD
    if (s == "transformer")      return 15;  // A-A-A-A (additive sinusoidal PE)
    if (s == "hybrid_ddad")      return 4;   // WD-WD-A-WD (additive PE)
    if (s == "hybrid_dadd")      return 2;
    if (s == "hybrid_ddda")      return 8;
    if (s == "hybrid_dada")      return 10;
    if (s == "rope_transformer") return 31;  // A_rope-A_rope-A_rope-A_rope (pure Llama-style RoPE)
    if (s == "rope_hybrid_ddad") return 20;  // WD-WD-A_rope-WD (3 Rattle WD + 1 RoPE Attn)
    if (s == "rope_hybrid_dada") return 26;  // WD-A_rope-WD-A_rope (2 Rattle WD + 2 RoPE Attn)
    return -1;
}

inline void make_rope_tables(Vec& rcos, Vec& rsin) {
    int half = HD / 2;
    rcos.assign(T * half, 0.f);
    rsin.assign(T * half, 0.f);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < half; ++i) {
            double freq = std::pow(10000.0, -2.0 * i / (double)HD);
            double ang = (double)t * freq;
            rcos[t * half + i] = (float)std::cos(ang);
            rsin[t * half + i] = (float)std::sin(ang);
        }
    }
}

inline void cpu_rope_qk(float* mix3, const Vec& rcos, const Vec& rsin, int B, bool inverse) {
    int half = HD / 2;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            int r = b * T + t;
            for (int h = 0; h < NH; ++h) {
                for (int i = 0; i < half; ++i) {
                    float c = rcos[t * half + i];
                    float s = inverse ? -rsin[t * half + i] : rsin[t * half + i];
                    int qo = r * 3 * W + h * HD + 2 * i;
                    float q0 = mix3[qo], q1 = mix3[qo + 1];
                    mix3[qo] = q0 * c - q1 * s; mix3[qo + 1] = q0 * s + q1 * c;
                    int ko = r * 3 * W + W + h * HD + 2 * i;
                    float k0 = mix3[ko], k1 = mix3[ko + 1];
                    mix3[ko] = k0 * c - k1 * s; mix3[ko + 1] = k0 * s + k1 * c;
                }
            }
        }
    }
}

inline Vec make_pos() {
    Vec pos(T * W, 0.f);
    const float pos_scale = 0.025f;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < W / 2; ++k) {
            double freq = std::pow(10000.0, -2.0 * k / (double)W);
            double ang = (double)t * freq;
            pos[t * W + 2 * k] = (float)(std::sin(ang) * pos_scale);
            pos[t * W + 2 * k + 1] = (float)(std::cos(ang) * pos_scale);
        }
    }
    return pos;
}

inline Vec init_weights(uint64_t seed) {
    Vec p(P, 0.f);
    std::mt19937_64 rng(seed);
    auto gauss = [&](float stdv) -> float {
        double u1 = ((rng() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = ((rng() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2) * stdv);
    };
    const float emb_std = 0.05f;
    const float base_std = 0.02f;
    const float res_std = 0.02f / std::sqrt(2.0f * (float)L);
    for (int i = 0; i < E_SZ; ++i) p[E_OFF + i] = gauss(emb_std);
    for (int l = 0; l < L; ++l) {
        int b = layer_base(l);
        for (int c = 0; c < W; ++c) { p[b + L_LN1_W + c] = 1.f; p[b + L_LN2_W + c] = 1.f; }
        for (int i = 0; i < 3 * W * W; ++i) p[b + L_MIX_W + i] = gauss(base_std);
        for (int i = 0; i < W * W; ++i) p[b + L_PRJ_W + i] = gauss(res_std);
        for (int i = 0; i < H * W; ++i) p[b + L_UP_W + i] = gauss(base_std);
        for (int i = 0; i < W * H; ++i) p[b + L_DN_W + i] = gauss(res_std);
        for (int i = 0; i < 8 * W; ++i) p[b + L_TAP_W + i] = 0.125f;
    }
    for (int c = 0; c < W; ++c) p[FLN_W + c] = 1.f;
    return p;
}

inline float lr_schedule(int step, int total_steps, float max_lr = 1.5e-3f, float min_lr = 1.5e-4f, int warmup = 20) {
    if (step <= warmup) return max_lr * ((float)step / (float)std::max(1, warmup));
    if (total_steps <= warmup) return max_lr;
    double prog = std::min(1.0, (double)(step - warmup) / (double)(total_steps - warmup));
    return (float)(min_lr + 0.5 * (max_lr - min_lr) * (1.0 + std::cos(3.14159265358979323846 * prog)));
}

// ============================================================
// Independent Plain-C++ CPU Reference (for 1-step parity check)
// ============================================================
struct CPURefResult {
    double bpb = 0.0;
    double acc = 0.0;
    Vec grad;
    Vec p_next, m_next, v_next;
};

inline void cpu_linear_fwd(const float* x, const float* w, const float* b, float* y, int M, int K, int N) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float s = 0.f;
            for (int k = 0; k < K; ++k) s += x[m * K + k] * w[n * K + k];
            y[m * N + n] = s + (b ? b[n] : 0.f);
        }
    }
}

inline void cpu_linear_bwd(const float* x, const float* dy, const float* w, float* dx, float* dw, float* db, int M, int K, int N, bool accum_dx) {
    if (!accum_dx) std::fill(dx, dx + M * K, 0.f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float g = dy[m * N + n];
            if (db) db[n] += g;
            for (int k = 0; k < K; ++k) {
                dw[n * K + k] += g * x[m * K + k];
                dx[m * K + k] += g * w[n * K + k];
            }
        }
    }
}

inline void cpu_ln_fwd(const float* x, const float* w, const float* b, float* y, float* xh, float* inv, int R) {
    for (int j = 0; j < R; ++j) {
        float mean = 0.f;
        for (int c = 0; c < W; ++c) mean += x[j * W + c];
        mean /= (float)W;
        float ss = 0.f;
        for (int c = 0; c < W; ++c) { float d = x[j * W + c] - mean; ss += d * d; }
        float q = 1.f / std::sqrt(ss / (float)W + 1e-5f);
        inv[j] = q;
        for (int c = 0; c < W; ++c) {
            float z = (x[j * W + c] - mean) * q;
            xh[j * W + c] = z;
            y[j * W + c] = z * w[c] + b[c];
        }
    }
}

inline void cpu_ln_bwd(const float* xh, const float* inv, const float* dy, const float* w, float* dx, float* dw, float* db, int R) {
    for (int j = 0; j < R; ++j) {
        float m1 = 0.f, m2 = 0.f;
        for (int c = 0; c < W; ++c) {
            float g = dy[j * W + c];
            float q = g * w[c];
            dw[c] += g * xh[j * W + c];
            db[c] += g;
            m1 += q;
            m2 += q * xh[j * W + c];
        }
        m1 /= (float)W; m2 /= (float)W;
        for (int c = 0; c < W; ++c) {
            float q = dy[j * W + c] * w[c];
            dx[j * W + c] = inv[j] * (q - m1 - m2 * xh[j * W + c]);
        }
    }
}

inline CPURefResult cpu_ref_step(
    int mode, // 0=dyadic, 1=transformer
    const Vec& p, const Vec& m_in, const Vec& v_in, const Vec& pos,
    const uint8_t* x, const float* mask, int B, int step, float lr, float clip_norm = 1.0f
) {
    int R = B * T;
    Vec dp(P, 0.f);
    std::vector<Vec> z_in(L, Vec(R * W)), ln1_y(L, Vec(R * W)), ln1_xh(L, Vec(R * W)), ln1_inv(L, Vec(R));
    std::vector<Vec> mix3(L, Vec(R * 3 * W)), u(L, Vec(R * W));
    std::vector<Vec> loc(L), val(L), gate(L), attn(L);
    std::vector<Vec> z_mid(L, Vec(R * W)), ln2_y(L, Vec(R * W)), ln2_xh(L, Vec(R * W)), ln2_inv(L, Vec(R));
    std::vector<Vec> ff_pre(L, Vec(R * H)), ff_act(L, Vec(R * H));

    Vec rcos, rsin;
    make_rope_tables(rcos, rsin);
    bool use_rope = mode_uses_rope(mode);
    Vec z(R * W, 0.f);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t) {
            int tok = x[b * (T + 1) + t];
            for (int c = 0; c < W; ++c) z[(b * T + t) * W + c] = p[E_OFF + tok * W + c] + (use_rope ? 0.f : pos[t * W + c]);
        }

    for (int l = 0; l < L; ++l) {
        int lb = layer_base(l);
        z_in[l] = z;
        cpu_ln_fwd(z.data(), p.data() + lb + L_LN1_W, p.data() + lb + L_LN1_B, ln1_y[l].data(), ln1_xh[l].data(), ln1_inv[l].data(), R);
        cpu_linear_fwd(ln1_y[l].data(), p.data() + lb + L_MIX_W, p.data() + lb + L_MIX_B, mix3[l].data(), R, W, 3 * W);

        if (layer_is_dyadic(mode, l)) {
            loc[l].resize(R * W); val[l].resize(R * W); gate[l].resize(R * W);
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < W; ++c) {
                    loc[l][r * W + c] = mix3[l][r * 3 * W + c];
                    val[l][r * W + c] = mix3[l][r * 3 * W + W + c];
                    gate[l][r * W + c] = 1.f / (1.f + std::exp(-mix3[l][r * 3 * W + 2 * W + c]));
                }
            for (int b = 0; b < B; ++b)
                for (int t = 0; t < T; ++t)
                    for (int c = 0; c < W; ++c) {
                        int idx = (b * T + t) * W + c;
                        float far = 0.f;
                        for (int k = 0; k < 8; ++k) {
                            int d = DYADIC_DELAYS[k];
                            if (t >= d) far += val[l][idx - d * W] * p[lb + L_TAP_W + k * W + c];
                        }
                        float g = gate[l][idx];
                        u[l][idx] = loc[l][idx] * (1.f - g) + far * g;
                    }
        } else {
            if (use_rope) cpu_rope_qk(mix3[l].data(), rcos, rsin, B, false);
            attn[l].assign(B * NH * T * T, 0.f);
            float scale = 1.f / std::sqrt((float)HD);
            for (int b = 0; b < B; ++b)
                for (int h = 0; h < NH; ++h)
                    for (int t = 0; t < T; ++t) {
                        float mx = -1e30f;
                        float* arow = attn[l].data() + ((b * NH + h) * T + t) * T;
                        const float* qrow = mix3[l].data() + (b * T + t) * 3 * W + h * HD;
                        for (int s = 0; s <= t; ++s) {
                            const float* krow = mix3[l].data() + (b * T + s) * 3 * W + W + h * HD;
                            float dot = 0.f;
                            for (int d = 0; d < HD; ++d) dot += qrow[d] * krow[d];
                            arow[s] = dot * scale;
                            if (arow[s] > mx) mx = arow[s];
                        }
                        float sm = 0.f;
                        for (int s = 0; s <= t; ++s) { arow[s] = std::exp(arow[s] - mx); sm += arow[s]; }
                        for (int s = 0; s <= t; ++s) arow[s] /= sm;
                        float* urow = u[l].data() + (b * T + t) * W + h * HD;
                        for (int d = 0; d < HD; ++d) {
                            float acc = 0.f;
                            for (int s = 0; s <= t; ++s) acc += arow[s] * mix3[l][(b * T + s) * 3 * W + 2 * W + h * HD + d];
                            urow[d] = acc;
                        }
                    }
        }

        Vec prj(R * W);
        cpu_linear_fwd(u[l].data(), p.data() + lb + L_PRJ_W, p.data() + lb + L_PRJ_B, prj.data(), R, W, W);
        for (int i = 0; i < R * W; ++i) z_mid[l][i] = z[i] + prj[i];
        cpu_ln_fwd(z_mid[l].data(), p.data() + lb + L_LN2_W, p.data() + lb + L_LN2_B, ln2_y[l].data(), ln2_xh[l].data(), ln2_inv[l].data(), R);
        cpu_linear_fwd(ln2_y[l].data(), p.data() + lb + L_UP_W, p.data() + lb + L_UP_B, ff_pre[l].data(), R, W, H);
        for (int i = 0; i < R * H; ++i) {
            float v = ff_pre[l][i];
            ff_act[l][i] = 0.5f * v * (1.f + std::erf(v * 0.7071067811865475f));
        }
        Vec dn(R * W);
        cpu_linear_fwd(ff_act[l].data(), p.data() + lb + L_DN_W, p.data() + lb + L_DN_B, dn.data(), R, H, W);
        for (int i = 0; i < R * W; ++i) z[i] = z_mid[l][i] + dn[i];
    }

    Vec fln_y(R * W), fln_xh(R * W), fln_inv(R);
    cpu_ln_fwd(z.data(), p.data() + FLN_W, p.data() + FLN_B, fln_y.data(), fln_xh.data(), fln_inv.data(), R);
    Vec logits(R * V);
    cpu_linear_fwd(fln_y.data(), p.data() + E_OFF, nullptr, logits.data(), R, W, V);

    double mask_sum = 0.0;
    for (int r = 0; r < R; ++r) mask_sum += mask ? (double)mask[r] : 1.0;
    float inv_ms = mask_sum > 0.0 ? (float)(1.0 / mask_sum) : 0.f;

    Vec dlogits(R * V, 0.f);
    double nll_sum = 0.0, acc_sum = 0.0;
    for (int r = 0; r < R; ++r) {
        int b = r / T, t = r % T;
        int tgt = x[b * (T + 1) + t + 1];
        float mw = mask ? mask[r] : 1.f;
        if (mw <= 0.f) continue;
        const float* lr = logits.data() + r * V;
        float mx = lr[0]; int argmax = 0;
        for (int v = 1; v < V; ++v) if (lr[v] > mx) { mx = lr[v]; argmax = v; }
        float sm = 0.f;
        for (int v = 0; v < V; ++v) sm += std::exp(lr[v] - mx);
        double lse = (double)mx + std::log((double)sm);
        nll_sum += (lse - (double)lr[tgt]) * mw;
        acc_sum += (argmax == tgt ? 1.0 : 0.0) * mw;
        for (int v = 0; v < V; ++v) {
            float pr = std::exp(lr[v] - mx) / sm;
            dlogits[r * V + v] = (pr - (v == tgt ? 1.f : 0.f)) * mw * inv_ms;
        }
    }

    Vec dfln_y(R * W, 0.f);
    cpu_linear_bwd(fln_y.data(), dlogits.data(), p.data() + E_OFF, dfln_y.data(), dp.data() + E_OFF, nullptr, R, W, V, false);
    Vec dz(R * W, 0.f);
    cpu_ln_bwd(fln_xh.data(), fln_inv.data(), dfln_y.data(), p.data() + FLN_W, dz.data(), dp.data() + FLN_W, dp.data() + FLN_B, R);

    for (int l = L - 1; l >= 0; --l) {
        int lb = layer_base(l);
        Vec dff_act(R * H, 0.f);
        cpu_linear_bwd(ff_act[l].data(), dz.data(), p.data() + lb + L_DN_W, dff_act.data(), dp.data() + lb + L_DN_W, dp.data() + lb + L_DN_B, R, H, W, false);
        Vec dff_pre(R * H, 0.f);
        for (int i = 0; i < R * H; ++i) {
            float v = ff_pre[l][i];
            float gg = 0.5f * (1.f + std::erf(v * 0.7071067811865475f)) + v * 0.3989422804014327f * std::exp(-0.5f * v * v);
            dff_pre[i] = dff_act[i] * gg;
        }
        Vec dln2_y(R * W, 0.f);
        cpu_linear_bwd(ln2_y[l].data(), dff_pre.data(), p.data() + lb + L_UP_W, dln2_y.data(), dp.data() + lb + L_UP_W, dp.data() + lb + L_UP_B, R, W, H, false);
        Vec dz_mid(R * W, 0.f);
        cpu_ln_bwd(ln2_xh[l].data(), ln2_inv[l].data(), dln2_y.data(), p.data() + lb + L_LN2_W, dz_mid.data(), dp.data() + lb + L_LN2_W, dp.data() + lb + L_LN2_B, R);
        for (int i = 0; i < R * W; ++i) dz_mid[i] += dz[i];

        Vec du(R * W, 0.f);
        cpu_linear_bwd(u[l].data(), dz_mid.data(), p.data() + lb + L_PRJ_W, du.data(), dp.data() + lb + L_PRJ_W, dp.data() + lb + L_PRJ_B, R, W, W, false);

        Vec dmix3(R * 3 * W, 0.f);
        if (layer_is_dyadic(mode, l)) {
            for (int b = 0; b < B; ++b)
                for (int t = 0; t < T; ++t)
                    for (int c = 0; c < W; ++c) {
                        int idx = (b * T + t) * W + c;
                        float far = 0.f;
                        for (int k = 0; k < 8; ++k) {
                            int d = DYADIC_DELAYS[k];
                            if (t >= d) far += val[l][idx - d * W] * p[lb + L_TAP_W + k * W + c];
                        }
                        float g = gate[l][idx], duv = du[idx];
                        float dl = duv * (1.f - g);
                        float dg = ((duv * far) - (duv * loc[l][idx])) * (1.f - g) * g;
                        float dv = 0.f;
                        for (int k = 7; k >= 0; --k) {
                            int d = DYADIC_DELAYS[k];
                            if (t + d < T) {
                                int dst = idx + d * W;
                                dv += (gate[l][dst] * du[dst]) * p[lb + L_TAP_W + k * W + c];
                            }
                        }
                        dmix3[(b * T + t) * 3 * W + c] = dl;
                        dmix3[(b * T + t) * 3 * W + W + c] = dv;
                        dmix3[(b * T + t) * 3 * W + 2 * W + c] = dg;
                    }
            for (int k = 0; k < 8; ++k) {
                int d = DYADIC_DELAYS[k];
                for (int c = 0; c < W; ++c) {
                    float acc = 0.f;
                    for (int b = 0; b < B; ++b) {
                        for (int t = d; t < T; ++t) {
                            int dst = (b * T + t) * W + c;
                            int src = dst - d * W;
                            acc += (gate[l][dst] * du[dst]) * val[l][src];
                        }
                    }
                    dp[lb + L_TAP_W + k * W + c] = acc;
                }
            }
        } else {
            float scale = 1.f / std::sqrt((float)HD);
            Vec dS(B * NH * T * T, 0.f);
            for (int b = 0; b < B; ++b)
                for (int h = 0; h < NH; ++h) {
                    for (int t = 0; t < T; ++t) {
                        const float* arow = attn[l].data() + ((b * NH + h) * T + t) * T;
                        float* dsrow = dS.data() + ((b * NH + h) * T + t) * T;
                        const float* durow = du.data() + (b * T + t) * W + h * HD;
                        float dot_a = 0.f;
                        for (int s = 0; s <= t; ++s) {
                            const float* vrow = mix3[l].data() + (b * T + s) * 3 * W + 2 * W + h * HD;
                            float da = 0.f;
                            for (int d = 0; d < HD; ++d) da += durow[d] * vrow[d];
                            dsrow[s] = da;
                            dot_a += arow[s] * da;
                        }
                        for (int s = 0; s <= t; ++s) dsrow[s] = arow[s] * (dsrow[s] - dot_a) * scale;
                        float* dqrow = dmix3.data() + (b * T + t) * 3 * W + h * HD;
                        for (int d = 0; d < HD; ++d) {
                            float acc = 0.f;
                            for (int s = 0; s <= t; ++s) acc += dsrow[s] * mix3[l][(b * T + s) * 3 * W + W + h * HD + d];
                            dqrow[d] = acc;
                        }
                    }
                    for (int s = 0; s < T; ++s) {
                        float* dkrow = dmix3.data() + (b * T + s) * 3 * W + W + h * HD;
                        float* dvrow = dmix3.data() + (b * T + s) * 3 * W + 2 * W + h * HD;
                        for (int d = 0; d < HD; ++d) {
                            float ak = 0.f, av = 0.f;
                            for (int t = s; t < T; ++t) {
                                int ai = ((b * NH + h) * T + t) * T + s;
                                ak += dS[ai] * mix3[l][(b * T + t) * 3 * W + h * HD + d];
                                av += attn[l][ai] * du[(b * T + t) * W + h * HD + d];
                            }
                            dkrow[d] = ak;
                            dvrow[d] = av;
                        }
                    }
                }
        }

        if (!layer_is_dyadic(mode, l) && use_rope) cpu_rope_qk(dmix3.data(), rcos, rsin, B, true);
        Vec dln1_y(R * W, 0.f);
        cpu_linear_bwd(ln1_y[l].data(), dmix3.data(), p.data() + lb + L_MIX_W, dln1_y.data(), dp.data() + lb + L_MIX_W, dp.data() + lb + L_MIX_B, R, W, 3 * W, false);
        Vec dz_prev(R * W, 0.f);
        cpu_ln_bwd(ln1_xh[l].data(), ln1_inv[l].data(), dln1_y.data(), p.data() + lb + L_LN1_W, dz_prev.data(), dp.data() + lb + L_LN1_W, dp.data() + lb + L_LN1_B, R);
        for (int i = 0; i < R * W; ++i) dz[i] = dz_mid[i] + dz_prev[i];
    }

    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t) {
            int tok = x[b * (T + 1) + t];
            for (int c = 0; c < W; ++c) dp[E_OFF + tok * W + c] += dz[(b * T + t) * W + c];
        }

    // Global L2 gradient clip
    if (clip_norm > 0.f) {
        double ss = 0.0;
        for (int i = 0; i < P; ++i) ss += (double)dp[i] * (double)dp[i];
        float norm = (float)std::sqrt(ss);
        if (norm > clip_norm) {
            float sc = clip_norm / norm;
            for (int i = 0; i < P; ++i) dp[i] *= sc;
        }
    }

    // Exact AdamW step matching Rattle adamw_step_f32_n562944
    float decay = 1.f - lr * 0.01f;
    float beta2 = 0.999f, one_beta1 = 0.1f, one_beta2 = 0.001f;
    float step_size = (float)(lr / (1.0 - std::pow(0.9, step)));
    float bias2sqrt = (float)std::sqrt(1.0 - std::pow(0.999, step));
    float eps = 1e-8f;
    Vec po(P), mo(P), vo(P);
    for (int i = 0; i < P; ++i) {
        float g = dp[i];
        float mn = m_in[i] + (g - m_in[i]) * one_beta1;
        float vn = v_in[i] * beta2 + g * g * one_beta2;
        float den = std::sqrt(vn) / bias2sqrt + eps;
        po[i] = p[i] * decay - (step_size * mn) / den;
        mo[i] = mn;
        vo[i] = vn;
    }

    CPURefResult res;
    res.bpb = (nll_sum / std::max(1.0, mask_sum)) / std::log(2.0);
    res.acc = acc_sum / std::max(1.0, mask_sum);
    res.grad = std::move(dp);
    res.p_next = std::move(po);
    res.m_next = std::move(mo);
    res.v_next = std::move(vo);
    return res;
}
