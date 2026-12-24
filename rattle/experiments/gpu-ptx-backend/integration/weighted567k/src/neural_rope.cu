// SPDX-License-Identifier: Apache-2.0
// Scaled 4-layer W=128 H=256 T=256 matched Dyadic & Causal-Transformer CUDA kernels.
// Rattle-emitted sm75 PTX/cubins handle dyadic_mixer_f32_t256_w128,
// dyadic_backward_f32_t256_w128, and adamw_step_f32_n562944 (shared by both models).
// This CUDA C++ file handles tiled GEMM, LayerNorm, GELU, Cross-Entropy, and Causal Attention.
#define G __attribute__((global))
#define D __attribute__((device)) __attribute__((always_inline)) inline
#define SH __attribute__((shared))
using U = unsigned;

D U tidx(){ U v; asm("mov.u32 %0, %%tid.x;":"=r"(v)); return v; }
D U tidy(){ U v; asm("mov.u32 %0, %%tid.y;":"=r"(v)); return v; }
D U bidx(){ U v; asm("mov.u32 %0, %%ctaid.x;":"=r"(v)); return v; }
D U bidy(){ U v; asm("mov.u32 %0, %%ctaid.y;":"=r"(v)); return v; }
D U bdimx(){ U v; asm("mov.u32 %0, %%ntid.x;":"=r"(v)); return v; }
D U gid(){ return bidx() * bdimx() + tidx(); }
D void sync(){ asm volatile("bar.sync 0;"); }

D float exp1(float x){
    float y = x * 1.4426950408889634f, r;
    asm("ex2.approx.f32 %0, %1;":"=f"(r):"f"(y));
    return r;
}
D float log1(float x){
    float y;
    asm("lg2.approx.f32 %0, %1;":"=f"(y):"f"(x));
    return y * 0.6931471805599453f;
}
D float sqr(float x){ return __builtin_sqrtf(x); }
D float erf1(float x){
    float a = x < 0.f ? -x : x;
    float t = 1.f / (1.f + 0.3275911f * a);
    float p = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float r = 1.f - p * exp1(-a * a);
    return x < 0.f ? -r : r;
}

// 16x16 tiled GEMM: Y[M, N] = X[M, K] @ W[N, K]^T + (bias ? bias[N] : 0)
extern "C" G void gemm_nt_bias(const float* X, const float* W, const float* bias, float* Y, U M, U K, U N) {
    SH float As[16][16];
    SH float Bs[16][16];
    U tx = tidx(), ty = tidy();
    U row = bidy() * 16 + ty;
    U col = bidx() * 16 + tx;
    float acc = 0.f;
    U tiles = (K + 15) / 16;
    for (U t = 0; t < tiles; ++t) {
        U kA = t * 16 + tx;
        U kB = t * 16 + ty;
        As[ty][tx] = (row < M && kA < K) ? X[row * K + kA] : 0.f;
        Bs[ty][tx] = (col < N && kB < K) ? W[col * K + kB] : 0.f;
        sync();
        for (U k = 0; k < 16; ++k) acc += As[ty][k] * Bs[k][tx];
        sync();
    }
    if (row < M && col < N) {
        Y[row * N + col] = acc + (bias ? bias[col] : 0.f);
    }
}

// 16x16 tiled GEMM: C[M, N] = (accum ? C : 0) + A[M, K] @ B[K, N]
extern "C" G void gemm_nn(const float* A, const float* B, float* C, U M, U K, U N, U accum) {
    SH float As[16][16];
    SH float Bs[16][16];
    U tx = tidx(), ty = tidy();
    U row = bidy() * 16 + ty;
    U col = bidx() * 16 + tx;
    float acc = 0.f;
    U tiles = (K + 15) / 16;
    for (U t = 0; t < tiles; ++t) {
        U kA = t * 16 + tx;
        U kB = t * 16 + ty;
        As[ty][tx] = (row < M && kA < K) ? A[row * K + kA] : 0.f;
        Bs[ty][tx] = (kB < K && col < N) ? B[kB * N + col] : 0.f;
        sync();
        for (U k = 0; k < 16; ++k) acc += As[ty][k] * Bs[k][tx];
        sync();
    }
    if (row < M && col < N) {
        if (accum) C[row * N + col] += acc;
        else C[row * N + col] = acc;
    }
}

// 16x16 tiled GEMM: dW[Out, In] += dY[M, Out]^T @ X[M, In]
extern "C" G void gemm_tn_acc(const float* dY, const float* X, float* dW, U M, U Out, U In) {
    SH float As[16][16];
    SH float Bs[16][16];
    U tx = tidx(), ty = tidy();
    U o = bidy() * 16 + ty;
    U i = bidx() * 16 + tx;
    float acc = 0.f;
    U tiles = (M + 15) / 16;
    for (U t = 0; t < tiles; ++t) {
        U mA = t * 16 + tx;
        U mB = t * 16 + ty;
        As[ty][tx] = (o < Out && mA < M) ? dY[mA * Out + o] : 0.f;
        Bs[ty][tx] = (mB < M && i < In) ? X[mB * In + i] : 0.f;
        sync();
        for (U k = 0; k < 16; ++k) acc += As[ty][k] * Bs[k][tx];
        sync();
    }
    if (o < Out && i < In) {
        dW[o * In + i] += acc;
    }
}

extern "C" G void bias_grad_acc(const float* dY, float* db, U M, U Out) {
    U k = gid();
    if (k >= Out) return;
    float s = 0.f;
    for (U m = 0; m < M; ++m) s += dY[m * Out + k];
    db[k] += s;
}

extern "C" G void zero_f32(float* dst, U n) {
    U i = gid();
    if (i < n) dst[i] = 0.f;
}

extern "C" G void fill_f32(float* dst, U n, float val) {
    U i = gid();
    if (i < n) dst[i] = val;
}

extern "C" G void add_inplace(float* dst, const float* src, U n) {
    U i = gid();
    if (i < n) dst[i] += src[i];
}

extern "C" G void add_out(const float* a, const float* b, float* out, U n) {
    U i = gid();
    if (i < n) out[i] = a[i] + b[i];
}

extern "C" G void embedding_fwd(const unsigned char* x, const float* emb, const float* pos, float* z, U B, U T, U W) {
    U i = gid();
    U tot = B * T * W;
    if (i >= tot) return;
    U row = i / W;
    U c = i % W;
    U b = row / T;
    U t = row % T;
    U tok = x[b * (T + 1) + t];
    z[i] = emb[tok * W + c] + pos[t * W + c];
}

// Parallel over (v, c) so zero atomics needed!
extern "C" G void embedding_bwd(const unsigned char* x, const float* dz, float* demb, U B, U T, U W) {
    U idx = gid();
    if (idx >= 256 * W) return;
    U v = idx / W;
    U c = idx % W;
    float s = 0.f;
    for (U b = 0; b < B; ++b) {
        const unsigned char* xb = x + b * (T + 1);
        for (U t = 0; t < T; ++t) {
            if ((U)xb[t] == v) s += dz[(b * T + t) * W + c];
        }
    }
    demb[idx] += s;
}

extern "C" G void layernorm_fwd(const float* x, const float* w, const float* b, float* y, float* xh, float* inv, U R, U W) {
    U j = gid();
    if (j >= R) return;
    const float* xr = x + j * W;
    float mean = 0.f;
    for (U c = 0; c < W; ++c) mean += xr[c];
    mean /= (float)W;
    float ss = 0.f;
    for (U c = 0; c < W; ++c) { float d = xr[c] - mean; ss += d * d; }
    float q = 1.f / sqr(ss / (float)W + 1e-5f);
    inv[j] = q;
    float* xhr = xh + j * W;
    float* yr = y + j * W;
    for (U c = 0; c < W; ++c) {
        float z = (xr[c] - mean) * q;
        xhr[c] = z;
        yr[c] = z * w[c] + b[c];
    }
}

extern "C" G void layernorm_dx(const float* xh, const float* inv, const float* dy, const float* w, float* dx, U R, U W) {
    U j = gid();
    if (j >= R) return;
    const float* xhr = xh + j * W;
    const float* dyr = dy + j * W;
    float m1 = 0.f, m2 = 0.f;
    for (U c = 0; c < W; ++c) {
        float q = dyr[c] * w[c];
        m1 += q;
        m2 += q * xhr[c];
    }
    m1 /= (float)W;
    m2 /= (float)W;
    float iv = inv[j];
    float* dxr = dx + j * W;
    for (U c = 0; c < W; ++c) {
        float q = dyr[c] * w[c];
        dxr[c] = iv * (q - m1 - m2 * xhr[c]);
    }
}

extern "C" G void layernorm_dp(const float* xh, const float* dy, float* dw, float* db, U R, U W) {
    U c = gid();
    if (c >= W) return;
    float sw = 0.f, sb = 0.f;
    for (U j = 0; j < R; ++j) {
        float g = dy[j * W + c];
        sw += g * xh[j * W + c];
        sb += g;
    }
    dw[c] += sw;
    db[c] += sb;
}

extern "C" G void gelu_fwd(const float* x, float* y, U n) {
    U i = gid();
    if (i >= n) return;
    float v = x[i];
    y[i] = 0.5f * v * (1.f + erf1(v * 0.7071067811865475f));
}

extern "C" G void gelu_bwd(const float* x, const float* dy, float* dx, U n) {
    U i = gid();
    if (i >= n) return;
    float v = x[i];
    float g = 0.5f * (1.f + erf1(v * 0.7071067811865475f)) + v * 0.3989422804014327f * exp1(-0.5f * v * v);
    dx[i] = dy[i] * g;
}

// Dyadic split & merge for W=128
extern "C" G void dyadic_split(const float* mix3, float* loc, float* val, float* gate, U R, U W) {
    U i = gid();
    if (i >= R * W) return;
    U r = i / W;
    U c = i % W;
    U base = r * (3 * W);
    loc[i] = mix3[base + c];
    val[i] = mix3[base + W + c];
    gate[i] = 1.f / (1.f + exp1(-mix3[base + 2 * W + c]));
}

extern "C" G void dyadic_merge_grad(const float* dl, const float* dv, const float* dg, float* dmix3, U R, U W) {
    U i = gid();
    if (i >= R * W) return;
    U r = i / W;
    U c = i % W;
    U base = r * (3 * W);
    dmix3[base + c] = dl[i];
    dmix3[base + W + c] = dv[i];
    dmix3[base + 2 * W + c] = dg[i];
}

D float reduce32_sum(float* s, U d, float v) {
    s[d] = v; sync();
    if (d < 16) s[d] += s[d + 16]; sync();
    if (d < 8)  s[d] += s[d + 8];  sync();
    if (d < 4)  s[d] += s[d + 4];  sync();
    if (d < 2)  s[d] += s[d + 2];  sync();
    if (d == 0) s[0] += s[1];      sync();
    return s[0];
}

D float reduce32_max(float* s, U d, float v) {
    s[d] = v; sync();
    if (d < 16) { float o = s[d + 16]; if (o > s[d]) s[d] = o; } sync();
    if (d < 8)  { float o = s[d + 8];  if (o > s[d]) s[d] = o; } sync();
    if (d < 4)  { float o = s[d + 4];  if (o > s[d]) s[d] = o; } sync();
    if (d < 2)  { float o = s[d + 2];  if (o > s[d]) s[d] = o; } sync();
    if (d == 0) { float o = s[1];      if (o > s[0]) s[0] = o; } sync();
    return s[0];
}

// Warp-coalesced Causal Multi-Head Self-Attention (NH=4, HD=32, W=128, T=256)
// Launch: grid = (B * NH * T, 1, 1), block = (32, 1, 1), one block per (b, h, t) row.
extern "C" G void attn_fwd(const float* mix3, float* attn, float* u, U B, U T, U NH, U HD) {
    SH float s_red[32];
    SH float s_row[256];
    U idx = bidx();
    U d = tidx();
    if (idx >= B * NH * T || d >= HD) return;
    U t = idx % T;
    U bh = idx / T;
    U h = bh % NH;
    U b = bh / NH;
    U W = NH * HD;
    U stride3 = 3 * W;
    float scale = 1.f / sqr((float)HD);
    const float* qrow = mix3 + (b * T + t) * stride3 + h * HD;
    float* arow = attn + ((b * NH + h) * T + t) * T;
    float q_d = qrow[d];

    for (U s = 0; s <= t; ++s) {
        const float* krow = mix3 + (b * T + s) * stride3 + W + h * HD;
        float dot = reduce32_sum(s_red, d, q_d * krow[d]);
        if (d == 0) s_row[s] = dot * scale;
    }
    sync();

    float lmax = -1e30f;
    for (U s = d; s <= t; s += 32) {
        if (s_row[s] > lmax) lmax = s_row[s];
    }
    float mx = reduce32_max(s_red, d, lmax);

    float lsum = 0.f;
    for (U s = d; s <= t; s += 32) {
        float e = exp1(s_row[s] - mx);
        s_row[s] = e;
        lsum += e;
    }
    float invs = 1.f / reduce32_sum(s_red, d, lsum);

    for (U s = d; s < T; s += 32) {
        float p = (s <= t) ? (s_row[s] * invs) : 0.f;
        s_row[s] = p;
        arow[s] = p;
    }
    sync();

    float acc = 0.f;
    for (U s = 0; s <= t; ++s) {
        const float* vrow = mix3 + (b * T + s) * stride3 + 2 * W + h * HD;
        acc += s_row[s] * vrow[d];
    }
    u[(b * T + t) * W + h * HD + d] = acc;
}

// Warp-coalesced Attention backward step 1: dS[b, h, t, s] and dQ[b, t, h*HD + d]
// Launch: grid = (B * NH * T, 1, 1), block = (32, 1, 1)
extern "C" G void attn_bwd_ds_dq(const float* mix3, const float* attn, const float* du, float* dS, float* dmix3, U B, U T, U NH, U HD) {
    SH float s_red[32];
    SH float s_a[256];
    SH float s_da[256];
    U idx = bidx();
    U d = tidx();
    if (idx >= B * NH * T || d >= HD) return;
    U t = idx % T;
    U bh = idx / T;
    U h = bh % NH;
    U b = bh / NH;
    U W = NH * HD;
    U stride3 = 3 * W;
    float scale = 1.f / sqr((float)HD);
    const float* arow = attn + ((b * NH + h) * T + t) * T;
    float* dsrow = dS + ((b * NH + h) * T + t) * T;
    float du_d = du[(b * T + t) * W + h * HD + d];

    for (U s = d; s <= t; s += 32) s_a[s] = arow[s];
    sync();

    for (U s = 0; s <= t; ++s) {
        const float* vrow = mix3 + (b * T + s) * stride3 + 2 * W + h * HD;
        float da = reduce32_sum(s_red, d, du_d * vrow[d]);
        if (d == 0) s_da[s] = da;
    }
    sync();

    float ldot = 0.f;
    for (U s = d; s <= t; s += 32) ldot += s_a[s] * s_da[s];
    float dot_a = reduce32_sum(s_red, d, ldot);

    for (U s = d; s < T; s += 32) {
        float ds = (s <= t) ? (s_a[s] * (s_da[s] - dot_a) * scale) : 0.f;
        s_da[s] = ds;
        dsrow[s] = ds;
    }
    sync();

    float acc = 0.f;
    for (U s = 0; s <= t; ++s) {
        const float* krow = mix3 + (b * T + s) * stride3 + W + h * HD;
        acc += s_da[s] * krow[d];
    }
    dmix3[(b * T + t) * stride3 + h * HD + d] = acc;
}

// Warp-coalesced Attention backward step 2: dK and dV per (b, h, s) row
// Launch: grid = (B * NH * T, 1, 1), block = (32, 1, 1)
extern "C" G void attn_bwd_dk_dv(const float* mix3, const float* attn, const float* dS, const float* du, float* dmix3, U B, U T, U NH, U HD) {
    U idx = bidx();
    U d = tidx();
    if (idx >= B * NH * T || d >= HD) return;
    U s = idx % T;
    U bh = idx / T;
    U h = bh % NH;
    U b = bh / NH;
    U W = NH * HD;
    U stride3 = 3 * W;

    float ak = 0.f, av = 0.f;
    for (U t = s; t < T; ++t) {
        U at_idx = ((b * NH + h) * T + t) * T + s;
        float a = attn[at_idx];
        float ds = dS[at_idx];
        const float* qrow = mix3 + (b * T + t) * stride3 + h * HD;
        const float* durow = du + (b * T + t) * W + h * HD;
        ak += ds * qrow[d];
        av += a * durow[d];
    }
    dmix3[(b * T + s) * stride3 + W + h * HD + d] = ak;
    dmix3[(b * T + s) * stride3 + 2 * W + h * HD + d] = av;
}

// Cross-entropy with per-position mask[B*T], also records argmax-correct count
// mask_inv = 1.0f / sum(mask) (or 0 for eval-only if want_grad==0)
extern "C" G void ce_loss_grad(
    const float* logits, const unsigned char* x, const float* mask,
    float* dlogits, float* row_nll, float* row_acc,
    U B, U T, float inv_mask_sum, U want_grad
) {
    U row = gid();
    U R = B * T;
    if (row >= R) return;
    U b = row / T;
    U t = row % T;
    U tgt = x[b * (T + 1) + t + 1];
    float m = mask ? mask[row] : 1.f;
    const float* lr = logits + row * 256;
    float* dlr = dlogits + row * 256;

    if (m <= 0.f) {
        row_nll[row] = 0.f;
        row_acc[row] = 0.f;
        if (want_grad) {
            for (U v = 0; v < 256; ++v) dlr[v] = 0.f;
        }
        return;
    }
    float mx = lr[0];
    U argmax = 0;
    for (U v = 1; v < 256; ++v) {
        if (lr[v] > mx) { mx = lr[v]; argmax = v; }
    }
    float sm = 0.f;
    for (U v = 0; v < 256; ++v) sm += exp1(lr[v] - mx);
    float invs = 1.f / sm;
    float lse = mx + log1(sm);
    row_nll[row] = (lse - lr[tgt]) * m;
    row_acc[row] = (argmax == tgt ? 1.f : 0.f) * m;
    if (want_grad) {
        float w = m * inv_mask_sum;
        for (U v = 0; v < 256; ++v) {
            float p = exp1(lr[v] - mx) * invs;
            dlr[v] = (p - (v == tgt ? 1.f : 0.f)) * w;
        }
    }
}

// Compute sum of squares over blocks of 256 for gradient clipping
extern "C" G void grad_norm_sq_blocks(const float* g, float* partial, U n) {
    SH float sdata[256];
    U tid = tidx();
    U i = bidx() * 256 + tid;
    float v = (i < n) ? g[i] : 0.f;
    sdata[tid] = v * v;
    sync();
    for (U s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        sync();
    }
    if (tid == 0) partial[bidx()] = sdata[0];
}

extern "C" G void scale_f32(float* g, U n, float scale) {
    U i = gid();
    if (i < n) g[i] *= scale;
}

// Verify AdamW output lanes are all finite and v >= 0 (catches silent NaN / sentinel skip)
extern "C" G void verify_adam(const float* p, const float* m, const float* v, U* bad, U n) {
    U i = gid();
    if (i >= n) return;
    float a = p[i], b = m[i], c = v[i];
    bool ok = (a == a) && (b == b) && (c == c) && (c >= 0.f) &&
              (a <= 3.4028234e38f && a >= -3.4028234e38f) &&
              (b <= 3.4028234e38f && b >= -3.4028234e38f) &&
              (c <= 3.4028234e38f);
    if (!ok) *bad = 1;
}

// In-place Rotary Positional Embedding (RoPE) on Q and K slices of mix3 (V slice untouched)
// inverse == 0: forward (+theta); inverse == 1: backward (-theta)
extern "C" G void rope_qk_apply(
    float* mix3, const float* rcos, const float* rsin,
    U R, U T, U W, U NH, U HD, U inverse
) {
    U half = HD / 2;
    U total = R * NH * half;
    U id = gid();
    if (id >= total) return;
    U i = id % half;
    U tmp = id / half;
    U h = tmp % NH;
    U r = tmp / NH;
    U t = r % T;
    float c = rcos[t * half + i];
    float s = rsin[t * half + i];
    if (inverse) s = -s;
    U q_off = r * 3 * W + h * HD + 2 * i;
    float q0 = mix3[q_off], q1 = mix3[q_off + 1];
    mix3[q_off]     = q0 * c - q1 * s;
    mix3[q_off + 1] = q0 * s + q1 * c;
    U k_off = r * 3 * W + W + h * HD + 2 * i;
    float k0 = mix3[k_off], k1 = mix3[k_off + 1];
    mix3[k_off]     = k0 * c - k1 * s;
    mix3[k_off + 1] = k0 * s + k1 * c;
}
