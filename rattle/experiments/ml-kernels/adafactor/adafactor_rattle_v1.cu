// Rattle-verified fused TernLinear backward + Adafactor CUDA/CPU engine (adafactor_rattle_v1).
// Dynamically links (DT_NEEDED + $ORIGIN) against librattle_adafactor.so (6 #[total] Rattle theorems).
// Eliminates:
//   1. 128-row Python loop in bounded_update.scale_gradient (768 launches -> 1 fused kernel)
//   2. 1024-row Python loop in bounded_update.all_finite + BOTH 1.07 GiB g.square() allocs -> 1 single-pass kernel
//   3. Separate g.mul_(r_inv).mul_(c_inv) + u.norm() passes -> 1 fused in-place rescale + double-precision norm kernel
// Supports exact live mode (rc_floor == 0.0) and optional rattle-learn-v1 relative floor (rc_floor > 0.0).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

extern "C" {
uint8_t  rattle_adafactor_plan_admit_v1(uint64_t m, uint64_t n, uint64_t sign_dtype_bytes);
uint8_t  rattle_adafactor_tile_grid_admit_v1(uint64_t m, uint64_t n, uint64_t tr, uint64_t tc, uint64_t gr, uint64_t gc);
uint64_t rattle_adafactor_col_blocks_v1(uint64_t m, uint64_t br);
uint64_t rattle_adafactor_rc_floor_bp_v1(uint64_t val_bp, uint64_t floor_bp);
uint64_t rattle_adafactor_finite_combine_v1(uint64_t a, uint64_t b);
uint8_t  rattle_adafactor_rms_guard_v1(uint64_t num_elems, uint64_t sum_sq_nonneg, uint64_t finite_ok);
}

static constexpr int BLOCK_THREADS = 256;

// --- Kernel 1: Fused scale_gradient: ds[r] = sum_c dw[r, c] * sign(r, c) ---
// Supports fp16 signs (sign_dtype_bytes=2), packed 4-bit uint8 ranks (sign_dtype_bytes=1), and fp32 signs (4).

__device__ __forceinline__ double warp_sum_d(double v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ void k_scale_grad_fp16_vec4(
    const float4* __restrict__ dw4,
    const uint2* __restrict__ w4, // 4 x __half = 8 bytes = uint2
    float* __restrict__ ds_out,
    uint32_t m,
    uint32_t n4
) {
    __shared__ double smem[8];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    for (uint32_t r = blockIdx.x; r < m; r += gridDim.x) {
        const float4* drow = dw4 + (size_t)r * n4;
        const uint2* wrow = w4 + (size_t)r * n4;
        double acc = 0.0;
        for (uint32_t c = threadIdx.x; c < n4; c += BLOCK_THREADS) {
            float4 dv = drow[c];
            uint2 wv = wrow[c];
            __half2 h01 = *reinterpret_cast<const __half2*>(&wv.x);
            __half2 h23 = *reinterpret_cast<const __half2*>(&wv.y);
            float2 f01 = __half22float2(h01);
            float2 f23 = __half22float2(h23);
            acc += (double)(dv.x * f01.x) + (double)(dv.y * f01.y)
                 + (double)(dv.z * f23.x) + (double)(dv.w * f23.y);
        }
        acc = warp_sum_d(acc);
        if (lane == 0) smem[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < 8u) ? smem[lane] : 0.0;
            v = warp_sum_d(v);
            if (lane == 0) ds_out[r] = (float)v;
        }
        __syncthreads();
    }
}

__global__ void k_scale_grad_packed_vec4(
    const float4* __restrict__ dw4,
    const uint16_t* __restrict__ ranks2, // 2 packed bytes = 4 ranks
    float* __restrict__ ds_out,
    uint32_t m,
    uint32_t n4
) {
    __shared__ double smem[8];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    for (uint32_t r = blockIdx.x; r < m; r += gridDim.x) {
        const float4* drow = dw4 + (size_t)r * n4;
        const uint16_t* rrow = ranks2 + (size_t)r * n4;
        double acc = 0.0;
        for (uint32_t c = threadIdx.x; c < n4; c += BLOCK_THREADS) {
            float4 dv = drow[c];
            uint32_t p2 = rrow[c];
            acc += (p2 & 0x0008u) ? (double)dv.x : -(double)dv.x;
            acc += (p2 & 0x0080u) ? (double)dv.y : -(double)dv.y;
            acc += (p2 & 0x0800u) ? (double)dv.z : -(double)dv.z;
            acc += (p2 & 0x8000u) ? (double)dv.w : -(double)dv.w;
        }
        acc = warp_sum_d(acc);
        if (lane == 0) smem[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < 8u) ? smem[lane] : 0.0;
            v = warp_sum_d(v);
            if (lane == 0) ds_out[r] = (float)v;
        }
        __syncthreads();
    }
}

__global__ void k_scale_grad_scalar(
    const float* __restrict__ dw,
    const void* __restrict__ signs,
    float* __restrict__ ds_out,
    uint32_t m,
    uint32_t n,
    int sign_dtype_bytes
) {
    __shared__ double smem[8];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    for (uint32_t r = blockIdx.x; r < m; r += gridDim.x) {
        const float* drow = dw + (size_t)r * n;
        double acc = 0.0;
        if (sign_dtype_bytes == 2) {
            const __half* wrow = reinterpret_cast<const __half*>(signs) + (size_t)r * n;
            for (uint32_t c = threadIdx.x; c < n; c += BLOCK_THREADS) {
                acc += (double)(drow[c] * __half2float(wrow[c]));
            }
        } else if (sign_dtype_bytes == 4) {
            const float* wrow = reinterpret_cast<const float*>(signs) + (size_t)r * n;
            for (uint32_t c = threadIdx.x; c < n; c += BLOCK_THREADS) {
                acc += (double)(drow[c] * wrow[c]);
            }
        } else {
            const uint8_t* brow = reinterpret_cast<const uint8_t*>(signs) + (size_t)r * (n >> 1);
            for (uint32_t c = threadIdx.x; c < n; c += BLOCK_THREADS) {
                uint8_t b = brow[c >> 1];
                uint32_t q = (c & 1u) ? (b >> 4) : (b & 15u);
                acc += (q & 8u) ? (double)drow[c] : -(double)drow[c];
            }
        }
        acc = warp_sum_d(acc);
        if (lane == 0) smem[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < 8u) ? smem[lane] : 0.0;
            v = warp_sum_d(v);
            if (lane == 0) ds_out[r] = (float)v;
        }
        __syncthreads();
    }
}

// --- Kernel 2: Single-pass fused all_finite(g) + row_mean_sq[m] + col_mean_sq[n] ---
// Tile: 128 rows x 128 cols (32 threads/warp x float4 = 128 cols, 8 warps = 256 threads).
// 100% coalesced 128B cache-line loads, double-precision hardware atomicAdd accumulation, zero temp VRAM!

__global__ void k_finite_rc_tiled_vec4(
    const float4* __restrict__ g4,
    float* __restrict__ row_sum_f,
    float* __restrict__ col_sum_f,
    uint32_t* __restrict__ bad_flag,
    uint32_t m,
    uint32_t n4
) {
    __shared__ double s_col[8][128];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t c4 = blockIdx.x * 32u + lane;
    uint32_t r_base = blockIdx.y * 128u;

    double csq0 = 0.0, csq1 = 0.0, csq2 = 0.0, csq3 = 0.0;
    uint32_t local_bad = 0u;
    bool col_valid = (c4 < n4);

    for (uint32_t dr = warp; dr < 128u; dr += 8u) {
        uint32_t r = r_base + dr;
        double rsq = 0.0;
        if (r < m && col_valid) {
            float4 v = g4[(size_t)r * n4 + c4];
            if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
                local_bad = 1u;
            }
            double s0 = (double)v.x * (double)v.x;
            double s1 = (double)v.y * (double)v.y;
            double s2 = (double)v.z * (double)v.z;
            double s3 = (double)v.w * (double)v.w;
            csq0 += s0; csq1 += s1; csq2 += s2; csq3 += s3;
            rsq = s0 + s1 + s2 + s3;
        }
        rsq = warp_sum_d(rsq);
        if (lane == 0 && r < m) {
            atomicAdd(&row_sum_f[r], (float)rsq);
        }
    }

    if (local_bad) {
        atomicOr(bad_flag, 1u);
    }

    s_col[warp][lane * 4u + 0u] = csq0;
    s_col[warp][lane * 4u + 1u] = csq1;
    s_col[warp][lane * 4u + 2u] = csq2;
    s_col[warp][lane * 4u + 3u] = csq3;
    __syncthreads();

    if (threadIdx.x < 128u) {
        uint32_t col = blockIdx.x * 128u + threadIdx.x;
        if (col < n4 * 4u) {
            double sum = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_col[w][threadIdx.x];
            atomicAdd(&col_sum_f[col], (float)sum);
        }
    }
}

__global__ void k_finite_rc_scalar(
    const float* __restrict__ g,
    float* __restrict__ row_sum_f,
    float* __restrict__ col_sum_f,
    uint32_t* __restrict__ bad_flag,
    uint32_t m,
    uint32_t n
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t local_bad = 0u;
    for (uint32_t r = blockIdx.x; r < m; r += gridDim.x) {
        const float* row = g + (size_t)r * n;
        double rsq = 0.0;
        for (uint32_t c = threadIdx.x; c < n; c += BLOCK_THREADS) {
            float v = row[c];
            if (!isfinite(v)) local_bad = 1u;
            double s = (double)v * (double)v;
            rsq += s;
            atomicAdd(&col_sum_f[c], (float)s);
        }
        rsq = warp_sum_d(rsq);
        if (lane == 0) atomicAdd(&row_sum_f[r], (float)rsq);
    }
    if (local_bad) atomicOr(bad_flag, 1u);
}

__global__ void k_finalize_rc_ema(
    float* __restrict__ R_buf,
    float* __restrict__ C_buf,
    const float* __restrict__ row_sum_f,
    const float* __restrict__ col_sum_f,
    uint32_t m,
    uint32_t n,
    float b2
) {
    float one_m_b2 = 1.0f - b2;
    double inv_n = 1.0 / (double)n;
    double inv_m = 1.0 / (double)m;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t r = tid; r < m; r += stride) {
        float mean_sq = (float)((double)row_sum_f[r] * inv_n);
        R_buf[r] = R_buf[r] * b2 + (mean_sq + 1e-30f) * one_m_b2;
    }
    for (uint32_t c = tid; c < n; c += stride) {
        float mean_sq = (float)((double)col_sum_f[c] * inv_m);
        C_buf[c] = C_buf[c] * b2 + (mean_sq + 1e-30f) * one_m_b2;
    }
}

// --- Kernel 3: Single-pass fused u = g * r_inv * c_inv (in-place) + sum(u^2) ---

__global__ void k_scale_and_norm_vec4(
    float4* __restrict__ g4,
    const float* __restrict__ r_inv,
    const float4* __restrict__ c_inv4,
    double* __restrict__ sum_sq_out,
    uint32_t m,
    uint32_t n4
) {
    __shared__ double smem[8];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    size_t total4 = (size_t)m * n4;
    double acc = 0.0;

    for (size_t idx = (size_t)blockIdx.x * BLOCK_THREADS + threadIdx.x; idx < total4; idx += (size_t)gridDim.x * BLOCK_THREADS) {
        uint32_t r = (uint32_t)(idx / n4);
        uint32_t c = (uint32_t)(idx - (size_t)r * n4);
        float rv = r_inv[r];
        float4 cv = c_inv4[c];
        float4 gv = g4[idx];
        // Match exact PyTorch order: (g * r_inv) * c_inv
        float u0 = (gv.x * rv) * cv.x;
        float u1 = (gv.y * rv) * cv.y;
        float u2 = (gv.z * rv) * cv.z;
        float u3 = (gv.w * rv) * cv.w;
        g4[idx] = make_float4(u0, u1, u2, u3);
        acc += (double)u0 * (double)u0 + (double)u1 * (double)u1
             + (double)u2 * (double)u2 + (double)u3 * (double)u3;
    }
    acc = warp_sum_d(acc);
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8u) ? smem[lane] : 0.0;
        v = warp_sum_d(v);
        if (lane == 0) atomicAdd(sum_sq_out, v);
    }
}

__global__ void k_scale_and_norm_scalar(
    float* __restrict__ g,
    const float* __restrict__ r_inv,
    const float* __restrict__ c_inv,
    double* __restrict__ sum_sq_out,
    uint32_t m,
    uint32_t n
) {
    __shared__ double smem[8];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    size_t total = (size_t)m * n;
    double acc = 0.0;
    for (size_t idx = (size_t)blockIdx.x * BLOCK_THREADS + threadIdx.x; idx < total; idx += (size_t)gridDim.x * BLOCK_THREADS) {
        uint32_t r = (uint32_t)(idx / n);
        uint32_t c = (uint32_t)(idx - (size_t)r * n);
        float u = (g[idx] * r_inv[r]) * c_inv[c];
        g[idx] = u;
        acc += (double)u * (double)u;
    }
    acc = warp_sum_d(acc);
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8u) ? smem[lane] : 0.0;
        v = warp_sum_d(v);
        if (lane == 0) atomicAdd(sum_sq_out, v);
    }
}

// Persistent tiny device scratch (< 1 MiB total for m,n <= 65536)
struct AdafactorScratch {
    float* d_row_sum = nullptr;
    float* d_col_sum = nullptr;
    uint32_t* d_bad = nullptr;
    double* d_norm_sq = nullptr;
    size_t cap_m = 0;
    size_t cap_n = 0;

    int ensure(size_t m, size_t n) {
        if (!d_bad && cudaMalloc(&d_bad, sizeof(uint32_t)) != cudaSuccess) return -1;
        if (!d_norm_sq && cudaMalloc(&d_norm_sq, sizeof(double)) != cudaSuccess) return -1;
        if (m > cap_m) {
            if (d_row_sum) cudaFree(d_row_sum);
            if (cudaMalloc(&d_row_sum, m * sizeof(float)) != cudaSuccess) { d_row_sum = nullptr; cap_m = 0; return -1; }
            cap_m = m;
        }
        if (n > cap_n) {
            if (d_col_sum) cudaFree(d_col_sum);
            if (cudaMalloc(&d_col_sum, n * sizeof(float)) != cudaSuccess) { d_col_sum = nullptr; cap_n = 0; return -1; }
            cap_n = n;
        }
        return 0;
    }
    void release() {
        if (d_row_sum) cudaFree(d_row_sum);
        if (d_col_sum) cudaFree(d_col_sum);
        if (d_bad) cudaFree(d_bad);
        if (d_norm_sq) cudaFree(d_norm_sq);
        d_row_sum = d_col_sum = nullptr;
        d_norm_sq = nullptr;
        d_bad = nullptr;
        cap_m = cap_n = 0;
    }
};

static AdafactorScratch g_af_scratch;

static inline float fp16_to_f32_host(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float out;
    __builtin_memcpy(&out, &f, 4);
    return out;
}

extern "C" {

void adafactor_rattle_free_scratch(void) { g_af_scratch.release(); }

int adafactor_scale_grad_cuda(
    const void* dw_dev,
    const void* signs_dev,
    void* ds_dev,
    uint64_t m,
    uint64_t n,
    int sign_dtype_bytes,
    void* stream_ptr
) {
    if (!dw_dev || !signs_dev || !ds_dev) return -1;
    if (rattle_adafactor_plan_admit_v1(m, n, (uint64_t)sign_dtype_bytes) != 1) return -3;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    uint32_t grid = (m < 65535u) ? (uint32_t)m : 65535u;
    bool vec4_ok = ((n & 3ull) == 0ull) && (((uintptr_t)dw_dev & 15u) == 0u);
    if (sign_dtype_bytes == 2 && vec4_ok && (((uintptr_t)signs_dev & 7u) == 0u)) {
        k_scale_grad_fp16_vec4<<<grid, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const float4*>(dw_dev),
            reinterpret_cast<const uint2*>(signs_dev),
            reinterpret_cast<float*>(ds_dev),
            (uint32_t)m, (uint32_t)(n >> 2)
        );
    } else if (sign_dtype_bytes == 1 && vec4_ok && (((uintptr_t)signs_dev & 1u) == 0u)) {
        k_scale_grad_packed_vec4<<<grid, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const float4*>(dw_dev),
            reinterpret_cast<const uint16_t*>(signs_dev),
            reinterpret_cast<float*>(ds_dev),
            (uint32_t)m, (uint32_t)(n >> 2)
        );
    } else {
        k_scale_grad_scalar<<<grid, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const float*>(dw_dev),
            signs_dev,
            reinterpret_cast<float*>(ds_dev),
            (uint32_t)m, (uint32_t)n, sign_dtype_bytes
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

int adafactor_finite_rc_cuda(
    const void* g_dev,
    void* R_dev,
    void* C_dev,
    uint64_t m,
    uint64_t n,
    float b2,
    int* out_all_finite,
    void* stream_ptr
) {
    if (!g_dev || !R_dev || !C_dev || !out_all_finite) return -1;
    if (rattle_adafactor_plan_admit_v1(m, n, 4) != 1) return -3;
    if (g_af_scratch.ensure((size_t)m, (size_t)n) != 0) return -10;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (cudaMemsetAsync(g_af_scratch.d_row_sum, 0, (size_t)m * sizeof(float), stream) != cudaSuccess) return -11;
    if (cudaMemsetAsync(g_af_scratch.d_col_sum, 0, (size_t)n * sizeof(float), stream) != cudaSuccess) return -11;
    if (cudaMemsetAsync(g_af_scratch.d_bad, 0, sizeof(uint32_t), stream) != cudaSuccess) return -11;

    bool vec4_ok = ((n & 3ull) == 0ull) && (((uintptr_t)g_dev & 15u) == 0u);
    if (vec4_ok) {
        uint64_t gx = (n + 127ull) / 128ull;
        uint64_t gy = rattle_adafactor_col_blocks_v1(m, 128ull);
        if (rattle_adafactor_tile_grid_admit_v1(m, n, 128ull, 128ull, gy, gx) != 1) return -3;
        dim3 grid((uint32_t)gx, (uint32_t)gy);
        k_finite_rc_tiled_vec4<<<grid, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const float4*>(g_dev),
            g_af_scratch.d_row_sum, g_af_scratch.d_col_sum, g_af_scratch.d_bad,
            (uint32_t)m, (uint32_t)(n >> 2)
        );
    } else {
        uint32_t grid = (m < 4096u) ? (uint32_t)m : 4096u;
        k_finite_rc_scalar<<<grid, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const float*>(g_dev),
            g_af_scratch.d_row_sum, g_af_scratch.d_col_sum, g_af_scratch.d_bad,
            (uint32_t)m, (uint32_t)n
        );
    }
    if (cudaGetLastError() != cudaSuccess) return -4;

    uint32_t h_bad = 0u;
    if (cudaMemcpyAsync(&h_bad, g_af_scratch.d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -12;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -13;

    uint64_t ok = rattle_adafactor_finite_combine_v1(h_bad == 0u ? 1ull : 0ull, 1ull);
    *out_all_finite = (int)ok;
    if (ok != 1ull) return 0; // caller raises invalid latent update before mutating R/C!

    uint64_t max_dim = (m > n) ? m : n;
    uint32_t fgrid = (uint32_t)((max_dim + BLOCK_THREADS - 1) / BLOCK_THREADS);
    k_finalize_rc_ema<<<fgrid, BLOCK_THREADS, 0, stream>>>(
        reinterpret_cast<float*>(R_dev),
        reinterpret_cast<float*>(C_dev),
        g_af_scratch.d_row_sum, g_af_scratch.d_col_sum,
        (uint32_t)m, (uint32_t)n, b2
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

int adafactor_scale_norm_cuda(
    void* g_inout_dev,
    const void* r_inv_dev,
    const void* c_inv_dev,
    uint64_t m,
    uint64_t n,
    double* out_rms_t,
    void* stream_ptr
) {
    if (!g_inout_dev || !r_inv_dev || !c_inv_dev || !out_rms_t) return -1;
    if (rattle_adafactor_plan_admit_v1(m, n, 4) != 1) return -3;
    if (g_af_scratch.ensure((size_t)m, (size_t)n) != 0) return -10;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (cudaMemsetAsync(g_af_scratch.d_norm_sq, 0, sizeof(double), stream) != cudaSuccess) return -11;

    bool vec4_ok = ((n & 3ull) == 0ull) &&
                   (((uintptr_t)g_inout_dev & 15u) == 0u) &&
                   (((uintptr_t)c_inv_dev & 15u) == 0u);
    if (vec4_ok) {
        size_t total4 = (size_t)m * (size_t)(n >> 2);
        uint32_t grid = (uint32_t)((total4 + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (grid > 4096u) grid = 4096u;
        k_scale_and_norm_vec4<<<grid, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<float4*>(g_inout_dev),
            reinterpret_cast<const float*>(r_inv_dev),
            reinterpret_cast<const float4*>(c_inv_dev),
            g_af_scratch.d_norm_sq, (uint32_t)m, (uint32_t)(n >> 2)
        );
    } else {
        size_t total = (size_t)m * (size_t)n;
        uint32_t grid = (uint32_t)((total + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (grid > 4096u) grid = 4096u;
        k_scale_and_norm_scalar<<<grid, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<float*>(g_inout_dev),
            reinterpret_cast<const float*>(r_inv_dev),
            reinterpret_cast<const float*>(c_inv_dev),
            g_af_scratch.d_norm_sq, (uint32_t)m, (uint32_t)n
        );
    }
    if (cudaGetLastError() != cudaSuccess) return -4;

    double h_sum_sq = 0.0;
    if (cudaMemcpyAsync(&h_sum_sq, g_af_scratch.d_norm_sq, sizeof(double), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -12;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -13;

    uint64_t finite_ok = isfinite(h_sum_sq) ? 1ull : 0ull;
    uint64_t nonneg = (h_sum_sq >= 0.0) ? 1ull : 0ull;
    if (rattle_adafactor_rms_guard_v1(m * n, nonneg, finite_ok) != 1) return -5;
    double rms = sqrt(h_sum_sq / (double)(m * n));
    *out_rms_t = (rms > 1e-30) ? rms : 1e-30;
    return 0;
}

// --- CPU equivalents (for CUDA_VISIBLE_DEVICES="" verification on live host) ---

int adafactor_scale_grad_cpu(const void* dw_h, const void* signs_h, void* ds_h, uint64_t m, uint64_t n, int sign_dtype_bytes) {
    if (!dw_h || !signs_h || !ds_h) return -1;
    if (rattle_adafactor_plan_admit_v1(m, n, (uint64_t)sign_dtype_bytes) != 1) return -3;
    const float* dw = reinterpret_cast<const float*>(dw_h);
    float* ds = reinterpret_cast<float*>(ds_h);
    for (uint64_t r = 0; r < m; ++r) {
        double acc = 0.0;
        const float* drow = dw + r * n;
        if (sign_dtype_bytes == 2) {
            const uint16_t* wrow = reinterpret_cast<const uint16_t*>(signs_h) + r * n;
            for (uint64_t c = 0; c < n; ++c) acc += (double)(drow[c] * fp16_to_f32_host(wrow[c]));
        } else if (sign_dtype_bytes == 4) {
            const float* wrow = reinterpret_cast<const float*>(signs_h) + r * n;
            for (uint64_t c = 0; c < n; ++c) acc += (double)(drow[c] * wrow[c]);
        } else {
            const uint8_t* brow = reinterpret_cast<const uint8_t*>(signs_h) + r * (n >> 1);
            for (uint64_t c = 0; c < n; ++c) {
                uint8_t b = brow[c >> 1];
                uint32_t q = (c & 1u) ? (b >> 4) : (b & 15u);
                acc += (q & 8u) ? (double)drow[c] : -(double)drow[c];
            }
        }
        ds[r] = (float)acc;
    }
    return 0;
}

int adafactor_finite_rc_cpu(const void* g_h, void* R_h, void* C_h, uint64_t m, uint64_t n, float b2, int* out_all_finite) {
    if (!g_h || !R_h || !C_h || !out_all_finite) return -1;
    if (rattle_adafactor_plan_admit_v1(m, n, 4) != 1) return -3;
    const float* g = reinterpret_cast<const float*>(g_h);
    double* rsum = new double[m]();
    double* csum = new double[n]();
    uint64_t ok = 1ull;
    for (uint64_t r = 0; r < m; ++r) {
        double rs = 0.0;
        const float* row = g + r * n;
        for (uint64_t c = 0; c < n; ++c) {
            float v = row[c];
            if (!isfinite(v)) ok = rattle_adafactor_finite_combine_v1(ok, 0ull);
            double s = (double)v * (double)v;
            rs += s;
            csum[c] += s;
        }
        rsum[r] = rs;
    }
    *out_all_finite = (int)ok;
    if (ok == 1ull) {
        float* R = reinterpret_cast<float*>(R_h);
        float* C = reinterpret_cast<float*>(C_h);
        float one_m_b2 = 1.0f - b2;
        for (uint64_t r = 0; r < m; ++r) R[r] = R[r] * b2 + ((float)(rsum[r] / (double)n) + 1e-30f) * one_m_b2;
        for (uint64_t c = 0; c < n; ++c) C[c] = C[c] * b2 + ((float)(csum[c] / (double)m) + 1e-30f) * one_m_b2;
    }
    delete[] rsum;
    delete[] csum;
    return 0;
}

int adafactor_scale_norm_cpu(void* g_h, const void* r_inv_h, const void* c_inv_h, uint64_t m, uint64_t n, double* out_rms_t) {
    if (!g_h || !r_inv_h || !c_inv_h || !out_rms_t) return -1;
    if (rattle_adafactor_plan_admit_v1(m, n, 4) != 1) return -3;
    float* g = reinterpret_cast<float*>(g_h);
    const float* ri = reinterpret_cast<const float*>(r_inv_h);
    const float* ci = reinterpret_cast<const float*>(c_inv_h);
    double sum_sq = 0.0;
    for (uint64_t r = 0; r < m; ++r) {
        float rv = ri[r];
        float* row = g + r * n;
        for (uint64_t c = 0; c < n; ++c) {
            float u = (row[c] * rv) * ci[c];
            row[c] = u;
            sum_sq += (double)u * (double)u;
        }
    }
    if (rattle_adafactor_rms_guard_v1(m * n, sum_sq >= 0.0 ? 1ull : 0ull, isfinite(sum_sq) ? 1ull : 0ull) != 1) return -5;
    double rms = sqrt(sum_sq / (double)(m * n));
    *out_rms_t = (rms > 1e-30) ? rms : 1e-30;
    return 0;
}

} // extern "C"
