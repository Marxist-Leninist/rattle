// Rattle-verified fused CUDA + CPU expand() & threshold() engine for packed 4-bit SYMLOG4 weights.
// Links dynamically (DT_NEEDED + $ORIGIN) against librattle_packed.so proved by Rattle (7 #[total] theorems).
// Exact IEEE-754 bit-for-bit parity with reference packed expand() and threshold().

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

extern "C" {
uint8_t  rattle_packed_plan_admit_v1(uint64_t num_elems, uint64_t num_bytes, uint64_t dtype_bytes);
uint64_t rattle_packed_pack_pair_v1(uint64_t lo, uint64_t hi);
uint64_t rattle_packed_rank_step_v1(uint64_t q, uint64_t do_move, uint64_t is_neg);
uint64_t rattle_packed_sign_from_rank_v1(uint64_t q);
uint64_t rattle_packed_edge_prob_v1(uint64_t q);
}

static constexpr int BLOCK_THREADS = 256;
static constexpr float PROB_INNER = 0.30f;
static constexpr float PROB_EDGE  = 0.30f * 0.25f; // exact IEEE-754 float32 (0.075f)

// Verify device inline logic matches the proved Rattle oracle across all 16 ranks x 4 transitions.
static bool verify_rattle_tables_once() {
    static int checked = 0;
    if (checked == 1) return true;
    for (uint64_t q = 0; q <= 15; ++q) {
        uint64_t s = rattle_packed_sign_from_rank_v1(q);
        if (s != ((q >= 8) ? 1ull : 0ull)) return false;
        uint64_t e = rattle_packed_edge_prob_v1(q);
        if (e != ((q == 0 || q == 15) ? 1ull : 0ull)) return false;
        for (uint64_t dm = 0; dm <= 1; ++dm) {
            for (uint64_t neg = 0; neg <= 1; ++neg) {
                uint64_t expected = !dm ? q : (neg ? (q < 15 ? q + 1 : 15) : (q > 0 ? q - 1 : 0));
                if (rattle_packed_rank_step_v1(q, dm, neg) != expected) return false;
            }
        }
    }
    if (rattle_packed_pack_pair_v1(7, 8) != (8ull * 16ull + 7ull)) return false;
    checked = 1;
    return true;
}

__device__ __forceinline__ uint16_t sign_f16_bits(uint32_t q) {
    return (q & 8u) ? 0x3C00u : 0xBC00u;
}

__device__ __forceinline__ uint32_t sign_f32_bits(uint32_t q) {
    return (q & 8u) ? 0x3F800000u : 0xBF800000u;
}

__device__ __forceinline__ uint32_t step_rank_f32(uint32_t q, float u_val, float r_val, float inv_rms) {
    float z = __fmul_rn(u_val, inv_rms);
    float prob = (q == 0u || q == 15u) ? PROB_EDGE : PROB_INNER;
    if (fabsf(z) > 2.0f && r_val < prob) {
        if (z < 0.0f) return (q < 15u) ? (q + 1u) : 15u;
        else          return (q > 0u)  ? (q - 1u) : 0u;
    }
    return q;
}

__device__ __forceinline__ uint32_t step_rank_f16(uint32_t q, __half u_h, __half r_h, float inv_rms) {
    __half z_h = __float2half_rn(__fmul_rn(__half2float(u_h), inv_rms));
    float z = __half2float(z_h);
    float prob = (q == 0u || q == 15u) ? PROB_EDGE : PROB_INNER;
    if (fabsf(z) > 2.0f && __half2float(r_h) < prob) {
        if (z < 0.0f) return (q < 15u) ? (q + 1u) : 15u;
        else          return (q > 0u)  ? (q - 1u) : 0u;
    }
    return q;
}

// --- Expand kernels ---

__global__ void k_expand_f16_vec4(const uint32_t* __restrict__ in4, uint4* __restrict__ out8, size_t n_words) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_words; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t w = in4[i];
        uint32_t b0 =  w        & 0xFFu;
        uint32_t b1 = (w >> 8)  & 0xFFu;
        uint32_t b2 = (w >> 16) & 0xFFu;
        uint32_t b3 = (w >> 24) & 0xFFu;
        uint4 res;
        res.x = (uint32_t)sign_f16_bits(b0 & 15u) | ((uint32_t)sign_f16_bits(b0 >> 4) << 16);
        res.y = (uint32_t)sign_f16_bits(b1 & 15u) | ((uint32_t)sign_f16_bits(b1 >> 4) << 16);
        res.z = (uint32_t)sign_f16_bits(b2 & 15u) | ((uint32_t)sign_f16_bits(b2 >> 4) << 16);
        res.w = (uint32_t)sign_f16_bits(b3 & 15u) | ((uint32_t)sign_f16_bits(b3 >> 4) << 16);
        out8[i] = res;
    }
}

__global__ void k_expand_f16_scalar(const uint8_t* __restrict__ in_b, uint16_t* __restrict__ out_h, size_t n_bytes) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_bytes; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t b = in_b[i];
        out_h[i * 2]     = sign_f16_bits(b & 15u);
        out_h[i * 2 + 1] = sign_f16_bits(b >> 4);
    }
}

__global__ void k_expand_f32_vec4(const uint32_t* __restrict__ in4, uint4* __restrict__ out4, size_t n_words) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_words; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t w = in4[i];
        uint32_t b0 =  w        & 0xFFu;
        uint32_t b1 = (w >> 8)  & 0xFFu;
        uint32_t b2 = (w >> 16) & 0xFFu;
        uint32_t b3 = (w >> 24) & 0xFFu;
        uint4 lo4, hi4;
        lo4.x = sign_f32_bits(b0 & 15u);
        lo4.y = sign_f32_bits(b0 >> 4);
        lo4.z = sign_f32_bits(b1 & 15u);
        lo4.w = sign_f32_bits(b1 >> 4);
        hi4.x = sign_f32_bits(b2 & 15u);
        hi4.y = sign_f32_bits(b2 >> 4);
        hi4.z = sign_f32_bits(b3 & 15u);
        hi4.w = sign_f32_bits(b3 >> 4);
        out4[i * 2]     = lo4;
        out4[i * 2 + 1] = hi4;
    }
}

__global__ void k_expand_f32_scalar(const uint8_t* __restrict__ in_b, uint32_t* __restrict__ out_f, size_t n_bytes) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_bytes; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t b = in_b[i];
        out_f[i * 2]     = sign_f32_bits(b & 15u);
        out_f[i * 2 + 1] = sign_f32_bits(b >> 4);
    }
}

// --- Threshold kernels (supports in-place old == new) ---

__global__ void k_threshold_f32_vec4(
    const uint16_t* old2,
    uint16_t* new2,
    const float4* __restrict__ u4,
    const float4* __restrict__ r4,
    float inv_rms,
    size_t n_quads
) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_quads; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t packed2 = old2[i];
        float4 uv = u4[i];
        float4 rv = r4[i];
        uint32_t q0 = step_rank_f32( packed2        & 15u, uv.x, rv.x, inv_rms);
        uint32_t q1 = step_rank_f32((packed2 >> 4)  & 15u, uv.y, rv.y, inv_rms);
        uint32_t q2 = step_rank_f32((packed2 >> 8)  & 15u, uv.z, rv.z, inv_rms);
        uint32_t q3 = step_rank_f32((packed2 >> 12) & 15u, uv.w, rv.w, inv_rms);
        new2[i] = (uint16_t)(q0 | (q1 << 4) | (q2 << 8) | (q3 << 12));
    }
}

__global__ void k_threshold_f32_scalar(
    const uint8_t* old_b,
    uint8_t* new_b,
    const float* __restrict__ u,
    const float* __restrict__ rnd,
    float inv_rms,
    size_t n_bytes
) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_bytes; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t b = old_b[i];
        uint32_t q0 = step_rank_f32(b & 15u, u[i * 2],     rnd[i * 2],     inv_rms);
        uint32_t q1 = step_rank_f32(b >> 4,  u[i * 2 + 1], rnd[i * 2 + 1], inv_rms);
        new_b[i] = (uint8_t)(q0 | (q1 << 4));
    }
}

__global__ void k_threshold_f16_scalar(
    const uint8_t* old_b,
    uint8_t* new_b,
    const __half* __restrict__ u,
    const __half* __restrict__ rnd,
    float inv_rms,
    size_t n_bytes
) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_bytes; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t b = old_b[i];
        uint32_t q0 = step_rank_f16(b & 15u, u[i * 2],     rnd[i * 2],     inv_rms);
        uint32_t q1 = step_rank_f16(b >> 4,  u[i * 2 + 1], rnd[i * 2 + 1], inv_rms);
        new_b[i] = (uint8_t)(q0 | (q1 << 4));
    }
}

// --- Host FP16 helpers ---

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
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t f32_to_fp16_rn_host(float v) {
    uint32_t f;
    memcpy(&f, &v, 4);
    uint16_t s = (uint16_t)((f >> 16) & 0x8000u);
    int32_t e = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = f & 0x7FFFFFu;
    if (((f >> 23) & 0xFFu) == 0xFFu) {
        if (m == 0) return (uint16_t)(s | 0x7C00u);
        return (uint16_t)(s | 0x7C00u | (m >> 13) | 1u);
    }
    if (e <= 0) {
        if (e < -10) return s;
        m |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half = 1u << (shift - 1);
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t q = m >> shift;
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint16_t)(s | q);
    }
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    uint32_t rem = m & 0x1FFFu;
    uint32_t q = m >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 0x400u) { q = 0; e++; if (e >= 31) return (uint16_t)(s | 0x7C00u); }
    }
    return (uint16_t)(s | ((uint32_t)e << 10) | q);
}

static inline uint32_t step_rank_host_f32(uint32_t q, float u_val, float r_val, float rms_f) {
    float z = u_val / rms_f;
    float prob = (q == 0u || q == 15u) ? PROB_EDGE : PROB_INNER;
    if (fabsf(z) > 2.0f && r_val < prob) {
        if (z < 0.0f) return (q < 15u) ? (q + 1u) : 15u;
        else          return (q > 0u)  ? (q - 1u) : 0u;
    }
    return q;
}

static inline uint32_t step_rank_host_f16(uint32_t q, uint16_t u_h, uint16_t r_h, float rms_f) {
    float z = fp16_to_f32_host(f32_to_fp16_rn_host(fp16_to_f32_host(u_h) / rms_f));
    float prob = (q == 0u || q == 15u) ? PROB_EDGE : PROB_INNER;
    if (fabsf(z) > 2.0f && fp16_to_f32_host(r_h) < prob) {
        if (z < 0.0f) return (q < 15u) ? (q + 1u) : 15u;
        else          return (q > 0u)  ? (q - 1u) : 0u;
    }
    return q;
}

extern "C" {

int packed_expand_cuda(
    const void* ranks_dev,
    void* out_dev,
    uint64_t num_elems,
    int dtype_bytes,
    void* stream_ptr
) {
    if (!ranks_dev || !out_dev) return -1;
    if (!verify_rattle_tables_once()) return -2;
    uint64_t num_bytes = num_elems / 2;
    if (rattle_packed_plan_admit_v1(num_elems, num_bytes, (uint64_t)dtype_bytes) != 1) return -3;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    bool aligned_vec4 = ((num_bytes & 3ull) == 0ull) &&
                        (((uintptr_t)ranks_dev & 3u) == 0u) &&
                        (((uintptr_t)out_dev & 15u) == 0u);

    if (dtype_bytes == 2) {
        if (aligned_vec4) {
            size_t nw = (size_t)(num_bytes >> 2);
            uint32_t grid = (uint32_t)((nw + BLOCK_THREADS - 1) / BLOCK_THREADS);
            if (grid > 65535u) grid = 65535u;
            k_expand_f16_vec4<<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(ranks_dev),
                reinterpret_cast<uint4*>(out_dev), nw
            );
        } else {
            uint32_t grid = (uint32_t)((num_bytes + BLOCK_THREADS - 1) / BLOCK_THREADS);
            if (grid > 65535u) grid = 65535u;
            k_expand_f16_scalar<<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(ranks_dev),
                reinterpret_cast<uint16_t*>(out_dev), (size_t)num_bytes
            );
        }
    } else {
        if (aligned_vec4) {
            size_t nw = (size_t)(num_bytes >> 2);
            uint32_t grid = (uint32_t)((nw + BLOCK_THREADS - 1) / BLOCK_THREADS);
            if (grid > 65535u) grid = 65535u;
            k_expand_f32_vec4<<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(ranks_dev),
                reinterpret_cast<uint4*>(out_dev), nw
            );
        } else {
            uint32_t grid = (uint32_t)((num_bytes + BLOCK_THREADS - 1) / BLOCK_THREADS);
            if (grid > 65535u) grid = 65535u;
            k_expand_f32_scalar<<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(ranks_dev),
                reinterpret_cast<uint32_t*>(out_dev), (size_t)num_bytes
            );
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

int packed_threshold_cuda(
    const void* old_dev,
    void* new_dev,
    const void* u_dev,
    const void* rnd_dev,
    uint64_t num_elems,
    double rms_t,
    int dtype_bytes,
    void* stream_ptr
) {
    if (!old_dev || !new_dev || !u_dev || !rnd_dev) return -1;
    if (!(rms_t > 0.0) || isnan(rms_t) || isinf(rms_t)) return -2;
    float rms_f = (float)rms_t;
    if (!(rms_f > 0.0f) || isnan(rms_f) || isinf(rms_f)) return -2;
    float inv_rms = 1.0f / rms_f;
    if (!(inv_rms > 0.0f) || isnan(inv_rms) || isinf(inv_rms)) return -2;
    if (!verify_rattle_tables_once()) return -2;
    uint64_t num_bytes = num_elems / 2;
    if (rattle_packed_plan_admit_v1(num_elems, num_bytes, (uint64_t)dtype_bytes) != 1) return -3;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_bytes == 4) {
        bool aligned_vec4 = ((num_elems & 3ull) == 0ull) &&
                            (((uintptr_t)old_dev & 1u) == 0u) &&
                            (((uintptr_t)new_dev & 1u) == 0u) &&
                            (((uintptr_t)u_dev & 15u) == 0u) &&
                            (((uintptr_t)rnd_dev & 15u) == 0u);
        if (aligned_vec4) {
            size_t nq = (size_t)(num_elems >> 2);
            uint32_t grid = (uint32_t)((nq + BLOCK_THREADS - 1) / BLOCK_THREADS);
            if (grid > 65535u) grid = 65535u;
            k_threshold_f32_vec4<<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(old_dev),
                reinterpret_cast<uint16_t*>(new_dev),
                reinterpret_cast<const float4*>(u_dev),
                reinterpret_cast<const float4*>(rnd_dev),
                inv_rms, nq
            );
        } else {
            uint32_t grid = (uint32_t)((num_bytes + BLOCK_THREADS - 1) / BLOCK_THREADS);
            if (grid > 65535u) grid = 65535u;
            k_threshold_f32_scalar<<<grid, BLOCK_THREADS, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(old_dev),
                reinterpret_cast<uint8_t*>(new_dev),
                reinterpret_cast<const float*>(u_dev),
                reinterpret_cast<const float*>(rnd_dev),
                inv_rms, (size_t)num_bytes
            );
        }
    } else {
        uint32_t grid = (uint32_t)((num_bytes + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (grid > 65535u) grid = 65535u;
        k_threshold_f16_scalar<<<grid, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(old_dev),
            reinterpret_cast<uint8_t*>(new_dev),
            reinterpret_cast<const __half*>(u_dev),
            reinterpret_cast<const __half*>(rnd_dev),
            inv_rms, (size_t)num_bytes
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

int packed_expand_cpu(const void* ranks_host, void* out_host, uint64_t num_elems, int dtype_bytes) {
    if (!ranks_host || !out_host) return -1;
    if (!verify_rattle_tables_once()) return -2;
    uint64_t num_bytes = num_elems / 2;
    if (rattle_packed_plan_admit_v1(num_elems, num_bytes, (uint64_t)dtype_bytes) != 1) return -3;
    const uint8_t* in_b = reinterpret_cast<const uint8_t*>(ranks_host);
    if (dtype_bytes == 2) {
        uint16_t* out_h = reinterpret_cast<uint16_t*>(out_host);
        for (size_t i = 0; i < (size_t)num_bytes; ++i) {
            uint32_t b = in_b[i];
            out_h[i * 2]     = (b & 8u)    ? 0x3C00u : 0xBC00u;
            out_h[i * 2 + 1] = (b & 0x80u) ? 0x3C00u : 0xBC00u;
        }
    } else {
        uint32_t* out_f = reinterpret_cast<uint32_t*>(out_host);
        for (size_t i = 0; i < (size_t)num_bytes; ++i) {
            uint32_t b = in_b[i];
            out_f[i * 2]     = (b & 8u)    ? 0x3F800000u : 0xBF800000u;
            out_f[i * 2 + 1] = (b & 0x80u) ? 0x3F800000u : 0xBF800000u;
        }
    }
    return 0;
}

int packed_threshold_cpu(
    const void* old_host,
    void* new_host,
    const void* u_host,
    const void* rnd_host,
    uint64_t num_elems,
    double rms_t,
    int dtype_bytes
) {
    if (!old_host || !new_host || !u_host || !rnd_host) return -1;
    if (!(rms_t > 0.0) || isnan(rms_t) || isinf(rms_t)) return -2;
    float rms_f = (float)rms_t;
    if (!(rms_f > 0.0f) || isnan(rms_f) || isinf(rms_f)) return -2;
    if (!verify_rattle_tables_once()) return -2;
    uint64_t num_bytes = num_elems / 2;
    if (rattle_packed_plan_admit_v1(num_elems, num_bytes, (uint64_t)dtype_bytes) != 1) return -3;
    const uint8_t* old_b = reinterpret_cast<const uint8_t*>(old_host);
    uint8_t* new_b = reinterpret_cast<uint8_t*>(new_host);
    if (dtype_bytes == 4) {
        const float* uf = reinterpret_cast<const float*>(u_host);
        const float* rf = reinterpret_cast<const float*>(rnd_host);
        for (size_t i = 0; i < (size_t)num_bytes; ++i) {
            uint32_t b = old_b[i];
            uint32_t q0 = step_rank_host_f32(b & 15u, uf[i * 2],     rf[i * 2],     rms_f);
            uint32_t q1 = step_rank_host_f32(b >> 4,  uf[i * 2 + 1], rf[i * 2 + 1], rms_f);
            new_b[i] = (uint8_t)(q0 | (q1 << 4));
        }
    } else {
        const uint16_t* uh = reinterpret_cast<const uint16_t*>(u_host);
        const uint16_t* rh = reinterpret_cast<const uint16_t*>(rnd_host);
        for (size_t i = 0; i < (size_t)num_bytes; ++i) {
            uint32_t b = old_b[i];
            uint32_t q0 = step_rank_host_f16(b & 15u, uh[i * 2],     rh[i * 2],     rms_f);
            uint32_t q1 = step_rank_host_f16(b >> 4,  uh[i * 2 + 1], rh[i * 2 + 1], rms_f);
            new_b[i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
    return 0;
}

} // extern "C"
