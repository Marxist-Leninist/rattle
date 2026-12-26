// Matched Native CUDA C++ (nvcc -O3 -arch=sm_75) Control Kernels
// Exports the EXACT SAME 14 kernel names & ABI as rattle_fused_factored_sm75.ptx
// (64x64 4x4-register-tiled GEMMs + Zero-dW Fused Factored + 4-Warp Flash-SDPA + Warp-LN).

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

extern "C" {

// 1) 64x64 Register-Tiled Forward GEMM (4x4/thread, unrolled K=16): Y[R, J] = A[R, I] @ W[J, I]^T
__global__ void rgpu_gemm64_fwd(
    const float* __restrict__ A, const float* __restrict__ W, float* __restrict__ Y,
    uint32_t R, uint32_t I, uint32_t J
) {
    __shared__ float smA[64][17];
    __shared__ float smB[16][65];
    uint32_t tx = threadIdx.x, ty = threadIdx.y;
    uint32_t bx = blockIdx.x, by = blockIdx.y;
    float c[4][4] = {{0.f}};

    for (uint32_t kb = 0; kb < I; kb += 16) {
        uint32_t k = kb + tx;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint32_t rr = by * 64 + ty + m * 16;
            smA[ty + m * 16][tx] = (rr < R && k < I) ? A[(size_t)rr * I + k] : 0.f;
            uint32_t wr = bx * 64 + ty + m * 16;
            smB[tx][ty + m * 16] = (wr < J && k < I) ? W[(size_t)wr * I + k] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) a[m] = smA[ty + m * 16][kk];
            #pragma unroll
            for (int n = 0; n < 4; ++n) b[n] = smB[kk][tx + n * 16];
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                    c[m][n] = fmaf(a[m], b[n], c[m][n]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        uint32_t rr = by * 64 + ty + m * 16;
        if (rr < R) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t jj = bx * 64 + tx + n * 16;
                if (jj < J) Y[(size_t)rr * J + jj] = c[m][n];
            }
        }
    }
}

// 2) 64x64 Register-Tiled Input-Grad GEMM (4x4/thread, unrolled K=16): dA[R, I] = dY[R, J] @ W[J, I]
__global__ void rgpu_gemm64_dx(
    const float* __restrict__ dY, const float* __restrict__ W, float* __restrict__ dA,
    uint32_t R, uint32_t J, uint32_t I
) {
    __shared__ float smA[64][17];
    __shared__ float smB[16][65];
    uint32_t tx = threadIdx.x, ty = threadIdx.y;
    uint32_t bx = blockIdx.x, by = blockIdx.y;
    float c[4][4] = {{0.f}};

    for (uint32_t kb = 0; kb < J; kb += 16) {
        uint32_t ka = kb + tx, kby = kb + ty;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint32_t rr = by * 64 + ty + m * 16;
            smA[ty + m * 16][tx] = (rr < R && ka < J) ? dY[(size_t)rr * J + ka] : 0.f;
            uint32_t ii = bx * 64 + tx + m * 16;
            smB[ty][tx + m * 16] = (kby < J && ii < I) ? W[(size_t)kby * I + ii] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) a[m] = smA[ty + m * 16][kk];
            #pragma unroll
            for (int n = 0; n < 4; ++n) b[n] = smB[kk][tx + n * 16];
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                    c[m][n] = fmaf(a[m], b[n], c[m][n]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        uint32_t rr = by * 64 + ty + m * 16;
        if (rr < R) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t ii = bx * 64 + tx + n * 16;
                if (ii < I) dA[(size_t)rr * I + ii] = c[m][n];
            }
        }
    }
}

__device__ __forceinline__ void reduce_rc_64(
    float c[4][4], float* smA_flat, float* smB_flat,
    float* __restrict__ r_sq, float* __restrict__ c_sq,
    uint32_t tx, uint32_t ty, uint32_t bx, uint32_t by, uint32_t J, uint32_t I
) {
    float rs[4] = {0.f, 0.f, 0.f, 0.f};
    float cs[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        uint32_t jj = by * 64 + ty + m * 16;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t ii = bx * 64 + tx + n * 16;
            float s = (jj < J && ii < I) ? (c[m][n] * c[m][n]) : 0.f;
            rs[m] += s; cs[n] += s;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int m = 0; m < 4; ++m) smA_flat[(m * 16 + ty) * 16 + tx] = rs[m];
    #pragma unroll
    for (int n = 0; n < 4; ++n) smB_flat[ty * 64 + n * 16 + tx] = cs[n];
    __syncthreads();
    if (tx == 0) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint32_t jj = by * 64 + ty + m * 16;
            if (jj < J) {
                float acc = 0.f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) acc += smA_flat[(m * 16 + ty) * 16 + k];
                atomicAdd(&r_sq[jj], acc);
            }
        }
    }
    if (ty == 0) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t ii = bx * 64 + tx + n * 16;
            if (ii < I) {
                float acc = 0.f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) acc += smB_flat[k * 64 + n * 16 + tx];
                atomicAdd(&c_sq[ii], acc);
            }
        }
    }
}

// 3) 64x64 Fused Backward-dW + Inline Row/Col Sum-Sq Reduction
__global__ void rgpu_gemm64_dw_factored_sq(
    const float* __restrict__ dY, const float* __restrict__ A,
    float* __restrict__ dW, float* __restrict__ r_sq, float* __restrict__ c_sq,
    uint32_t R, uint32_t J, uint32_t I, uint32_t mode
) {
    __shared__ float smA[64][17];
    __shared__ float smB[16][65];
    uint32_t tx = threadIdx.x, ty = threadIdx.y;
    uint32_t bx = blockIdx.x, by = blockIdx.y;
    float c[4][4] = {{0.f}};

    for (uint32_t kb = 0; kb < R; kb += 16) {
        uint32_t rk = kb + ty;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint32_t dyc = by * 64 + tx + m * 16;
            smA[tx + m * 16][ty] = (rk < R && dyc < J) ? dY[(size_t)rk * J + dyc] : 0.f;
            uint32_t ii = bx * 64 + tx + m * 16;
            smB[ty][tx + m * 16] = (rk < R && ii < I) ? A[(size_t)rk * I + ii] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) a[m] = smA[ty + m * 16][kk];
            #pragma unroll
            for (int n = 0; n < 4; ++n) b[n] = smB[kk][tx + n * 16];
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                    c[m][n] = fmaf(a[m], b[n], c[m][n]);
        }
        __syncthreads();
    }
    bool acc = (mode == 1 || mode == 2);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        uint32_t jj = by * 64 + ty + m * 16;
        if (jj < J) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t ii = bx * 64 + tx + n * 16;
                if (ii < I) {
                    if (acc) c[m][n] += dW[(size_t)jj * I + ii];
                    dW[(size_t)jj * I + ii] = c[m][n];
                }
            }
        }
    }
    if (mode == 1 || mode == 3) return;
    reduce_rc_64(c, &smA[0][0], &smB[0][0], r_sq, c_sq, tx, ty, bx, by, J, I);
}

// 4) 64x64 TRUE ZERO-dW FUSED BACKWARD-dW + FACTORED ADAMW EPILOGUE (Matched nvcc -O3 Honesty Control!)
__global__ void rgpu_gemm64_dw_zerodw_opt(
    const float* __restrict__ dY, const float* __restrict__ A,
    float* __restrict__ W, float* __restrict__ M,
    const float* __restrict__ r_ema, const float* __restrict__ c_ema, const float* __restrict__ inv_mr_ptr,
    float* __restrict__ r_sq_next, float* __restrict__ c_sq_next,
    uint32_t R, uint32_t J, uint32_t I,
    float lr, float beta1, float inv_bc1, float eps, float wd, float clip
) {
    __shared__ float smA[64][17];
    __shared__ float smB[16][65];
    uint32_t tx = threadIdx.x, ty = threadIdx.y;
    uint32_t bx = blockIdx.x, by = blockIdx.y;
    float c[4][4] = {{0.f}};

    for (uint32_t kb = 0; kb < R; kb += 16) {
        uint32_t rk = kb + ty;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint32_t dyc = by * 64 + tx + m * 16;
            smA[tx + m * 16][ty] = (rk < R && dyc < J) ? dY[(size_t)rk * J + dyc] : 0.f;
            uint32_t ii = bx * 64 + tx + m * 16;
            smB[ty][tx + m * 16] = (rk < R && ii < I) ? A[(size_t)rk * I + ii] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) a[m] = smA[ty + m * 16][kk];
            #pragma unroll
            for (int n = 0; n < 4; ++n) b[n] = smB[kk][tx + n * 16];
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                    c[m][n] = fmaf(a[m], b[n], c[m][n]);
        }
        __syncthreads();
    }

    float inv_mr = *inv_mr_ptr;
    float omb1 = 1.f - beta1;
    float decay = 1.f - lr * wd;
    float rv[4], cv[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        uint32_t jj = by * 64 + ty + m * 16;
        rv[m] = (jj < J) ? r_ema[jj] : 1.f;
        uint32_t ii = bx * 64 + tx + m * 16;
        cv[m] = (ii < I) ? c_ema[ii] : 1.f;
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        uint32_t jj = by * 64 + ty + m * 16;
        if (jj < J) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t ii = bx * 64 + tx + n * 16;
                if (ii < I) {
                    float g = c[m][n];
                    if (!(g == g)) g = 0.f;
                    g = fminf(fmaxf(g, -clip), clip);
                    c[m][n] = g;
                    size_t idx = (size_t)jj * I + ii;
                    float w = W[idx];
                    float mv = beta1 * M[idx] + omb1 * g;
                    M[idx] = mv;
                    float v_hat = fmaxf(eps, rv[m] * cv[n] * inv_mr);
                    W[idx] = w * decay - lr * (mv * inv_bc1) / (sqrtf(v_hat) + eps);
                }
            }
        }
    }
    reduce_rc_64(c, &smA[0][0], &smB[0][0], r_sq_next, c_sq_next, tx, ty, bx, by, J, I);
}

__global__ void rgpu_factored_rc_ema_update(
    float* __restrict__ r_ema, float* __restrict__ c_ema,
    float* __restrict__ r_sq, float* __restrict__ c_sq, float* __restrict__ inv_mr,
    uint32_t J, uint32_t I, float beta2, float inv_bc2, float eps
) {
    __shared__ float sm[256];
    uint32_t tid = threadIdx.x;
    float omb2 = 1.f - beta2;
    float invI = 1.f / (float)I, invJ = 1.f / (float)J;
    float psum = 0.f;
    for (uint32_t j = tid; j < J; j += 256) {
        float v = r_sq[j] * invI; r_sq[j] = 0.f;
        float e = beta2 * r_ema[j] + omb2 * v;
        r_ema[j] = e; psum += e;
    }
    for (uint32_t i = tid; i < I; i += 256) {
        float v = c_sq[i] * invJ; c_sq[i] = 0.f;
        c_ema[i] = beta2 * c_ema[i] + omb2 * v;
    }
    sm[tid] = psum;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        float mean_r = fmaxf(sm[0] * invJ, eps);
        *inv_mr = inv_bc2 / mean_r;
    }
}

__global__ void rgpu_factored_adamw_2d(
    float* __restrict__ W, const float* __restrict__ dW, float* __restrict__ M,
    const float* __restrict__ r_ema, const float* __restrict__ c_ema, const float* __restrict__ inv_mr_ptr,
    uint32_t J, uint32_t I, float lr, float beta1, float inv_bc1, float eps, float wd, float clip
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= J * I) return;
    uint32_t j = idx / I, i = idx % I;
    float g = dW[idx];
    if (!(g == g)) g = 0.f;
    g = fminf(fmaxf(g, -clip), clip);
    float m = beta1 * M[idx] + (1.f - beta1) * g;
    M[idx] = m;
    float v_hat = fmaxf(eps, r_ema[j] * c_ema[i] * (*inv_mr_ptr));
    W[idx] = W[idx] * (1.f - lr * wd) - lr * (m * inv_bc1) / (sqrtf(v_hat) + eps);
}

__global__ void rgpu_adamw_1d_zero(
    float* __restrict__ W, float* __restrict__ dW, float* __restrict__ M, float* __restrict__ V,
    uint32_t N, float lr, float beta1, float beta2, float inv_bc1, float inv_bc2, float eps, float wd, float clip
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float g = dW[idx];
    dW[idx] = 0.f;
    if (!(g == g)) g = 0.f;
    g = fminf(fmaxf(g, -clip), clip);
    float m = beta1 * M[idx] + (1.f - beta1) * g;
    float v = beta2 * V[idx] + (1.f - beta2) * g * g;
    M[idx] = m; V[idx] = v;
    W[idx] = W[idx] * (1.f - lr * wd) - lr * (m * inv_bc1) / (sqrtf(v * inv_bc2) + eps);
}

__global__ void rgpu_add_out(float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b, uint32_t N) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) dst[idx] = a[idx] + b[idx];
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

// 9) 4-Warp Shared-Memory-Tiled Flash-SDPA Forward (hd=32, ZERO P matrix!)
__global__ void rgpu_flash_sdpa_fwd(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    float* __restrict__ O, float* __restrict__ L,
    uint32_t BH, uint32_t T, float inv_s, uint32_t is_causal
) {
    __shared__ float smK[4][32];
    __shared__ float smV[4][32];
    uint32_t d = threadIdx.x, wy = threadIdx.y;
    uint32_t qb = blockIdx.x, bh = blockIdx.y;
    uint32_t q = qb * 4 + wy;
    bool valid_q = (q < T);

    size_t head_off = (size_t)bh * T * 32;
    Q += head_off; K += head_off; V += head_off; O += head_off;
    L += (size_t)bh * T;

    float q_d = valid_q ? Q[q * 32 + d] : 0.f;
    float m = -1e20f, l = 0.f, o_d = 0.f;
    uint32_t k_end = is_causal ? min(T, qb * 4 + 4) : T;
    uint32_t k_lim = is_causal ? q : (T - 1);

    for (uint32_t kb = 0; kb < k_end; kb += 4) {
        uint32_t kl = kb + wy;
        smK[wy][d] = (kl < T) ? K[kl * 32 + d] : 0.f;
        smV[wy][d] = (kl < T) ? V[kl * 32 + d] : 0.f;
        __syncthreads();
        if (valid_q) {
            #pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                uint32_t k = kb + u;
                if (k <= k_lim) {
                    float s = warp_sum_f32(q_d * smK[u][d]) * inv_s;
                    float m_new = fmaxf(m, s);
                    float alpha = __expf(m - m_new);
                    float p = __expf(s - m_new);
                    l = l * alpha + p;
                    o_d = o_d * alpha + p * smV[u][d];
                    m = m_new;
                }
            }
        }
        __syncthreads();
    }
    if (valid_q) {
        O[q * 32 + d] = o_d / l;
        if (d == 0) L[q] = m + __logf(l);
    }
}

// 10) 4-Warp Shared-Memory-Tiled Flash-SDPA Backward dQ + D_buf
__global__ void rgpu_flash_sdpa_bwd_dq(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ O, const float* __restrict__ dO, const float* __restrict__ L,
    float* __restrict__ Dbuf, float* __restrict__ dQ,
    uint32_t BH, uint32_t T, float inv_s, uint32_t is_causal
) {
    __shared__ float smK[4][32];
    __shared__ float smV[4][32];
    uint32_t d = threadIdx.x, wy = threadIdx.y;
    uint32_t qb = blockIdx.x, bh = blockIdx.y;
    uint32_t q = qb * 4 + wy;
    bool valid_q = (q < T);

    size_t head_off = (size_t)bh * T * 32;
    Q += head_off; K += head_off; V += head_off; O += head_off; dO += head_off; dQ += head_off;
    L += (size_t)bh * T; Dbuf += (size_t)bh * T;

    float q_d = 0.f, do_d = 0.f, D_q = 0.f, lse_q = 0.f, dq_d = 0.f;
    if (valid_q) {
        q_d = Q[q * 32 + d];
        do_d = dO[q * 32 + d];
        float o_d = O[q * 32 + d];
        D_q = warp_sum_f32(do_d * o_d);
        lse_q = L[q];
        if (d == 0) Dbuf[q] = D_q;
    }
    uint32_t k_end = is_causal ? min(T, qb * 4 + 4) : T;
    uint32_t k_lim = is_causal ? q : (T - 1);

    for (uint32_t kb = 0; kb < k_end; kb += 4) {
        uint32_t kl = kb + wy;
        smK[wy][d] = (kl < T) ? K[kl * 32 + d] : 0.f;
        smV[wy][d] = (kl < T) ? V[kl * 32 + d] : 0.f;
        __syncthreads();
        if (valid_q) {
            #pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                uint32_t k = kb + u;
                if (k <= k_lim) {
                    float s = warp_sum_f32(q_d * smK[u][d]) * inv_s;
                    float p = __expf(s - lse_q);
                    float dp = warp_sum_f32(do_d * smV[u][d]);
                    float ds = p * (dp - D_q) * inv_s;
                    dq_d = fmaf(ds, smK[u][d], dq_d);
                }
            }
        }
        __syncthreads();
    }
    if (valid_q) dQ[q * 32 + d] = dq_d;
}

// 11) 4-Warp Shared-Memory-Tiled Flash-SDPA Backward dK, dV
__global__ void rgpu_flash_sdpa_bwd_dkv(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ dO, const float* __restrict__ L, const float* __restrict__ Dbuf,
    float* __restrict__ dK, float* __restrict__ dV,
    uint32_t BH, uint32_t T, float inv_s, uint32_t is_causal
) {
    __shared__ float smQ[4][32];
    __shared__ float smdO[4][32];
    __shared__ float smL[4];
    __shared__ float smD[4];
    uint32_t d = threadIdx.x, wy = threadIdx.y;
    uint32_t kb = blockIdx.x, bh = blockIdx.y;
    uint32_t k = kb * 4 + wy;
    bool valid_k = (k < T);

    size_t head_off = (size_t)bh * T * 32;
    Q += head_off; K += head_off; V += head_off; dO += head_off; dK += head_off; dV += head_off;
    L += (size_t)bh * T; Dbuf += (size_t)bh * T;

    float k_d = valid_k ? K[k * 32 + d] : 0.f;
    float v_d = valid_k ? V[k * 32 + d] : 0.f;
    float dk_d = 0.f, dv_d = 0.f;
    uint32_t qb_start = is_causal ? (kb * 4) : 0;
    uint32_t k_min = is_causal ? k : 0;

    for (uint32_t qb = qb_start; qb < T; qb += 4) {
        uint32_t ql = qb + wy;
        smQ[wy][d] = (ql < T) ? Q[ql * 32 + d] : 0.f;
        smdO[wy][d] = (ql < T) ? dO[ql * 32 + d] : 0.f;
        if (d == 0) {
            smL[wy] = (ql < T) ? L[ql] : 0.f;
            smD[wy] = (ql < T) ? Dbuf[ql] : 0.f;
        }
        __syncthreads();
        if (valid_k) {
            #pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                uint32_t q = qb + u;
                if (q < T && q >= k_min) {
                    float s = warp_sum_f32(smQ[u][d] * k_d) * inv_s;
                    float p = __expf(s - smL[u]);
                    dv_d = fmaf(p, smdO[u][d], dv_d);
                    float dp = warp_sum_f32(smdO[u][d] * v_d);
                    float ds = p * (dp - smD[u]) * inv_s;
                    dk_d = fmaf(ds, smQ[u][d], dk_d);
                }
            }
        }
        __syncthreads();
    }
    if (valid_k) {
        dK[k * 32 + d] = dk_d;
        dV[k * 32 + d] = dv_d;
    }
}

// 12) Warp-Coalesced LayerNorm Forward
__global__ void rgpu_ln_warp_fwd(
    const float* __restrict__ x, const float* __restrict__ g, const float* __restrict__ b,
    float* __restrict__ y, float* __restrict__ mean, float* __restrict__ rstd,
    uint32_t R, uint32_t D, float eps
) {
    uint32_t lane = threadIdx.x, row = blockIdx.x * 4 + threadIdx.y;
    if (row >= R) return;
    x += (size_t)row * D; y += (size_t)row * D;
    float invD = 1.f / (float)D;
    float s = 0.f;
    for (uint32_t d = lane; d < D; d += 32) s += x[d];
    float mu = warp_sum_f32(s) * invD;
    float v = 0.f;
    for (uint32_t d = lane; d < D; d += 32) { float t = x[d] - mu; v = fmaf(t, t, v); }
    float rs = 1.f / sqrtf(warp_sum_f32(v) * invD + eps);
    if (lane == 0) { mean[row] = mu; rstd[row] = rs; }
    for (uint32_t d = lane; d < D; d += 32) y[d] = (x[d] - mu) * rs * g[d] + b[d];
}

// 13) Warp-Coalesced LayerNorm Backward dx
__global__ void rgpu_ln_warp_bwd_dx(
    const float* __restrict__ dy, const float* __restrict__ x, const float* __restrict__ g,
    const float* __restrict__ mean, const float* __restrict__ rstd, float* __restrict__ dx,
    uint32_t R, uint32_t D
) {
    uint32_t lane = threadIdx.x, row = blockIdx.x * 4 + threadIdx.y;
    if (row >= R) return;
    float mu = mean[row], rs = rstd[row], invD = 1.f / (float)D;
    dy += (size_t)row * D; x += (size_t)row * D; dx += (size_t)row * D;
    float s1 = 0.f, s2 = 0.f;
    for (uint32_t d = lane; d < D; d += 32) {
        float xh = (x[d] - mu) * rs;
        float dg = dy[d] * g[d];
        s1 += dg; s2 = fmaf(dg, xh, s2);
    }
    s1 = warp_sum_f32(s1) * invD;
    s2 = warp_sum_f32(s2) * invD;
    for (uint32_t d = lane; d < D; d += 32) {
        float xh = (x[d] - mu) * rs;
        dx[d] = (dy[d] * g[d] - s1 - xh * s2) * rs;
    }
}

// 14) 2D-Tiled Coalesced LayerNorm Backward dg/db
__global__ void rgpu_ln_tiled_bwd_dgdb(
    const float* __restrict__ dy, const float* __restrict__ x,
    const float* __restrict__ mean, const float* __restrict__ rstd,
    float* __restrict__ dg, float* __restrict__ db, uint32_t R, uint32_t D
) {
    uint32_t d = blockIdx.x * 32 + threadIdx.x;
    if (d >= D) return;
    float acc_g = 0.f, acc_b = 0.f;
    for (uint32_t r = blockIdx.y; r < R; r += gridDim.y) {
        float mu = mean[r], rs = rstd[r];
        float yv = dy[(size_t)r * D + d];
        float xv = x[(size_t)r * D + d];
        acc_g = fmaf(yv, (xv - mu) * rs, acc_g);
        acc_b += yv;
    }
    atomicAdd(&dg[d], acc_g);
    atomicAdd(&db[d], acc_b);
}

} // extern "C"
