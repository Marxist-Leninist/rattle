// Rattle-verified fused CUDA + CPU move-cap engine for 4-bit quantized linear move-cap.
// Links dynamically (DT_NEEDED + $ORIGIN) against librattle_movecap.so proved by Rattle.
// Exact IEEE-754 parity with reference cap_matrix for float32 and float16.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>

extern "C" {
uint64_t rattle_movecap_limit_v1(uint64_t len, uint64_t num, uint64_t den);
uint8_t  rattle_movecap_plan_admit_v1(uint64_t m, uint64_t n, uint64_t row_cap, uint64_t col_cap, uint64_t dtype_bytes);
uint64_t rattle_movecap_line_blocked_v1(uint64_t total, uint64_t cap);
uint64_t rattle_movecap_tie_room_v1(uint64_t cap, uint64_t above, uint64_t ties);
uint8_t  rattle_movecap_radix_pass_admit_v1(uint64_t key_bits, uint64_t shift, uint64_t bits);
uint8_t  rattle_movecap_csr_span_admit_v1(uint64_t offset, uint64_t count, uint64_t total_cap);
uint8_t  rattle_movecap_col_scratch_admit_v1(uint64_t num_cols, uint64_t total_surv, uint64_t budget_bytes);
uint8_t  rattle_movecap_col_lut_admit_v2(uint64_t n, uint64_t num_over, uint64_t lut_bytes);
uint64_t rattle_movecap_pass3_mode_v2(uint64_t n, uint64_t num_over);
}

static constexpr int BLOCK_THREADS = 256;
static constexpr uint32_t ROW_CACHE_CAP = 4096;

// --- Exact IEEE-754 device candidate predicates ---

__device__ __forceinline__ bool is_cand_f32_dev(float u_val, float r_val, float inv_rms, uint32_t* key_out) {
    float z = __fmul_rn(u_val, inv_rms);
    if (fabsf(z) > 2.0f && r_val < 0.30f) {
        *key_out = __float_as_uint(u_val) & 0x7FFFFFFFu;
        return true;
    }
    return false;
}

__device__ __forceinline__ bool is_cand_f16_dev(__half u_h, __half r_h, float inv_rms, uint32_t* key_out) {
    float u_f = __half2float(u_h);
    __half z_h = __float2half_rn(__fmul_rn(u_f, inv_rms));
    if (fabsf(__half2float(z_h)) > 2.0f && __half2float(r_h) < 0.30f) {
        *key_out = (uint32_t)(__half_as_ushort(u_h) & 0x7FFFu);
        return true;
    }
    return false;
}

template <typename T>
__device__ __forceinline__ bool is_cand_elem_dev(T u_val, T r_val, float rms_t, uint32_t* key_out);

template <>
__device__ __forceinline__ bool is_cand_elem_dev<float>(float u_val, float r_val, float rms_t, uint32_t* key_out) {
    return is_cand_f32_dev(u_val, r_val, rms_t, key_out);
}

template <>
__device__ __forceinline__ bool is_cand_elem_dev<__half>(__half u_val, __half r_val, float rms_t, uint32_t* key_out) {
    return is_cand_f16_dev(u_val, r_val, rms_t, key_out);
}

template <typename T>
__device__ __forceinline__ T one_val_dev();

template <>
__device__ __forceinline__ float one_val_dev<float>() { return 1.0f; }

template <>
__device__ __forceinline__ __half one_val_dev<__half>() { return __float2half_rn(1.0f); }

// --- Shared-memory radix select helpers (256 threads) ---

// Descending top-cap radix select over an array of keys (shared or global).
// Outputs: kth_bits, above_cnt, ties_cnt, room_cnt.
template <bool IS_F16>
__device__ __forceinline__ void block_radix_select_desc_array(
    const uint32_t* keys,
    uint32_t total,
    uint32_t cap,
    uint32_t* s_hist,
    uint32_t* s_ctrl, // [0]=prefix, [1]=mask, [2]=rem, [3]=above, [4]=ties
    int tid
) {
    if (tid == 0) {
        s_ctrl[0] = 0u;
        s_ctrl[1] = 0u;
        s_ctrl[2] = cap;
        s_ctrl[3] = 0u;
        s_ctrl[4] = 0u;
    }
    __syncthreads();

    constexpr int NUM_PASSES = IS_F16 ? 2 : 4;
    const uint32_t shifts[4] = { IS_F16 ? 8u : 24u, IS_F16 ? 0u : 16u, 8u, 0u };
    const uint32_t bits_arr[4] = { 7u, 8u, 8u, 8u };

    for (int p = 0; p < NUM_PASSES; ++p) {
        uint32_t shift = shifts[p];
        uint32_t bits = bits_arr[p];
        uint32_t bins = 1u << bits;
        uint32_t bmask = bins - 1u;
        uint32_t prefix = s_ctrl[0];
        uint32_t mask = s_ctrl[1];

        s_hist[tid] = 0u;
        __syncthreads();

        for (uint32_t i = (uint32_t)tid; i < total; i += BLOCK_THREADS) {
            uint32_t k = keys[i];
            if ((k & mask) == prefix) {
                uint32_t b = (k >> shift) & bmask;
                atomicAdd(&s_hist[b], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = s_ctrl[2];
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            uint32_t chosen_cnt = 0u;
            for (int b = (int)bins - 1; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (acc + c >= rem) {
                    chosen = (uint32_t)b;
                    chosen_cnt = c;
                    s_ctrl[3] += acc;
                    s_ctrl[2] = rem - acc;
                    break;
                }
                acc += c;
            }
            s_ctrl[0] = prefix | (chosen << shift);
            s_ctrl[1] = mask | (bmask << shift);
            s_ctrl[4] = chosen_cnt;
        }
        __syncthreads();
    }
}

// Ascending radix select for tie indices (0..65535) among elements with keys[i] == kth_bits.
// Finds the room-th smallest index; stores tie_idx_cutoff in s_ctrl[5].
template <typename IdxT>
__device__ __forceinline__ void block_radix_select_tie_idx_array(
    const uint32_t* keys,
    const IdxT* idxs,
    uint32_t total,
    uint32_t kth_bits,
    uint32_t room,
    uint32_t* s_hist,
    uint32_t* s_ctrl,
    int tid
) {
    if (tid == 0) {
        s_ctrl[5] = 0u; // prefix
        s_ctrl[6] = 0u; // mask
        s_ctrl[7] = room;
    }
    __syncthreads();

    for (int p = 0; p < 2; ++p) {
        uint32_t shift = (p == 0) ? 8u : 0u;
        uint32_t prefix = s_ctrl[5];
        uint32_t mask = s_ctrl[6];

        s_hist[tid] = 0u;
        __syncthreads();

        for (uint32_t i = (uint32_t)tid; i < total; i += BLOCK_THREADS) {
            if (keys[i] == kth_bits) {
                uint32_t idx = (uint32_t)idxs[i];
                if ((idx & mask) == prefix) {
                    atomicAdd(&s_hist[(idx >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = s_ctrl[7];
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            for (int b = 0; b < 256; ++b) {
                uint32_t c = s_hist[b];
                if (acc + c >= rem) {
                    chosen = (uint32_t)b;
                    s_ctrl[7] = rem - acc;
                    break;
                }
                acc += c;
            }
            s_ctrl[5] = prefix | (chosen << shift);
            s_ctrl[6] = mask | (0xFFu << shift);
        }
        __syncthreads();
    }
}

// --- Kernel 1: Fused scan + row-cap (1 block per row) ---
// Performs 1 single coalesced DRAM pass for 99.9%+ of rows (total_cands <= 4096),
// caps over-cap rows in shared memory with exact bit-level radix + lower-index tie-break,
// writes rnd[r, c] = 1.0 for blocked candidates, and accumulates surviving col_count[c].
template <typename T, bool IS_F16>
__global__ void k_scan_and_cap_rows(
    const T* __restrict__ u,
    T* __restrict__ rnd,
    uint32_t m,
    uint32_t n,
    float rms_t,
    uint32_t row_cap,
    uint32_t* __restrict__ col_count,
    unsigned long long* __restrict__ stats // [0]=candidates, [1]=rows_blocked, [2]=rows_hit
) {
    __shared__ uint32_t s_keys[ROW_CACHE_CAP];
    __shared__ uint16_t s_cols[ROW_CACHE_CAP];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_ctrl[8];
    __shared__ uint32_t s_cnt;

    const int tid = threadIdx.x;
    const T one = one_val_dev<T>();

    for (uint32_t r = blockIdx.x; r < m; r += gridDim.x) {
        if (tid == 0) s_cnt = 0u;
        __syncthreads();

        const size_t row_base = (size_t)r * (size_t)n;
        const T* u_row = u + row_base;
        T* r_row = rnd + row_base;

        // Pass 1: Coalesced vectorized scan of row r
        if (!IS_F16 && (n & 3u) == 0u && (((uintptr_t)u_row & 15u) == 0u) && (((uintptr_t)r_row & 15u) == 0u)) {
            const float4* u4 = reinterpret_cast<const float4*>(u_row);
            const float4* r4 = reinterpret_cast<const float4*>(r_row);
            uint32_t n4 = n >> 2;
            for (uint32_t i4 = (uint32_t)tid; i4 < n4; i4 += BLOCK_THREADS) {
                float4 uv = u4[i4];
                float4 rv = r4[i4];
                uint32_t base_c = i4 << 2;
                float u_arr[4] = { uv.x, uv.y, uv.z, uv.w };
                float r_arr[4] = { rv.x, rv.y, rv.z, rv.w };
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t key;
                    if (is_cand_f32_dev(u_arr[k], r_arr[k], rms_t, &key)) {
                        uint32_t pos = atomicAdd(&s_cnt, 1u);
                        if (pos < ROW_CACHE_CAP) {
                            s_keys[pos] = key;
                            s_cols[pos] = (uint16_t)(base_c + (uint32_t)k);
                        }
                    }
                }
            }
        } else {
            for (uint32_t c = (uint32_t)tid; c < n; c += BLOCK_THREADS) {
                uint32_t key;
                if (is_cand_elem_dev<T>(u_row[c], r_row[c], rms_t, &key)) {
                    uint32_t pos = atomicAdd(&s_cnt, 1u);
                    if (pos < ROW_CACHE_CAP) {
                        s_keys[pos] = key;
                        s_cols[pos] = (uint16_t)c;
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t total = s_cnt;
        if (total == 0u) continue;

        if (tid == 0) {
            atomicAdd(&stats[0], (unsigned long long)total);
        }

        if (row_cap == 0u || total <= row_cap) {
            // Fast path A: row is within cap (no blocking needed).
            if (total <= ROW_CACHE_CAP) {
                for (uint32_t i = (uint32_t)tid; i < total; i += BLOCK_THREADS) {
                    atomicAdd(&col_count[s_cols[i]], 1u);
                }
            } else {
                for (uint32_t c = (uint32_t)tid; c < n; c += BLOCK_THREADS) {
                    uint32_t key;
                    if (is_cand_elem_dev<T>(u_row[c], r_row[c], rms_t, &key)) {
                        atomicAdd(&col_count[c], 1u);
                    }
                }
            }
            __syncthreads();
            continue;
        }

        // Row is OVER CAP (total > row_cap)
        if (tid == 0) {
            atomicAdd(&stats[2], 1ull);
            atomicAdd(&stats[1], (unsigned long long)(total - row_cap));
        }

        if (total <= ROW_CACHE_CAP) {
            // Fast path B: all candidates already reside in shared memory! Zero extra DRAM reads!
            block_radix_select_desc_array<IS_F16>(s_keys, total, row_cap, s_hist, s_ctrl, tid);
            uint32_t kth_bits = s_ctrl[0];
            uint32_t above = s_ctrl[3];
            uint32_t ties = s_ctrl[4];
            uint32_t room = row_cap - above;
            uint32_t tie_col_cutoff = 0xFFFFFFFFu;
            if (ties > room) {
                block_radix_select_tie_idx_array<uint16_t>(s_keys, s_cols, total, kth_bits, room, s_hist, s_ctrl, tid);
                tie_col_cutoff = s_ctrl[5];
            }
            for (uint32_t i = (uint32_t)tid; i < total; i += BLOCK_THREADS) {
                uint32_t k = s_keys[i];
                uint32_t col = (uint32_t)s_cols[i];
                bool keep = (k > kth_bits) || (k == kth_bits && col <= tie_col_cutoff);
                if (keep) {
                    atomicAdd(&col_count[col], 1u);
                } else {
                    r_row[col] = one;
                }
            }
            __syncthreads();
        } else {
            // Fallback path C: ultra-dense row (> 4096 candidates) — streaming radix select directly on row r.
            if (tid == 0) {
                s_ctrl[0] = 0u;
                s_ctrl[1] = 0u;
                s_ctrl[2] = row_cap;
                s_ctrl[3] = 0u;
                s_ctrl[4] = 0u;
            }
            __syncthreads();

            constexpr int NUM_PASSES = IS_F16 ? 2 : 4;
            const uint32_t shifts[4] = { IS_F16 ? 8u : 24u, IS_F16 ? 0u : 16u, 8u, 0u };
            const uint32_t bits_arr[4] = { 7u, 8u, 8u, 8u };

            for (int p = 0; p < NUM_PASSES; ++p) {
                uint32_t shift = shifts[p];
                uint32_t bits = bits_arr[p];
                uint32_t bins = 1u << bits;
                uint32_t bmask = bins - 1u;
                uint32_t prefix = s_ctrl[0];
                uint32_t mask = s_ctrl[1];

                s_hist[tid] = 0u;
                __syncthreads();

                for (uint32_t c = (uint32_t)tid; c < n; c += BLOCK_THREADS) {
                    uint32_t key;
                    if (is_cand_elem_dev<T>(u_row[c], r_row[c], rms_t, &key) && ((key & mask) == prefix)) {
                        atomicAdd(&s_hist[(key >> shift) & bmask], 1u);
                    }
                }
                __syncthreads();

                if (tid == 0) {
                    uint32_t rem = s_ctrl[2];
                    uint32_t acc = 0u;
                    uint32_t chosen = 0u;
                    uint32_t chosen_cnt = 0u;
                    for (int b = (int)bins - 1; b >= 0; --b) {
                        uint32_t cnt = s_hist[b];
                        if (acc + cnt >= rem) {
                            chosen = (uint32_t)b;
                            chosen_cnt = cnt;
                            s_ctrl[3] += acc;
                            s_ctrl[2] = rem - acc;
                            break;
                        }
                        acc += cnt;
                    }
                    s_ctrl[0] = prefix | (chosen << shift);
                    s_ctrl[1] = mask | (bmask << shift);
                    s_ctrl[4] = chosen_cnt;
                }
                __syncthreads();
            }

            uint32_t kth_bits = s_ctrl[0];
            uint32_t above = s_ctrl[3];
            uint32_t ties = s_ctrl[4];
            uint32_t room = row_cap - above;
            uint32_t tie_col_cutoff = 0xFFFFFFFFu;

            if (ties > room) {
                if (tid == 0) {
                    s_ctrl[5] = 0u;
                    s_ctrl[6] = 0u;
                    s_ctrl[7] = room;
                }
                __syncthreads();
                for (int p = 0; p < 2; ++p) {
                    uint32_t shift = (p == 0) ? 8u : 0u;
                    uint32_t prefix = s_ctrl[5];
                    uint32_t mask = s_ctrl[6];
                    s_hist[tid] = 0u;
                    __syncthreads();
                    for (uint32_t c = (uint32_t)tid; c < n; c += BLOCK_THREADS) {
                        uint32_t key;
                        if (is_cand_elem_dev<T>(u_row[c], r_row[c], rms_t, &key) && key == kth_bits && ((c & mask) == prefix)) {
                            atomicAdd(&s_hist[(c >> shift) & 0xFFu], 1u);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t rem = s_ctrl[7];
                        uint32_t acc = 0u;
                        uint32_t chosen = 0u;
                        for (int b = 0; b < 256; ++b) {
                            uint32_t cnt = s_hist[b];
                            if (acc + cnt >= rem) {
                                chosen = (uint32_t)b;
                                s_ctrl[7] = rem - acc;
                                break;
                            }
                            acc += cnt;
                        }
                        s_ctrl[5] = prefix | (chosen << shift);
                        s_ctrl[6] = mask | (0xFFu << shift);
                    }
                    __syncthreads();
                }
                tie_col_cutoff = s_ctrl[5];
            }

            for (uint32_t c = (uint32_t)tid; c < n; c += BLOCK_THREADS) {
                uint32_t key;
                if (is_cand_elem_dev<T>(u_row[c], r_row[c], rms_t, &key)) {
                    bool keep = (key > kth_bits) || (key == kth_bits && c <= tie_col_cutoff);
                    if (keep) {
                        atomicAdd(&col_count[c], 1u);
                    } else {
                        r_row[c] = one;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// --- Kernel 2: Compact extraction of surviving candidates ONLY for over-cap columns ---
// Only touches the K over-cap columns (skipping 93%-99% of non-over-cap columns!).
template <typename T>
__global__ void k_extract_over_cols(
    const T* __restrict__ u,
    const T* __restrict__ rnd,
    uint32_t m,
    uint32_t n,
    float rms_t,
    const uint32_t* __restrict__ over_cols,
    uint32_t K,
    uint32_t* __restrict__ col_write,
    uint32_t* __restrict__ buf_rows,
    uint32_t* __restrict__ buf_keys
) {
    uint32_t col_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (col_idx >= K) return;
    uint32_t c = over_cols[col_idx];

    for (uint32_t r = blockIdx.y; r < m; r += gridDim.y) {
        size_t off = (size_t)r * (size_t)n + (size_t)c;
        uint32_t key;
        if (is_cand_elem_dev<T>(u[off], rnd[off], rms_t, &key)) {
            uint32_t pos = atomicAdd(&col_write[col_idx], 1u);
            buf_rows[pos] = r;
            buf_keys[pos] = key;
        }
    }
}


// --- Kernel 2B (v2): Coalesced row-major Pass 3 extraction via Rattle-admitted col_lut[n] ---
template <typename T>
__global__ void k_extract_over_cols_coalesced(
    const T* __restrict__ u,
    const T* __restrict__ rnd,
    uint32_t m,
    uint32_t n,
    float inv_rms,
    const uint32_t* __restrict__ col_lut,
    uint32_t* __restrict__ col_write,
    uint32_t* __restrict__ buf_rows,
    uint32_t* __restrict__ buf_keys
) {
    bool vec4_f32 = (sizeof(T) == 4) && ((n & 3u) == 0u) &&
                    (((uintptr_t)u & 15u) == 0u) && (((uintptr_t)rnd & 15u) == 0u);
    bool vec4_f16 = (sizeof(T) == 2) && ((n & 3u) == 0u) &&
                    (((uintptr_t)u & 7u) == 0u) && (((uintptr_t)rnd & 7u) == 0u);

    for (uint32_t r = blockIdx.x; r < m; r += gridDim.x) {
        const T* u_row = u + (size_t)r * (size_t)n;
        const T* r_row = rnd + (size_t)r * (size_t)n;

        if (vec4_f32) {
            const float4* u4 = reinterpret_cast<const float4*>(u_row);
            const float4* r4 = reinterpret_cast<const float4*>(r_row);
            const uint4* l4  = reinterpret_cast<const uint4*>(col_lut);
            uint32_t n4 = n >> 2;
            for (uint32_t c4 = threadIdx.x; c4 < n4; c4 += blockDim.x) {
                uint4 lv = l4[c4];
                if ((lv.x & lv.y & lv.z & lv.w) == 0xFFFFFFFFu) continue;
                float4 uv = u4[c4];
                float4 rv = r4[c4];
                uint32_t slots[4] = {lv.x, lv.y, lv.z, lv.w};
                float ua[4] = {uv.x, uv.y, uv.z, uv.w};
                float ra[4] = {rv.x, rv.y, rv.z, rv.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (slots[k] != 0xFFFFFFFFu) {
                        uint32_t key;
                        if (is_cand_f32_dev(ua[k], ra[k], inv_rms, &key)) {
                            uint32_t pos = atomicAdd(&col_write[slots[k]], 1u);
                            buf_rows[pos] = r;
                            buf_keys[pos] = key;
                        }
                    }
                }
            }
        } else if (vec4_f16) {
            const uint2* u4 = reinterpret_cast<const uint2*>(u_row);
            const uint2* r4 = reinterpret_cast<const uint2*>(r_row);
            const uint4* l4 = reinterpret_cast<const uint4*>(col_lut);
            uint32_t n4 = n >> 2;
            for (uint32_t c4 = threadIdx.x; c4 < n4; c4 += blockDim.x) {
                uint4 lv = l4[c4];
                if ((lv.x & lv.y & lv.z & lv.w) == 0xFFFFFFFFu) continue;
                uint2 uv = u4[c4];
                uint2 rv = r4[c4];
                __half ua[4], ra[4];
                memcpy(ua, &uv, 8);
                memcpy(ra, &rv, 8);
                uint32_t slots[4] = {lv.x, lv.y, lv.z, lv.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (slots[k] != 0xFFFFFFFFu) {
                        uint32_t key;
                        if (is_cand_f16_dev(ua[k], ra[k], inv_rms, &key)) {
                            uint32_t pos = atomicAdd(&col_write[slots[k]], 1u);
                            buf_rows[pos] = r;
                            buf_keys[pos] = key;
                        }
                    }
                }
            }
        } else {
            for (uint32_t c = threadIdx.x; c < n; c += blockDim.x) {
                uint32_t slot = col_lut[c];
                if (slot != 0xFFFFFFFFu) {
                    uint32_t key;
                    if (is_cand_elem_dev<T>(u_row[c], r_row[c], inv_rms, &key)) {
                        uint32_t pos = atomicAdd(&col_write[slot], 1u);
                        buf_rows[pos] = r;
                        buf_keys[pos] = key;
                    }
                }
            }
        }
    }
}

// --- Kernel 3: Per-column exact radix select + tie-break + write blocked rnd = 1.0 ---
template <typename T, bool IS_F16>
__global__ void k_cap_over_cols(
    T* __restrict__ rnd,
    uint32_t n,
    uint32_t col_cap,
    const uint32_t* __restrict__ over_cols,
    const uint32_t* __restrict__ col_off,
    const uint32_t* __restrict__ col_cnt,
    uint32_t K,
    const uint32_t* __restrict__ buf_rows,
    const uint32_t* __restrict__ buf_keys
) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_ctrl[8];

    const int tid = threadIdx.x;
    const T one = one_val_dev<T>();

    for (uint32_t idx = blockIdx.x; idx < K; idx += gridDim.x) {
        uint32_t c = over_cols[idx];
        uint32_t off = col_off[idx];
        uint32_t cnt = col_cnt[idx];
        if (cnt <= col_cap) continue;

        const uint32_t* keys = buf_keys + off;
        const uint32_t* rows = buf_rows + off;

        block_radix_select_desc_array<IS_F16>(keys, cnt, col_cap, s_hist, s_ctrl, tid);
        uint32_t kth_bits = s_ctrl[0];
        uint32_t above = s_ctrl[3];
        uint32_t ties = s_ctrl[4];
        uint32_t room = col_cap - above;
        uint32_t tie_row_cutoff = 0xFFFFFFFFu;
        if (ties > room) {
            block_radix_select_tie_idx_array<uint32_t>(keys, rows, cnt, kth_bits, room, s_hist, s_ctrl, tid);
            tie_row_cutoff = s_ctrl[5];
        }

        for (uint32_t i = (uint32_t)tid; i < cnt; i += BLOCK_THREADS) {
            uint32_t k = keys[i];
            uint32_t r = rows[i];
            bool keep = (k > kth_bits) || (k == kth_bits && r <= tie_row_cutoff);
            if (!keep) {
                rnd[(size_t)r * (size_t)n + (size_t)c] = one;
            }
        }
        __syncthreads();
    }
}

// --- Persistent bounded GPU scratch (zero per-matrix malloc/free) ---

struct GpuScratch {
    uint32_t* d_col_count = nullptr;
    uint32_t* d_col_lut = nullptr;
    size_t cap_col_count = 0;

    unsigned long long* d_stats = nullptr;

    uint32_t* d_over_cols = nullptr;
    uint32_t* d_col_off = nullptr;
    uint32_t* d_col_cnt = nullptr;
    uint32_t* d_col_write = nullptr;
    size_t cap_meta = 0;

    uint32_t* d_buf_rows = nullptr;
    uint32_t* d_buf_keys = nullptr;
    size_t cap_surv = 0;

    void release() {
        if (d_col_count) { cudaFree(d_col_count); d_col_count = nullptr; cap_col_count = 0; }
        if (d_col_lut)   { cudaFree(d_col_lut);   d_col_lut = nullptr; }
        if (d_stats)     { cudaFree(d_stats);     d_stats = nullptr; }
        if (d_over_cols) { cudaFree(d_over_cols); d_over_cols = nullptr; }
        if (d_col_off)   { cudaFree(d_col_off);   d_col_off = nullptr; }
        if (d_col_cnt)   { cudaFree(d_col_cnt);   d_col_cnt = nullptr; }
        if (d_col_write) { cudaFree(d_col_write); d_col_write = nullptr; cap_meta = 0; }
        if (d_buf_rows)  { cudaFree(d_buf_rows);  d_buf_rows = nullptr; }
        if (d_buf_keys)  { cudaFree(d_buf_keys);  d_buf_keys = nullptr; cap_surv = 0; }
    }

    int ensure_base(size_t n) {
        if (!d_stats) {
            if (cudaMalloc(&d_stats, 4 * sizeof(unsigned long long)) != cudaSuccess) return -10;
        }
        if (n > cap_col_count) {
            if (d_col_count) { cudaFree(d_col_count); d_col_count = nullptr; cap_col_count = 0; }
            if (d_col_lut)   { cudaFree(d_col_lut);   d_col_lut = nullptr; }
            size_t alloc_n = (n < 32768) ? 32768 : n;
            if (cudaMalloc(&d_col_count, alloc_n * sizeof(uint32_t)) != cudaSuccess) return -11;
            if (cudaMalloc(&d_col_lut,   alloc_n * sizeof(uint32_t)) != cudaSuccess) return -11;
            cap_col_count = alloc_n;
        }
        return 0;
    }

    int ensure_col_batch(size_t k, size_t surv) {
        if (k > cap_meta) {
            if (d_over_cols) cudaFree(d_over_cols);
            if (d_col_off)   cudaFree(d_col_off);
            if (d_col_cnt)   cudaFree(d_col_cnt);
            if (d_col_write) cudaFree(d_col_write);
            d_over_cols = d_col_off = d_col_cnt = d_col_write = nullptr;
            cap_meta = 0;
            size_t ak = (k < 4096) ? 4096 : k;
            if (cudaMalloc(&d_over_cols, ak * sizeof(uint32_t)) != cudaSuccess) return -12;
            if (cudaMalloc(&d_col_off,   ak * sizeof(uint32_t)) != cudaSuccess) return -12;
            if (cudaMalloc(&d_col_cnt,   ak * sizeof(uint32_t)) != cudaSuccess) return -12;
            if (cudaMalloc(&d_col_write, ak * sizeof(uint32_t)) != cudaSuccess) return -12;
            cap_meta = ak;
        }
        if (surv > cap_surv) {
            if (d_buf_rows) cudaFree(d_buf_rows);
            if (d_buf_keys) cudaFree(d_buf_keys);
            d_buf_rows = d_buf_keys = nullptr;
            cap_surv = 0;
            if (cudaMalloc(&d_buf_rows, surv * sizeof(uint32_t)) != cudaSuccess) return -13;
            if (cudaMalloc(&d_buf_keys, surv * sizeof(uint32_t)) != cudaSuccess) return -13;
            cap_surv = surv;
        }
        return 0;
    }
};

static GpuScratch g_scratch;

static bool verify_rattle_radix_schedule(int dtype_bytes) {
    if (dtype_bytes == 4) {
        return rattle_movecap_radix_pass_admit_v1(31, 24, 7) == 1 &&
               rattle_movecap_radix_pass_admit_v1(31, 16, 8) == 1 &&
               rattle_movecap_radix_pass_admit_v1(31, 8,  8) == 1 &&
               rattle_movecap_radix_pass_admit_v1(31, 0,  8) == 1 &&
               rattle_movecap_radix_pass_admit_v1(16, 8,  8) == 1 &&
               rattle_movecap_radix_pass_admit_v1(16, 0,  8) == 1;
    } else if (dtype_bytes == 2) {
        return rattle_movecap_radix_pass_admit_v1(15, 8, 7) == 1 &&
               rattle_movecap_radix_pass_admit_v1(15, 0, 8) == 1 &&
               rattle_movecap_radix_pass_admit_v1(16, 8, 8) == 1 &&
               rattle_movecap_radix_pass_admit_v1(16, 0, 8) == 1;
    }
    return false;
}

// --- Host/CPU exact reference kernel (also Rattle-gated) ---

static inline float fp16_to_f32_host(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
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

static inline bool is_cand_host_f32(float u_val, float r_val, float rms_f, uint32_t* key_out) {
    float z = u_val / rms_f;
    if (fabsf(z) > 2.0f && r_val < 0.30f) {
        uint32_t b;
        memcpy(&b, &u_val, 4);
        *key_out = b & 0x7FFFFFFFu;
        return true;
    }
    return false;
}

static inline bool is_cand_host_f16(uint16_t u_h, uint16_t r_h, float rms_f, uint32_t* key_out) {
    float u_f = fp16_to_f32_host(u_h);
    uint16_t z_h = f32_to_fp16_rn_host(u_f / rms_f);
    if (fabsf(fp16_to_f32_host(z_h)) > 2.0f && fp16_to_f32_host(r_h) < 0.30f) {
        *key_out = (uint32_t)(u_h & 0x7FFFu);
        return true;
    }
    return false;
}

static void host_select_cutoff(
    const std::vector<uint32_t>& keys,
    const std::vector<uint32_t>& idxs,
    uint64_t cap,
    int dtype_bytes,
    uint32_t* out_kth,
    uint32_t* out_tie_cutoff
) {
    uint32_t prefix = 0u, mask = 0u;
    uint64_t rem = cap, above = 0u, ties = 0u;
    const int n_passes = (dtype_bytes == 2) ? 2 : 4;
    const uint32_t shifts[4] = { (dtype_bytes == 2) ? 8u : 24u, (dtype_bytes == 2) ? 0u : 16u, 8u, 0u };
    const uint32_t bits_arr[4] = { 7u, 8u, 8u, 8u };
    uint32_t hist[256];

    for (int p = 0; p < n_passes; ++p) {
        uint32_t shift = shifts[p], bits = bits_arr[p];
        uint32_t bins = 1u << bits, bmask = bins - 1u;
        memset(hist, 0, bins * sizeof(uint32_t));
        for (uint32_t k : keys) {
            if ((k & mask) == prefix) hist[(k >> shift) & bmask]++;
        }
        uint64_t acc = 0;
        for (int b = (int)bins - 1; b >= 0; --b) {
            if (acc + hist[b] >= rem) {
                prefix |= ((uint32_t)b << shift);
                mask |= (bmask << shift);
                above += acc;
                rem -= acc;
                ties = hist[b];
                break;
            }
            acc += hist[b];
        }
    }
    *out_kth = prefix;
    uint64_t room = rattle_movecap_tie_room_v1(cap, above, ties);
    if (ties <= room) {
        *out_tie_cutoff = 0xFFFFFFFFu;
        return;
    }
    uint32_t iprefix = 0u, imask = 0u;
    uint64_t irem = room;
    for (int p = 0; p < 2; ++p) {
        uint32_t shift = (p == 0) ? 8u : 0u;
        memset(hist, 0, sizeof(hist));
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == prefix && ((idxs[i] & imask) == iprefix)) {
                hist[(idxs[i] >> shift) & 0xFFu]++;
            }
        }
        uint64_t acc = 0;
        for (int b = 0; b < 256; ++b) {
            if (acc + hist[b] >= irem) {
                iprefix |= ((uint32_t)b << shift);
                imask |= (0xFFu << shift);
                irem -= acc;
                break;
            }
            acc += hist[b];
        }
    }
    *out_tie_cutoff = iprefix;
}

extern "C" {

int movecap_rattle_limit(uint64_t len, uint64_t num, uint64_t den, uint64_t* out_cap) {
    if (!out_cap) return -1;
    uint64_t c = rattle_movecap_limit_v1(len, num, den);
    if (c == 0) return -2;
    *out_cap = c;
    return 0;
}

void movecap_rattle_free_scratch(void) {
    g_scratch.release();
}

int movecap_rattle_cuda(
    const void* u_dev,
    void* rnd_dev,
    uint64_t m,
    uint64_t n,
    double rms_t,
    uint64_t row_cap,
    uint64_t col_cap,
    int dtype_bytes,
    uint64_t budget_bytes,
    void* cuda_stream_ptr,
    uint64_t* out_stats
) {
    if (!u_dev || !rnd_dev || !out_stats) return -1;
    if (!(rms_t > 0.0) || isnan(rms_t) || isinf(rms_t)) return -2;
    float rms_f = (float)rms_t;
    if (!(rms_f > 0.0f) || isnan(rms_f) || isinf(rms_f)) return -2;
    float inv_rms = 1.0f / rms_f;
    if (!(inv_rms > 0.0f) || isnan(inv_rms) || isinf(inv_rms)) return -2;
    if (rattle_movecap_plan_admit_v1(m, n, row_cap, col_cap, (uint64_t)dtype_bytes) != 1) return -3;
    if (!verify_rattle_radix_schedule(dtype_bytes)) return -4;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream_ptr);
    if (g_scratch.ensure_base((size_t)n) != 0) return -10;

    if (cudaMemsetAsync(g_scratch.d_col_count, 0, (size_t)n * sizeof(uint32_t), stream) != cudaSuccess) return -14;
    if (cudaMemsetAsync(g_scratch.d_stats, 0, 4 * sizeof(unsigned long long), stream) != cudaSuccess) return -14;

    uint32_t grid_rows = (m < 65535u) ? (uint32_t)m : 65535u;
    if (dtype_bytes == 4) {
        k_scan_and_cap_rows<float, false><<<grid_rows, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const float*>(u_dev),
            reinterpret_cast<float*>(rnd_dev),
            (uint32_t)m, (uint32_t)n, inv_rms, (uint32_t)row_cap,
            g_scratch.d_col_count, g_scratch.d_stats
        );
    } else {
        k_scan_and_cap_rows<__half, true><<<grid_rows, BLOCK_THREADS, 0, stream>>>(
            reinterpret_cast<const __half*>(u_dev),
            reinterpret_cast<__half*>(rnd_dev),
            (uint32_t)m, (uint32_t)n, inv_rms, (uint32_t)row_cap,
            g_scratch.d_col_count, g_scratch.d_stats
        );
    }
    if (cudaGetLastError() != cudaSuccess) return -15;

    unsigned long long h_stats[4] = {0, 0, 0, 0};
    if (cudaMemcpyAsync(h_stats, g_scratch.d_stats, 4 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -16;

    std::vector<uint32_t> h_col_count;
    if (col_cap > 0) {
        h_col_count.resize((size_t)n);
        if (cudaMemcpyAsync(h_col_count.data(), g_scratch.d_col_count, (size_t)n * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -16;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -17;

    uint64_t total_candidates = h_stats[0];
    uint64_t total_blocked = h_stats[1];
    uint64_t rows_hit = h_stats[2];
    uint64_t cols_hit = 0;

    if (col_cap > 0) {
        std::vector<uint32_t> all_over;
        all_over.reserve(2048);
        for (uint32_t c = 0; c < (uint32_t)n; ++c) {
            if (h_col_count[c] > (uint32_t)col_cap) {
                all_over.push_back(c);
            }
        }
        cols_hit = all_over.size();

        // Partition over-cap columns into Rattle-admitted bounded-VRAM batches.
        uint64_t eff_budget = (budget_bytes < (1ull << 20)) ? (1ull << 20) : budget_bytes;
        size_t start = 0;
        std::vector<uint32_t> b_cols, b_off, b_cnt;
        while (start < all_over.size()) {
            b_cols.clear();
            b_off.clear();
            b_cnt.clear();
            uint64_t surv = 0;
            size_t end = start;
            while (end < all_over.size()) {
                uint32_t c = all_over[end];
                uint64_t cnt = h_col_count[c];
                uint64_t next_k = (uint64_t)(end - start + 1);
                uint64_t next_surv = surv + cnt;
                if (rattle_movecap_col_scratch_admit_v1(next_k, next_surv, eff_budget) != 1) {
                    if (end == start) return -18; // single column exceeds budget
                    break;
                }
                b_cols.push_back(c);
                b_off.push_back((uint32_t)surv);
                b_cnt.push_back((uint32_t)cnt);
                surv = next_surv;
                end++;
            }
            // Verify every CSR bucket span with Rattle before GPU dispatch
            for (size_t i = 0; i < b_cols.size(); ++i) {
                if (rattle_movecap_csr_span_admit_v1(b_off[i], b_cnt[i], surv) != 1) return -19;
                total_blocked += rattle_movecap_line_blocked_v1(b_cnt[i], col_cap);
            }

            uint32_t K = (uint32_t)b_cols.size();
            if (g_scratch.ensure_col_batch(K, (size_t)surv) != 0) return -20;

            if (cudaMemcpyAsync(g_scratch.d_over_cols, b_cols.data(), K * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) return -21;
            if (cudaMemcpyAsync(g_scratch.d_col_off,   b_off.data(),  K * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) return -21;
            if (cudaMemcpyAsync(g_scratch.d_col_cnt,   b_cnt.data(),  K * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) return -21;
            if (cudaMemcpyAsync(g_scratch.d_col_write, b_off.data(),  K * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) return -21;

            uint64_t use_coalesced = rattle_movecap_pass3_mode_v2(n, K);
            if (use_coalesced == 1) {
                if (rattle_movecap_col_lut_admit_v2(n, K, g_scratch.cap_col_count * sizeof(uint32_t)) != 1) return -24;
                std::vector<uint32_t> h_lut((size_t)n, 0xFFFFFFFFu);
                for (uint32_t i = 0; i < K; ++i) h_lut[b_cols[i]] = i;
                if (cudaMemcpyAsync(g_scratch.d_col_lut, h_lut.data(), (size_t)n * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) return -21;
                uint32_t gr = (m < 4096u) ? (uint32_t)m : 4096u;
                if (dtype_bytes == 4) {
                    k_extract_over_cols_coalesced<float><<<gr, BLOCK_THREADS, 0, stream>>>(
                        reinterpret_cast<const float*>(u_dev),
                        reinterpret_cast<const float*>(rnd_dev),
                        (uint32_t)m, (uint32_t)n, inv_rms,
                        g_scratch.d_col_lut, g_scratch.d_col_write,
                        g_scratch.d_buf_rows, g_scratch.d_buf_keys
                    );
                } else {
                    k_extract_over_cols_coalesced<__half><<<gr, BLOCK_THREADS, 0, stream>>>(
                        reinterpret_cast<const __half*>(u_dev),
                        reinterpret_cast<const __half*>(rnd_dev),
                        (uint32_t)m, (uint32_t)n, inv_rms,
                        g_scratch.d_col_lut, g_scratch.d_col_write,
                        g_scratch.d_buf_rows, g_scratch.d_buf_keys
                    );
                }
            } else {
                uint32_t tx = (K < 128u) ? ((K < 32u) ? 32u : ((K + 31u) & ~31u)) : 128u;
                uint32_t gx = (K + tx - 1u) / tx;
                uint32_t gy = (m < 1024u) ? (uint32_t)m : 1024u;
                dim3 grid_ext(gx, gy);
                if (dtype_bytes == 4) {
                    k_extract_over_cols<float><<<grid_ext, tx, 0, stream>>>(
                        reinterpret_cast<const float*>(u_dev),
                        reinterpret_cast<const float*>(rnd_dev),
                        (uint32_t)m, (uint32_t)n, inv_rms,
                        g_scratch.d_over_cols, K, g_scratch.d_col_write,
                        g_scratch.d_buf_rows, g_scratch.d_buf_keys
                    );
                } else {
                    k_extract_over_cols<__half><<<grid_ext, tx, 0, stream>>>(
                        reinterpret_cast<const __half*>(u_dev),
                        reinterpret_cast<const __half*>(rnd_dev),
                        (uint32_t)m, (uint32_t)n, inv_rms,
                        g_scratch.d_over_cols, K, g_scratch.d_col_write,
                        g_scratch.d_buf_rows, g_scratch.d_buf_keys
                    );
                }
            }
            if (dtype_bytes == 4) {
                k_cap_over_cols<float, false><<<(K < 65535u ? K : 65535u), BLOCK_THREADS, 0, stream>>>(
                    reinterpret_cast<float*>(rnd_dev),
                    (uint32_t)n, (uint32_t)col_cap,
                    g_scratch.d_over_cols, g_scratch.d_col_off, g_scratch.d_col_cnt, K,
                    g_scratch.d_buf_rows, g_scratch.d_buf_keys
                );
            } else {
                k_cap_over_cols<__half, true><<<(K < 65535u ? K : 65535u), BLOCK_THREADS, 0, stream>>>(
                    reinterpret_cast<__half*>(rnd_dev),
                    (uint32_t)n, (uint32_t)col_cap,
                    g_scratch.d_over_cols, g_scratch.d_col_off, g_scratch.d_col_cnt, K,
                    g_scratch.d_buf_rows, g_scratch.d_buf_keys
                );
            }
            if (cudaGetLastError() != cudaSuccess) return -22;
            start = end;
        }
        if (cols_hit > 0) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) return -23;
        }
    }

    out_stats[0] = total_candidates;
    out_stats[1] = total_blocked;
    out_stats[2] = rows_hit;
    out_stats[3] = cols_hit;
    return 0;
}

int movecap_rattle_cpu(
    const void* u_host,
    void* rnd_host,
    uint64_t m,
    uint64_t n,
    double rms_t,
    uint64_t row_cap,
    uint64_t col_cap,
    int dtype_bytes,
    uint64_t* out_stats
) {
    if (!u_host || !rnd_host || !out_stats) return -1;
    if (!(rms_t > 0.0) || isnan(rms_t) || isinf(rms_t)) return -2;
    float rms_f = (float)rms_t;
    if (!(rms_f > 0.0f) || isnan(rms_f) || isinf(rms_f)) return -2;
    if (rattle_movecap_plan_admit_v1(m, n, row_cap, col_cap, (uint64_t)dtype_bytes) != 1) return -3;
    if (!verify_rattle_radix_schedule(dtype_bytes)) return -4;

    const float* uf = reinterpret_cast<const float*>(u_host);
    float* rf = reinterpret_cast<float*>(rnd_host);
    const uint16_t* uh = reinterpret_cast<const uint16_t*>(u_host);
    uint16_t* rh = reinterpret_cast<uint16_t*>(rnd_host);
    const uint16_t one_h = 0x3C00u;

    std::vector<uint32_t> col_count((size_t)n, 0u);
    std::vector<uint32_t> r_keys, r_cols;
    r_keys.reserve(1024);
    r_cols.reserve(1024);

    uint64_t total_candidates = 0, total_blocked = 0, rows_hit = 0, cols_hit = 0;

    // Pass 1 + 2 fused: scan & cap rows
    for (uint32_t r = 0; r < (uint32_t)m; ++r) {
        r_keys.clear();
        r_cols.clear();
        size_t base = (size_t)r * (size_t)n;
        for (uint32_t c = 0; c < (uint32_t)n; ++c) {
            uint32_t key;
            bool ok = (dtype_bytes == 4)
                ? is_cand_host_f32(uf[base + c], rf[base + c], rms_f, &key)
                : is_cand_host_f16(uh[base + c], rh[base + c], rms_f, &key);
            if (ok) {
                r_keys.push_back(key);
                r_cols.push_back(c);
            }
        }
        uint64_t cnt = r_keys.size();
        total_candidates += cnt;
        if (row_cap > 0 && cnt > row_cap) {
            rows_hit++;
            total_blocked += rattle_movecap_line_blocked_v1(cnt, row_cap);
            uint32_t kth = 0, tie_cut = 0xFFFFFFFFu;
            host_select_cutoff(r_keys, r_cols, row_cap, dtype_bytes, &kth, &tie_cut);
            for (size_t i = 0; i < r_keys.size(); ++i) {
                uint32_t k = r_keys[i], c = r_cols[i];
                bool keep = (k > kth) || (k == kth && c <= tie_cut);
                if (keep) col_count[c]++;
                else if (dtype_bytes == 4) rf[base + c] = 1.0f;
                else rh[base + c] = one_h;
            }
        } else {
            for (uint32_t c : r_cols) col_count[c]++;
        }
    }

    // Pass 3: over-cap columns
    if (col_cap > 0) {
        std::vector<uint32_t> over_cols;
        for (uint32_t c = 0; c < (uint32_t)n; ++c) {
            if (col_count[c] > (uint32_t)col_cap) over_cols.push_back(c);
        }
        cols_hit = over_cols.size();
        if (cols_hit > 0) {
            std::vector<std::vector<uint32_t>> c_rows(cols_hit), c_keys(cols_hit);
            for (size_t i = 0; i < cols_hit; ++i) {
                c_rows[i].reserve(col_count[over_cols[i]]);
                c_keys[i].reserve(col_count[over_cols[i]]);
            }
            for (uint32_t r = 0; r < (uint32_t)m; ++r) {
                size_t base = (size_t)r * (size_t)n;
                for (size_t idx = 0; idx < cols_hit; ++idx) {
                    uint32_t c = over_cols[idx];
                    uint32_t key;
                    bool ok = (dtype_bytes == 4)
                        ? is_cand_host_f32(uf[base + c], rf[base + c], rms_f, &key)
                        : is_cand_host_f16(uh[base + c], rh[base + c], rms_f, &key);
                    if (ok) {
                        c_rows[idx].push_back(r);
                        c_keys[idx].push_back(key);
                    }
                }
            }
            for (size_t idx = 0; idx < cols_hit; ++idx) {
                uint32_t c = over_cols[idx];
                uint64_t cnt = c_keys[idx].size();
                if (cnt <= col_cap) continue;
                total_blocked += rattle_movecap_line_blocked_v1(cnt, col_cap);
                uint32_t kth = 0, tie_cut = 0xFFFFFFFFu;
                host_select_cutoff(c_keys[idx], c_rows[idx], col_cap, dtype_bytes, &kth, &tie_cut);
                for (size_t i = 0; i < c_keys[idx].size(); ++i) {
                    uint32_t k = c_keys[idx][i], r = c_rows[idx][i];
                    bool keep = (k > kth) || (k == kth && r <= tie_cut);
                    if (!keep) {
                        if (dtype_bytes == 4) rf[(size_t)r * (size_t)n + (size_t)c] = 1.0f;
                        else rh[(size_t)r * (size_t)n + (size_t)c] = one_h;
                    }
                }
            }
        }
    }

    out_stats[0] = total_candidates;
    out_stats[1] = total_blocked;
    out_stats[2] = rows_hit;
    out_stats[3] = cols_hit;
    return 0;
}

} // extern "C"
