#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kWarps = kThreads / kWarpSize;

__device__ __forceinline__ float rand_uniform_01(uint64_t seed, uint64_t idx) {
    uint64_t z = seed + idx * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

template <typename T>
__device__ __forceinline__ float load_as_f32(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_as_f32<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_as_f32<__nv_bfloat16>(const __nv_bfloat16* ptr, int64_t idx) {
    return __bfloat162float(ptr[idx]);
}

template <>
__device__ __forceinline__ float load_as_f32<__half>(const __half* ptr, int64_t idx) {
    return __half2float(ptr[idx]);
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float s_max[kWarps];
    int tid = threadIdx.x;
    int lane = tid & (kWarpSize - 1);
    int wid = tid >> 5;

    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    if (lane == 0) {
        s_max[wid] = val;
    }
    __syncthreads();

    float out = (tid < kWarps) ? s_max[tid] : 0.0f;
    if (wid == 0) {
        for (int offset = kWarps >> 1; offset > 0; offset >>= 1) {
            out = fmaxf(out, __shfl_down_sync(0xffffffffu, out, offset));
        }
        if (tid == 0) {
            s_max[0] = out;
        }
    }
    __syncthreads();
    float total = s_max[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ int64_t block_reduce_sum_i64(int64_t val) {
    __shared__ int64_t s_sum[kWarps];
    int tid = threadIdx.x;
    int lane = tid & (kWarpSize - 1);
    int wid = tid >> 5;

    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) {
        s_sum[wid] = val;
    }
    __syncthreads();

    int64_t out = (tid < kWarps) ? s_sum[tid] : 0;
    if (wid == 0) {
        for (int offset = kWarps >> 1; offset > 0; offset >>= 1) {
            out += __shfl_down_sync(0xffffffffu, out, offset);
        }
        if (tid == 0) {
            s_sum[0] = out;
        }
    }
    __syncthreads();
    int64_t total = s_sum[0];
    __syncthreads();
    return total;
}

template <typename SrcT, int ModeId>
__global__ void quantize_rows_kernel(
    const SrcT* __restrict__ src,
    uint8_t* __restrict__ q_out,
    float* __restrict__ row_scale,
    int64_t rows,
    int64_t cols,
    bool stochastic,
    uint64_t seed
) {
    int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    int tid = threadIdx.x;
    int64_t base = r * cols;

    float local_max = 0.0f;
    for (int64_t c = tid; c < cols; c += kThreads) {
        float v = load_as_f32<SrcT>(src, base + c);
        if (!isfinite(v)) v = 0.0f;
        local_max = fmaxf(local_max, fabsf(v));
    }
    float row_amax = block_reduce_max(local_max);

    constexpr float kMaxVal = (ModeId == 0) ? 448.0f : 127.0f;
    float sc = fmaxf(row_amax / kMaxVal, 1e-8f);
    if (tid == 0) {
        row_scale[r] = sc;
    }

    for (int64_t c = tid; c < cols; c += kThreads) {
        int64_t idx = base + c;
        float v = load_as_f32<SrcT>(src, idx);
        if (!isfinite(v)) v = 0.0f;
        if (v == 0.0f) {
            q_out[idx] = 0;
            continue;
        }
        float s = fminf(kMaxVal, fmaxf(-kMaxVal, v / sc));
        if constexpr (ModeId == 0) {
            if (stochastic) {
                float abs_s = fmaxf(fabsf(s), 0.015625f);  // 2^-6
                float exp_f = floorf(log2f(abs_s));
                float ulp = fmaxf(ldexpf(1.0f, static_cast<int>(exp_f) - 3), 0.001953125f);  // 2^-9
                float u = rand_uniform_01(seed, static_cast<uint64_t>(idx));
                s = fminf(448.0f, fmaxf(-448.0f, s + (u - 0.5f) * ulp));
            }
            __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3);
            q_out[idx] = static_cast<uint8_t>(q);
        } else {
            if (stochastic) {
                float u = rand_uniform_01(seed, static_cast<uint64_t>(idx));
                s = fminf(127.0f, fmaxf(-127.0f, s + (u - 0.5f)));
            }
            int q_i = static_cast<int>(nearbyintf(s));
            if (q_i > 127) q_i = 127;
            if (q_i < -127) q_i = -127;
            q_out[idx] = static_cast<uint8_t>(static_cast<int8_t>(q_i));
        }
    }
}

template <int ModeId>
__global__ void shy_prune_rows_kernel(
    uint8_t* __restrict__ q_data,
    float* __restrict__ row_scale,
    int64_t rows,
    int64_t cols,
    float downscale,
    float eps,
    bool zero_diag,
    unsigned long long* __restrict__ pruned_counter
) {
    int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    int tid = threadIdx.x;

    __shared__ float s_scale;
    if (tid == 0) {
        float sc = fmaxf(row_scale[r] * downscale, 1e-8f);
        row_scale[r] = sc;
        s_scale = sc;
    }
    __syncthreads();
    float sc = s_scale;

    int64_t base = r * cols;
    int64_t local_pruned = 0;

    for (int64_t c = tid; c < cols; c += kThreads) {
        int64_t idx = base + c;
        uint8_t raw = q_data[idx];
        if constexpr (ModeId == 0) {
            if ((raw & 0x7Fu) == 0) continue;
            __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3);
            float val = __half2float(*reinterpret_cast<__half*>(&hr));
            bool is_diag = zero_diag && (r == c);
            if (is_diag || fabsf(val * sc) < eps) {
                q_data[idx] = 0;
                local_pruned += 1;
            }
        } else {
            int8_t sraw = static_cast<int8_t>(raw);
            if (sraw == 0) continue;
            float val = static_cast<float>(sraw);
            bool is_diag = zero_diag && (r == c);
            if (is_diag || fabsf(val * sc) < eps) {
                q_data[idx] = 0;
                local_pruned += 1;
            }
        }
    }

    int64_t blk_pruned = block_reduce_sum_i64(local_pruned);
    if (tid == 0 && blk_pruned > 0) {
        atomicAdd(pruned_counter, static_cast<unsigned long long>(blk_pruned));
    }
}

template <int ModeId>
__global__ void three_factor_sparse_update_kernel(
    uint8_t* __restrict__ q_data,
    const float* __restrict__ row_scale,
    const int32_t* __restrict__ row_idx,
    const int32_t* __restrict__ col_idx,
    const float* __restrict__ elig,
    const float* __restrict__ post_act,
    const uint8_t* __restrict__ inh_mask,
    int64_t rows,
    int64_t cols,
    int64_t n_entries,
    float mod_lr,
    float oja_lambda,
    float clamp_max,
    bool zero_diag,
    uint64_t seed
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n_entries) return;
    int64_t r = static_cast<int64_t>(row_idx[k]);
    int64_t c = static_cast<int64_t>(col_idx[k]);
    if (r < 0 || r >= rows || c < 0 || c >= cols) return;

    int64_t idx = r * cols + c;
    if (zero_diag && r == c) {
        q_data[idx] = 0;
        return;
    }

    float sc = fmaxf(row_scale[r], 1e-8f);
    float w_old = 0.0f;
    uint8_t raw = q_data[idx];
    if constexpr (ModeId == 0) {
        if ((raw & 0x7Fu) != 0) {
            __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3);
            w_old = __half2float(*reinterpret_cast<__half*>(&hr)) * sc;
        }
    } else {
        w_old = static_cast<float>(static_cast<int8_t>(raw)) * sc;
    }

    float r_i = (post_act != nullptr) ? post_act[r] : 0.0f;
    float dw = mod_lr * elig[k] - oja_lambda * (r_i * r_i) * w_old;
    float w_new = w_old + dw;
    if (inh_mask != nullptr) {
        w_new = (inh_mask[c] != 0) ? fminf(0.0f, w_new) : fmaxf(0.0f, w_new);
    }
    w_new = fminf(clamp_max, fmaxf(-clamp_max, w_new));

    if (w_new == 0.0f) {
        q_data[idx] = 0;
        return;
    }

    constexpr float kMaxVal = (ModeId == 0) ? 448.0f : 127.0f;
    float s = fminf(kMaxVal, fmaxf(-kMaxVal, w_new / sc));
    float u = rand_uniform_01(seed, static_cast<uint64_t>(idx) ^ static_cast<uint64_t>(k));
    if constexpr (ModeId == 0) {
        float abs_s = fmaxf(fabsf(s), 0.015625f);
        float exp_f = floorf(log2f(abs_s));
        float ulp = fmaxf(ldexpf(1.0f, static_cast<int>(exp_f) - 3), 0.001953125f);
        s = fminf(448.0f, fmaxf(-448.0f, s + (u - 0.5f) * ulp));
        __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3);
        q_data[idx] = static_cast<uint8_t>(q);
    } else {
        s = fminf(127.0f, fmaxf(-127.0f, s + (u - 0.5f)));
        int q_i = static_cast<int>(nearbyintf(s));
        if (q_i > 127) q_i = 127;
        if (q_i < -127) q_i = -127;
        q_data[idx] = static_cast<uint8_t>(static_cast<int8_t>(q_i));
    }
}

constexpr int kActiveTile = 512;

template <int ModeId, bool UseDale>
__global__ void event_driven_synapse_propagate_kernel(
    const uint8_t* __restrict__ q_data,
    const float* __restrict__ row_scale,
    const int32_t* __restrict__ active_idx,
    const float* __restrict__ active_val,
    const uint8_t* __restrict__ inh_mask,
    float* __restrict__ out,
    int64_t rows,
    int64_t cols,
    int64_t k_active
) {
    __shared__ int32_t s_idx[kActiveTile];
    __shared__ float s_val[kActiveTile];
    __shared__ float s_sign[kActiveTile];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int64_t r = static_cast<int64_t>(blockIdx.x) * kWarps + warp_id;

    float acc = 0.0f;
    int64_t row_base = (r < rows) ? (r * cols) : 0;

    for (int64_t t0 = 0; t0 < k_active; t0 += kActiveTile) {
        int tile_n = static_cast<int>(min(static_cast<int64_t>(kActiveTile), k_active - t0));
        for (int i = tid; i < tile_n; i += kThreads) {
            int32_t c = active_idx[t0 + i];
            s_idx[i] = c;
            s_val[i] = active_val[t0 + i];
            if constexpr (UseDale) {
                s_sign[i] = (inh_mask[c] != 0) ? -1.0f : 1.0f;
            }
        }
        __syncthreads();

        if (r < rows) {
            for (int i = lane; i < tile_n; i += kWarpSize) {
                int32_t c = s_idx[i];
                uint8_t raw = q_data[row_base + static_cast<int64_t>(c)];
                float w = 0.0f;
                if constexpr (ModeId == 0) {
                    if ((raw & 0x7Fu) != 0) {
                        __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3);
                        w = __half2float(*reinterpret_cast<__half*>(&hr));
                    }
                } else {
                    w = static_cast<float>(static_cast<int8_t>(raw));
                }
                if constexpr (UseDale) {
                    w = fabsf(w) * s_sign[i];
                }
                acc += w * s_val[i];
            }
        }
        __syncthreads();
    }

    if (r < rows) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) {
            out[r] = acc * row_scale[r];
        }
    }
}

// Blackwell NVFP4 (E2M1) magnitude grid: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, block_size = 16
__device__ __forceinline__ float nvfp4_decode_nibble(int32_t nib) {
    constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float mag = kLut[nib & 7];
    return (nib & 8) ? -mag : mag;
}

__device__ __forceinline__ uint32_t nvfp4_encode_sr(float val, bool stochastic, uint64_t seed, uint64_t idx) {
    if (val == 0.0f) return 0u;
    uint32_t sign = (val < 0.0f) ? 8u : 0u;
    float a = fminf(6.0f, fabsf(val));
    constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    int lo = 0;
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        if (a >= kLut[i]) lo = i;
    }
    int hi = (lo < 7) ? (lo + 1) : 7;
    int pick = lo;
    if (hi > lo) {
        float frac = (a - kLut[lo]) / (kLut[hi] - kLut[lo]);
        if (stochastic) {
            float u = rand_uniform_01(seed, idx);
            pick = (u < frac) ? hi : lo;
        } else {
            pick = (frac >= 0.5f) ? hi : lo;
        }
    }
    return (pick == 0) ? 0u : (sign | static_cast<uint32_t>(pick));
}

__global__ void quantize_int4_block_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ q_packed,
    __half* __restrict__ block_scale,
    int64_t rows,
    int64_t cols,
    int64_t n_blocks_per_row,
    bool stochastic,
    uint64_t seed
) {
    // Half-warp (16 lanes) per 16-element NVFP4 E2M1 block
    int lane = threadIdx.x & 31;
    int half_id = lane >> 4;
    int hlane = lane & 15;
    int64_t blk_global = (static_cast<int64_t>(blockIdx.x) * kWarps + (threadIdx.x >> 5)) * 2 + half_id;
    int64_t total_blocks = rows * n_blocks_per_row;
    if (blk_global >= total_blocks) return;

    int64_t r = blk_global / n_blocks_per_row;
    int64_t b = blk_global % n_blocks_per_row;
    int64_t c = b * 16 + hlane;

    float v = (c < cols) ? src[r * cols + c] : 0.0f;
    if (!isfinite(v)) v = 0.0f;
    float amax = fabsf(v);
    for (int offset = 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }

    float sc = fmaxf(amax / 6.0f, 1e-6f);
    if (hlane == 0) {
        block_scale[blk_global] = __float2half(sc);
    }

    uint32_t nib = 0u;
    if (c < cols && v != 0.0f) {
        nib = nvfp4_encode_sr(v / sc, stochastic, seed, static_cast<uint64_t>(r * cols + c));
    }
    uint32_t partner = __shfl_down_sync(0xffffffffu, nib, 1);
    if ((hlane & 1) == 0) {
        int64_t packed_col = b * 8 + (hlane >> 1);
        int64_t packed_stride = n_blocks_per_row * 8;
        q_packed[r * packed_stride + packed_col] = static_cast<uint8_t>(nib | (partner << 4));
    }
}

template <bool UseDale>
__global__ void event_driven_int4_propagate_kernel(
    const uint8_t* __restrict__ q_packed,
    const __half* __restrict__ block_scale,
    const int32_t* __restrict__ active_idx,
    const float* __restrict__ active_val,
    const uint8_t* __restrict__ inh_mask,
    float* __restrict__ out,
    int64_t rows,
    int64_t n_blocks_per_row,
    int64_t k_active
) {
    __shared__ int32_t s_idx[kActiveTile];
    __shared__ float s_val[kActiveTile];
    __shared__ float s_sign[kActiveTile];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int64_t r = static_cast<int64_t>(blockIdx.x) * kWarps + warp_id;

    float acc = 0.0f;
    int64_t packed_stride = n_blocks_per_row * 8;
    int64_t row_pack_base = (r < rows) ? (r * packed_stride) : 0;
    int64_t row_sc_base = (r < rows) ? (r * n_blocks_per_row) : 0;

    for (int64_t t0 = 0; t0 < k_active; t0 += kActiveTile) {
        int tile_n = static_cast<int>(min(static_cast<int64_t>(kActiveTile), k_active - t0));
        for (int i = tid; i < tile_n; i += kThreads) {
            int32_t c = active_idx[t0 + i];
            s_idx[i] = c;
            s_val[i] = active_val[t0 + i];
            if constexpr (UseDale) {
                s_sign[i] = (inh_mask[c] != 0) ? -1.0f : 1.0f;
            }
        }
        __syncthreads();

        if (r < rows) {
            for (int i = lane; i < tile_n; i += kWarpSize) {
                int32_t c = s_idx[i];
                int32_t b = c >> 4;
                uint8_t byte_val = q_packed[row_pack_base + (c >> 1)];
                int32_t nib = ((c & 1) == 0) ? (byte_val & 0x0F) : ((byte_val >> 4) & 0x0F);
                float sc = __half2float(block_scale[row_sc_base + b]);
                float w = nvfp4_decode_nibble(nib) * sc;
                if constexpr (UseDale) {
                    w = fabsf(w) * s_sign[i];
                }
                acc += w * s_val[i];
            }
        }
        __syncthreads();
    }

    if (r < rows) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) {
            out[r] = acc;
        }
    }
}

}  // namespace

void launch_quantize_rows_cuda(
    const void* src,
    int src_dtype_id,
    void* q_out,
    float* row_scale,
    int64_t rows,
    int64_t cols,
    int mode_id,
    bool stochastic,
    uint64_t seed,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) return;
    dim3 grid(static_cast<unsigned int>(rows));
    dim3 block(kThreads);
    uint8_t* q_ptr = reinterpret_cast<uint8_t*>(q_out);

    if (src_dtype_id == 0) {
        const float* s_ptr = reinterpret_cast<const float*>(src);
        if (mode_id == 0) {
            quantize_rows_kernel<float, 0><<<grid, block, 0, stream>>>(s_ptr, q_ptr, row_scale, rows, cols, stochastic, seed);
        } else {
            quantize_rows_kernel<float, 1><<<grid, block, 0, stream>>>(s_ptr, q_ptr, row_scale, rows, cols, stochastic, seed);
        }
    } else if (src_dtype_id == 1) {
        const __nv_bfloat16* s_ptr = reinterpret_cast<const __nv_bfloat16*>(src);
        if (mode_id == 0) {
            quantize_rows_kernel<__nv_bfloat16, 0><<<grid, block, 0, stream>>>(s_ptr, q_ptr, row_scale, rows, cols, stochastic, seed);
        } else {
            quantize_rows_kernel<__nv_bfloat16, 1><<<grid, block, 0, stream>>>(s_ptr, q_ptr, row_scale, rows, cols, stochastic, seed);
        }
    } else {
        const __half* s_ptr = reinterpret_cast<const __half*>(src);
        if (mode_id == 0) {
            quantize_rows_kernel<__half, 0><<<grid, block, 0, stream>>>(s_ptr, q_ptr, row_scale, rows, cols, stochastic, seed);
        } else {
            quantize_rows_kernel<__half, 1><<<grid, block, 0, stream>>>(s_ptr, q_ptr, row_scale, rows, cols, stochastic, seed);
        }
    }
}

void launch_shy_prune_rows_cuda(
    void* q_data,
    float* row_scale,
    int64_t rows,
    int64_t cols,
    int mode_id,
    float downscale,
    float eps,
    bool zero_diag,
    unsigned long long* pruned_counter,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) return;
    dim3 grid(static_cast<unsigned int>(rows));
    dim3 block(kThreads);
    uint8_t* q_ptr = reinterpret_cast<uint8_t*>(q_data);
    if (mode_id == 0) {
        shy_prune_rows_kernel<0><<<grid, block, 0, stream>>>(
            q_ptr, row_scale, rows, cols, downscale, eps, zero_diag, pruned_counter
        );
    } else {
        shy_prune_rows_kernel<1><<<grid, block, 0, stream>>>(
            q_ptr, row_scale, rows, cols, downscale, eps, zero_diag, pruned_counter
        );
    }
}

void launch_three_factor_sparse_update_cuda(
    void* q_data,
    const float* row_scale,
    const int32_t* row_idx,
    const int32_t* col_idx,
    const float* elig,
    const float* post_act,
    const uint8_t* inh_mask,
    int64_t rows,
    int64_t cols,
    int64_t n_entries,
    int mode_id,
    float mod_lr,
    float oja_lambda,
    float clamp_max,
    bool zero_diag,
    uint64_t seed,
    cudaStream_t stream
) {
    if (n_entries <= 0 || rows <= 0 || cols <= 0) return;
    dim3 block(kThreads);
    dim3 grid(static_cast<unsigned int>((n_entries + kThreads - 1) / kThreads));
    uint8_t* q_ptr = reinterpret_cast<uint8_t*>(q_data);
    if (mode_id == 0) {
        three_factor_sparse_update_kernel<0><<<grid, block, 0, stream>>>(
            q_ptr, row_scale, row_idx, col_idx, elig, post_act, inh_mask,
            rows, cols, n_entries, mod_lr, oja_lambda, clamp_max, zero_diag, seed
        );
    } else {
        three_factor_sparse_update_kernel<1><<<grid, block, 0, stream>>>(
            q_ptr, row_scale, row_idx, col_idx, elig, post_act, inh_mask,
            rows, cols, n_entries, mod_lr, oja_lambda, clamp_max, zero_diag, seed
        );
    }
}

void launch_event_driven_synapse_propagate_cuda(
    const void* q_data,
    const float* row_scale,
    const int32_t* active_idx,
    const float* active_val,
    const uint8_t* inh_mask,
    float* out,
    int64_t rows,
    int64_t cols,
    int64_t k_active,
    int mode_id,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    if (k_active <= 0) {
        cudaMemsetAsync(out, 0, static_cast<size_t>(rows) * sizeof(float), stream);
        return;
    }
    dim3 block(kThreads);
    dim3 grid(static_cast<unsigned int>((rows + kWarps - 1) / kWarps));
    const uint8_t* q_ptr = reinterpret_cast<const uint8_t*>(q_data);
    bool use_dale = (inh_mask != nullptr);
    if (mode_id == 0) {
        if (use_dale) {
            event_driven_synapse_propagate_kernel<0, true><<<grid, block, 0, stream>>>(
                q_ptr, row_scale, active_idx, active_val, inh_mask, out, rows, cols, k_active
            );
        } else {
            event_driven_synapse_propagate_kernel<0, false><<<grid, block, 0, stream>>>(
                q_ptr, row_scale, active_idx, active_val, nullptr, out, rows, cols, k_active
            );
        }
    } else {
        if (use_dale) {
            event_driven_synapse_propagate_kernel<1, true><<<grid, block, 0, stream>>>(
                q_ptr, row_scale, active_idx, active_val, inh_mask, out, rows, cols, k_active
            );
        } else {
            event_driven_synapse_propagate_kernel<1, false><<<grid, block, 0, stream>>>(
                q_ptr, row_scale, active_idx, active_val, nullptr, out, rows, cols, k_active
            );
        }
    }
}

void launch_quantize_int4_block_cuda(
    const float* src,
    uint8_t* q_packed,
    void* block_scale,
    int64_t rows,
    int64_t cols,
    int64_t n_blocks_per_row,
    bool stochastic,
    uint64_t seed,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0 || n_blocks_per_row <= 0) return;
    int64_t total_blocks = rows * n_blocks_per_row;
    dim3 block(kThreads);
    dim3 grid(static_cast<unsigned int>((total_blocks + (kWarps * 2) - 1) / (kWarps * 2)));
    quantize_int4_block_kernel<<<grid, block, 0, stream>>>(
        src, q_packed, reinterpret_cast<__half*>(block_scale),
        rows, cols, n_blocks_per_row, stochastic, seed
    );
}

void launch_event_driven_int4_propagate_cuda(
    const uint8_t* q_packed,
    const void* block_scale,
    const int32_t* active_idx,
    const float* active_val,
    const uint8_t* inh_mask,
    float* out,
    int64_t rows,
    int64_t n_blocks_per_row,
    int64_t k_active,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    if (k_active <= 0) {
        cudaMemsetAsync(out, 0, static_cast<size_t>(rows) * sizeof(float), stream);
        return;
    }
    dim3 block(kThreads);
    dim3 grid(static_cast<unsigned int>((rows + kWarps - 1) / kWarps));
    const __half* sc_ptr = reinterpret_cast<const __half*>(block_scale);
    if (inh_mask != nullptr) {
        event_driven_int4_propagate_kernel<true><<<grid, block, 0, stream>>>(
            q_packed, sc_ptr, active_idx, active_val, inh_mask, out, rows, n_blocks_per_row, k_active
        );
    } else {
        event_driven_int4_propagate_kernel<false><<<grid, block, 0, stream>>>(
            q_packed, sc_ptr, active_idx, active_val, nullptr, out, rows, n_blocks_per_row, k_active
        );
    }
}
