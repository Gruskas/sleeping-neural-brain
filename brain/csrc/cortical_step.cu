#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kCorticalThreads = 256;
__device__ __constant__ float kNvfp4Table[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float rand_u01_cort(uint64_t seed, uint64_t idx) {
    uint64_t z = seed + idx * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint8_t encode_nvfp4_val(float val, float inv_scale, bool stochastic, uint64_t seed, uint64_t idx) {
    float scaled = val * inv_scale;
    uint8_t sign = (scaled < 0.0f) ? 8 : 0;
    float a = fabsf(scaled);
    if (a >= 6.0f) return sign | 7;
    if (a <= 0.0f) return sign;
    // Locate interval [lo, hi] in {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    int lo = 0;
    if (a >= 4.0f) lo = 6;
    else if (a >= 3.0f) lo = 5;
    else if (a >= 2.0f) lo = 4;
    else if (a >= 1.5f) lo = 3;
    else if (a >= 1.0f) lo = 2;
    else if (a >= 0.5f) lo = 1;
    else lo = 0;
    int hi = lo + 1;
    float v_lo = kNvfp4Table[lo];
    float v_hi = kNvfp4Table[hi];
    float frac = (a - v_lo) / (v_hi - v_lo);
    int code = lo;
    if (stochastic) {
        if (rand_u01_cort(seed, idx) < frac) code = hi;
    } else {
        if (frac >= 0.5f) code = hi;
    }
    return static_cast<uint8_t>(sign | (code & 7));
}

// ── 1. Fused AdLIF + Dale Recurrence + Homeostasis + Tsodyks-Markram STP ──
// Numerically 100% equivalent to CorticalMicrocircuit.forward() in a SINGLE CUDA kernel!
__global__ void adlif_stp_step_kernel(
    const float* __restrict__ basal,
    const float* __restrict__ apical,
    const float* __restrict__ inh_current,   // nullable
    const float* __restrict__ outgoing_weight,
    const float* __restrict__ prev_release,  // read-only copy of release(t-1) for exact roll(1)+roll(2)
    float* __restrict__ voltage,
    float* __restrict__ adaptation,
    float* __restrict__ threshold,
    float* __restrict__ refractory,
    float* __restrict__ rate,
    float* __restrict__ resources,
    float* __restrict__ utilization,
    float* __restrict__ out_release,
    int64_t size,
    float dt_over_tau,
    float v_rest,
    float apical_beta,
    float target_rate,
    float stp_u0,
    float gain
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size) return;

    int64_t i1 = (i == 0) ? (size - 1) : (i - 1);
    int64_t i2 = (i < 2) ? (i - 2 + size) : (i - 2);
    float rec = prev_release[i1] * outgoing_weight[i1] + prev_release[i2] * outgoing_weight[i2];

    float ap_sig = 1.0f / (1.0f + expf(-apical[i]));
    float cur = gain * basal[i] * (1.0f + apical_beta * ap_sig) + rec;
    if (inh_current != nullptr) {
        cur -= inh_current[i];
    }

    float v = voltage[i];
    float a = adaptation[i];
    float thr = threshold[i];
    float ref = refractory[i];

    v += dt_over_tau * (-(v - v_rest) + cur - a);
    bool avail = (ref == 0.0f);
    bool spk = avail && (v >= thr);
    float spk_f = spk ? 1.0f : 0.0f;

    if (spk || !avail) {
        v = v_rest;
    }
    ref = ref - 1.0f;
    if (ref < 0.0f) ref = 0.0f;
    if (spk) ref = 2.0f;

    a = a * 0.98f + 0.08f * spk_f;

    float r = rate[i];
    r = r + 0.01f * (spk_f - r);
    thr = thr + 0.04f * (r - target_rate);
    if (thr < 0.03f) thr = 0.03f;
    if (thr > 4.0f) thr = 4.0f;

    // Tsodyks-Markram STP
    float u = utilization[i];
    u = u + 0.02f * (stp_u0 - u);
    u = u + stp_u0 * spk_f * (1.0f - u);

    float res = resources[i];
    res = res + 0.01f * (1.0f - res);

    float rel = spk_f * u * res;
    res = res - rel;
    if (res < 0.0f) res = 0.0f;

    voltage[i] = v;
    adaptation[i] = a;
    threshold[i] = thr;
    refractory[i] = ref;
    rate[i] = r;
    utilization[i] = u;
    resources[i] = res;
    out_release[i] = rel;
}

// ── 2. Fused SparseEligibilityTracePool Decay ──────────────────────────────
__global__ void elig_pool_decay_kernel(
    float* __restrict__ traces,
    float* __restrict__ tags,
    int64_t n,
    float trace_gamma,
    float tag_gamma
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    traces[i] *= trace_gamma;
    tags[i] *= tag_gamma;
}

// ── 3. Fused SWBSR + NVFP4 Block-Sparse Matvec (with optional Dale's Law) ──
// Tile storage: q_packed [n_rb, k_per_row, B, B/2] uint8, block_scale [n_rb, k_per_row, B] fp16
// (where B = 16 -> 1 scale per 16-weight tile row = exact NVFP4 block_size=16!)
__global__ void swbsr_nvfp4_matvec_kernel(
    const int32_t* __restrict__ col_blocks,   // [n_rb, k_per_row]
    const uint8_t* __restrict__ q_packed,     // [n_rb, k_per_row, 16, 8]
    const __half* __restrict__ block_scale,   // [n_rb, k_per_row, 16]
    const float* __restrict__ x,              // [cols]
    const uint8_t* __restrict__ inh_mask,     // [cols] nullable
    float* __restrict__ out,                  // [rows]
    int64_t rows,
    int64_t cols,
    int64_t n_rb,
    int64_t k_per_row
) {
    int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rows) return;

    int64_t rb = r >> 4;
    int64_t ri = r & 15;
    if (rb >= n_rb) return;

    const int32_t* cb_row = col_blocks + rb * k_per_row;
    const bool use_dale = (inh_mask != nullptr);
    float acc = 0.0f;

    for (int64_t kb = 0; kb < k_per_row; ++kb) {
        int64_t col_base = static_cast<int64_t>(cb_row[kb]) << 4;
        int64_t tile_row_idx = (rb * k_per_row + kb) * 16 + ri;
        float sc = __half2float(block_scale[tile_row_idx]);
        if (sc == 0.0f) continue;

        const uint8_t* p = q_packed + tile_row_idx * 8;
        float tile_dot = 0.0f;

        #pragma unroll
        for (int b_idx = 0; b_idx < 8; ++b_idx) {
            uint8_t packed = p[b_idx];
            int c0 = static_cast<int>(col_base) + (b_idx << 1);
            int c1 = c0 + 1;

            if (c0 < cols) {
                float x0 = x[c0];
                if (x0 != 0.0f) {
                    float w0 = kNvfp4Table[packed & 0x0F];
                    if (use_dale) {
                        w0 = fabsf(w0);
                        if (inh_mask[c0]) x0 = -x0;
                    }
                    tile_dot += w0 * x0;
                }
            }
            if (c1 < cols) {
                float x1 = x[c1];
                if (x1 != 0.0f) {
                    float w1 = kNvfp4Table[(packed >> 4) & 0x0F];
                    if (use_dale) {
                        w1 = fabsf(w1);
                        if (inh_mask[c1]) x1 = -x1;
                    }
                    tile_dot += w1 * x1;
                }
            }
        }
        acc += tile_dot * sc;
    }
    out[r] = acc;
}

// ── 4. Fused SWBSR + NVFP4 Local Oja-Hebb / Predictive Update (Stochastic Rounding) ──
// mode == 0: Oja-Hebb  dW = lr * y_r * (x_c - oja_decay * y_r * w)
// mode == 1: Predictive dW = lr * y_r * x_c  (where y_r = err[r], x_c = src[c])
__global__ void swbsr_nvfp4_local_update_kernel(
    const int32_t* __restrict__ col_blocks,   // [n_rb, k_per_row]
    uint8_t* __restrict__ q_packed,           // [n_rb, k_per_row, 16, 8]
    __half* __restrict__ block_scale,         // [n_rb, k_per_row, 16]
    const float* __restrict__ y,              // [rows]
    const float* __restrict__ x,              // [cols]
    const uint8_t* __restrict__ inh_mask,     // [cols] nullable (sign clamp when Dale)
    int64_t rows,
    int64_t cols,
    int64_t n_rb,
    int64_t k_per_row,
    int mode,
    float lr,
    float oja_decay,
    float clamp_max,
    bool zero_diag,
    uint64_t seed
) {
    int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rows) return;

    float yr = y[r];
    if (fabsf(yr) < 1e-7f) return;

    int64_t rb = r >> 4;
    int64_t ri = r & 15;
    if (rb >= n_rb) return;

    const int32_t* cb_row = col_blocks + rb * k_per_row;
    const bool use_dale = (inh_mask != nullptr);

    for (int64_t kb = 0; kb < k_per_row; ++kb) {
        int64_t col_base = static_cast<int64_t>(cb_row[kb]) << 4;
        // Quick skip if all 16 x values in this column block are zero (event-driven!)
        bool any_x = false;
        float x_loc[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int64_t c = col_base + j;
            float xv = (c < cols) ? x[c] : 0.0f;
            x_loc[j] = xv;
            if (fabsf(xv) > 1e-7f) any_x = true;
        }
        if (!any_x) continue;

        int64_t tile_row_idx = (rb * k_per_row + kb) * 16 + ri;
        float old_sc = __half2float(block_scale[tile_row_idx]);
        uint8_t* p = q_packed + tile_row_idx * 8;

        float w_loc[16];
        float amax = 0.0f;
        #pragma unroll
        for (int b_idx = 0; b_idx < 8; ++b_idx) {
            uint8_t packed = p[b_idx];
            int j0 = b_idx << 1;
            int j1 = j0 + 1;
            float w0 = kNvfp4Table[packed & 0x0F] * old_sc;
            float w1 = kNvfp4Table[(packed >> 4) & 0x0F] * old_sc;

            int64_t c0 = col_base + j0;
            int64_t c1 = col_base + j1;

            if (c0 < cols) {
                float dw0 = (mode == 0) ? (lr * yr * (x_loc[j0] - oja_decay * yr * w0)) : (lr * yr * x_loc[j0]);
                w0 += dw0;
                if (w0 > clamp_max) w0 = clamp_max;
                if (w0 < -clamp_max) w0 = -clamp_max;
                if (use_dale) {
                    w0 = inh_mask[c0] ? -fabsf(w0) : fabsf(w0);
                }
                if (zero_diag && c0 == r) w0 = 0.0f;
            } else {
                w0 = 0.0f;
            }
            if (c1 < cols) {
                float dw1 = (mode == 0) ? (lr * yr * (x_loc[j1] - oja_decay * yr * w1)) : (lr * yr * x_loc[j1]);
                w1 += dw1;
                if (w1 > clamp_max) w1 = clamp_max;
                if (w1 < -clamp_max) w1 = -clamp_max;
                if (use_dale) {
                    w1 = inh_mask[c1] ? -fabsf(w1) : fabsf(w1);
                }
                if (zero_diag && c1 == r) w1 = 0.0f;
            } else {
                w1 = 0.0f;
            }

            w_loc[j0] = w0;
            w_loc[j1] = w1;
            amax = fmaxf(amax, fmaxf(fabsf(w0), fabsf(w1)));
        }

        float new_sc = fmaxf(amax / 6.0f, 1e-6f);
        float inv_sc = 1.0f / new_sc;
        block_scale[tile_row_idx] = __float2half(new_sc);
        uint64_t base_id = static_cast<uint64_t>(tile_row_idx) * 16ULL;

        #pragma unroll
        for (int b_idx = 0; b_idx < 8; ++b_idx) {
            int j0 = b_idx << 1;
            int j1 = j0 + 1;
            uint8_t n0 = encode_nvfp4_val(w_loc[j0], inv_sc, true, seed, base_id + j0);
            uint8_t n1 = encode_nvfp4_val(w_loc[j1], inv_sc, true, seed, base_id + j1);
            p[b_idx] = static_cast<uint8_t>((n0 & 0x0F) | ((n1 & 0x0F) << 4));
        }
    }
}

// ── 5. Fused SWBSR + NVFP4 SHY Downscale & Prune ──────────────────────────
__global__ void swbsr_nvfp4_shy_prune_kernel(
    uint8_t* __restrict__ q_packed,           // [n_tile_rows, 8]
    __half* __restrict__ block_scale,         // [n_tile_rows]
    int64_t n_tile_rows,
    float downscale,
    float eps,
    unsigned long long* __restrict__ pruned_counter
) {
    int64_t tr = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tr >= n_tile_rows) return;

    float sc = __half2float(block_scale[tr]) * downscale;
    if (sc < 1e-6f) sc = 1e-6f;
    block_scale[tr] = __float2half(sc);

    uint8_t* p = q_packed + tr * 8;
    unsigned long long local_pruned = 0;
    #pragma unroll
    for (int b_idx = 0; b_idx < 8; ++b_idx) {
        uint8_t packed = p[b_idx];
        uint8_t n0 = packed & 0x0F;
        uint8_t n1 = (packed >> 4) & 0x0F;
        if ((n0 & 7) != 0 && fabsf(kNvfp4Table[n0]) * sc < eps) {
            n0 = 0;
            local_pruned++;
        }
        if ((n1 & 7) != 0 && fabsf(kNvfp4Table[n1]) * sc < eps) {
            n1 = 0;
            local_pruned++;
        }
        p[b_idx] = static_cast<uint8_t>(n0 | (n1 << 4));
    }
    if (local_pruned > 0) {
        atomicAdd(pruned_counter, local_pruned);
    }
}

}  // namespace

void launch_adlif_stp_step_cuda(
    const float* basal,
    const float* apical,
    const float* inh_current,
    const float* outgoing_weight,
    const float* prev_release,
    float* voltage,
    float* adaptation,
    float* threshold,
    float* refractory,
    float* rate,
    float* resources,
    float* utilization,
    float* out_release,
    int64_t size,
    float dt_over_tau,
    float v_rest,
    float apical_beta,
    float target_rate,
    float stp_u0,
    float gain,
    cudaStream_t stream
) {
    if (size <= 0) return;
    int blocks = static_cast<int>((size + kCorticalThreads - 1) / kCorticalThreads);
    adlif_stp_step_kernel<<<blocks, kCorticalThreads, 0, stream>>>(
        basal, apical, inh_current, outgoing_weight, prev_release,
        voltage, adaptation, threshold, refractory, rate, resources, utilization, out_release,
        size, dt_over_tau, v_rest, apical_beta, target_rate, stp_u0, gain
    );
}

void launch_elig_pool_decay_cuda(
    float* traces,
    float* tags,
    int64_t n,
    float trace_gamma,
    float tag_gamma,
    cudaStream_t stream
) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + kCorticalThreads - 1) / kCorticalThreads);
    elig_pool_decay_kernel<<<blocks, kCorticalThreads, 0, stream>>>(
        traces, tags, n, trace_gamma, tag_gamma
    );
}

void launch_swbsr_nvfp4_matvec_cuda(
    const int32_t* col_blocks,
    const uint8_t* q_packed,
    const void* block_scale,
    const float* x,
    const uint8_t* inh_mask,
    float* out,
    int64_t rows,
    int64_t cols,
    int64_t n_rb,
    int64_t k_per_row,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    int blocks = static_cast<int>((rows + kCorticalThreads - 1) / kCorticalThreads);
    swbsr_nvfp4_matvec_kernel<<<blocks, kCorticalThreads, 0, stream>>>(
        col_blocks, q_packed, reinterpret_cast<const __half*>(block_scale),
        x, inh_mask, out, rows, cols, n_rb, k_per_row
    );
}

void launch_swbsr_nvfp4_local_update_cuda(
    const int32_t* col_blocks,
    uint8_t* q_packed,
    void* block_scale,
    const float* y,
    const float* x,
    const uint8_t* inh_mask,
    int64_t rows,
    int64_t cols,
    int64_t n_rb,
    int64_t k_per_row,
    int mode,
    float lr,
    float oja_decay,
    float clamp_max,
    bool zero_diag,
    uint64_t seed,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    int blocks = static_cast<int>((rows + kCorticalThreads - 1) / kCorticalThreads);
    swbsr_nvfp4_local_update_kernel<<<blocks, kCorticalThreads, 0, stream>>>(
        col_blocks, q_packed, reinterpret_cast<__half*>(block_scale),
        y, x, inh_mask, rows, cols, n_rb, k_per_row,
        mode, lr, oja_decay, clamp_max, zero_diag, seed
    );
}

void launch_swbsr_nvfp4_shy_prune_cuda(
    uint8_t* q_packed,
    void* block_scale,
    int64_t n_tile_rows,
    float downscale,
    float eps,
    unsigned long long* pruned_counter,
    cudaStream_t stream
) {
    if (n_tile_rows <= 0) return;
    int blocks = static_cast<int>((n_tile_rows + kCorticalThreads - 1) / kCorticalThreads);
    swbsr_nvfp4_shy_prune_kernel<<<blocks, kCorticalThreads, 0, stream>>>(
        q_packed, reinterpret_cast<__half*>(block_scale),
        n_tile_rows, downscale, eps, pruned_counter
    );
}
