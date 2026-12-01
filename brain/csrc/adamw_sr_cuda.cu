#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int BLOCK_SIZE = 256;
constexpr float MIN_SCALE = 1e-12f;

__device__ __forceinline__ uint32_t splitmix64_u16(uint64_t seed, uint64_t idx) {
    uint64_t z = idx + seed * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    return static_cast<uint32_t>(z & 0xFFFFU);
}

__device__ __forceinline__ float load_f32(const __nv_bfloat16* p, int64_t idx) {
    return __bfloat162float(p[idx]);
}
__device__ __forceinline__ float load_f32(const float* p, int64_t idx) {
    return p[idx];
}

__device__ __forceinline__ void store_sr(__nv_bfloat16* p, int64_t idx, float val, uint64_t seed) {
    uint32_t bits = __float_as_uint(val);
    if ((bits & 0x7F800000U) == 0x7F800000U) {
        p[idx] = __float2bfloat16(val);
        return;
    }
    uint32_t rounded = bits + splitmix64_u16(seed, static_cast<uint64_t>(idx));
    uint16_t bf_bits = static_cast<uint16_t>(rounded >> 16);
    p[idx] = *reinterpret_cast<const __nv_bfloat16*>(&bf_bits);
}
__device__ __forceinline__ void store_sr(float* p, int64_t idx, float val, uint64_t /*seed*/) {
    p[idx] = val;
}

template <typename param_t, typename grad_t>
__global__ void adamw_blockwise_8bit_sr_kernel(
    param_t* __restrict__ p,
    const grad_t* __restrict__ g,
    int8_t* __restrict__ m_q,
    float* __restrict__ m_s,
    uint8_t* __restrict__ s_q,
    float* __restrict__ s_s,
    int64_t numel,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    float step_size,
    float bc2_sqrt,
    uint64_t seed
) {
    __shared__ float smem_max_m[BLOCK_SIZE];
    __shared__ float smem_max_s[BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t idx = blk * BLOCK_SIZE + tid;
    const bool valid = idx < numel;

    float m_new = 0.0f;
    float s_new = 0.0f;

    if (valid) {
        const float ms = m_s[blk];
        const float ss = s_s[blk];
        const float gf = load_f32(g, idx);
        const float m_old = static_cast<float>(m_q[idx]) * ms;
        const float s_old = static_cast<float>(s_q[idx]) * ss;

        m_new = beta1 * m_old + (1.0f - beta1) * gf;
        const float v_new = beta2 * (s_old * s_old) + (1.0f - beta2) * (gf * gf);
        s_new = sqrtf(fmaxf(v_new, 0.0f));

        const float denom = (s_new / bc2_sqrt) + eps;
        float pf = load_f32(p, idx);
        if (wd != 0.0f) {
            pf *= (1.0f - lr * wd);
        }
        pf -= step_size * (m_new / denom);
        store_sr(p, idx, pf, seed);
    }

    smem_max_m[tid] = valid ? fabsf(m_new) : 0.0f;
    smem_max_s[tid] = valid ? s_new : 0.0f;
    __syncthreads();

    for (int stride = BLOCK_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem_max_m[tid] = fmaxf(smem_max_m[tid], smem_max_m[tid + stride]);
            smem_max_s[tid] = fmaxf(smem_max_s[tid], smem_max_s[tid + stride]);
        }
        __syncthreads();
    }

    const float new_ms = fmaxf(smem_max_m[0] / 127.0f, MIN_SCALE);
    const float new_ss = fmaxf(smem_max_s[0] / 255.0f, MIN_SCALE);

    if (tid == 0) {
        m_s[blk] = new_ms;
        s_s[blk] = new_ss;
    }

    if (valid) {
        float mq_f = rintf(m_new / new_ms);
        mq_f = fminf(127.0f, fmaxf(-127.0f, mq_f));
        float sq_f = rintf(s_new / new_ss);
        sq_f = fminf(255.0f, fmaxf(0.0f, sq_f));
        m_q[idx] = static_cast<int8_t>(mq_f);
        s_q[idx] = static_cast<uint8_t>(sq_f);
    }
}

template <typename param_t, typename grad_t>
__global__ void adamw_fp32_sr_kernel(
    param_t* __restrict__ p,
    const grad_t* __restrict__ g,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    int64_t numel,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    float step_size,
    float bc2_sqrt,
    uint64_t seed
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE + threadIdx.x;
    if (idx >= numel) return;

    const float gf = load_f32(g, idx);
    const float m_new = beta1 * exp_avg[idx] + (1.0f - beta1) * gf;
    const float v_new = beta2 * exp_avg_sq[idx] + (1.0f - beta2) * (gf * gf);
    exp_avg[idx] = m_new;
    exp_avg_sq[idx] = v_new;

    const float denom = (sqrtf(fmaxf(v_new, 0.0f)) / bc2_sqrt) + eps;
    float pf = load_f32(p, idx);
    if (wd != 0.0f) {
        pf *= (1.0f - lr * wd);
    }
    pf -= step_size * (m_new / denom);
    store_sr(p, idx, pf, seed);
}

}  // namespace

extern "C" void launch_adamw_blockwise_8bit_sr(
    void* p,
    const void* g,
    int p_is_bf16,
    int g_is_bf16,
    int8_t* m_q,
    float* m_s,
    uint8_t* s_q,
    float* s_s,
    int64_t numel,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    float step_size,
    float bc2_sqrt,
    uint64_t seed,
    cudaStream_t stream
) {
    if (numel <= 0) return;
    const int64_t n_blocks = (numel + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (p_is_bf16 && g_is_bf16) {
        adamw_blockwise_8bit_sr_kernel<__nv_bfloat16, __nv_bfloat16><<<n_blocks, BLOCK_SIZE, 0, stream>>>(
            static_cast<__nv_bfloat16*>(p), static_cast<const __nv_bfloat16*>(g),
            m_q, m_s, s_q, s_s, numel, lr, beta1, beta2, eps, wd, step_size, bc2_sqrt, seed);
    } else if (p_is_bf16 && !g_is_bf16) {
        adamw_blockwise_8bit_sr_kernel<__nv_bfloat16, float><<<n_blocks, BLOCK_SIZE, 0, stream>>>(
            static_cast<__nv_bfloat16*>(p), static_cast<const float*>(g),
            m_q, m_s, s_q, s_s, numel, lr, beta1, beta2, eps, wd, step_size, bc2_sqrt, seed);
    } else {
        adamw_blockwise_8bit_sr_kernel<float, float><<<n_blocks, BLOCK_SIZE, 0, stream>>>(
            static_cast<float*>(p), static_cast<const float*>(g),
            m_q, m_s, s_q, s_s, numel, lr, beta1, beta2, eps, wd, step_size, bc2_sqrt, seed);
    }
}

extern "C" void launch_adamw_fp32_sr(
    void* p,
    const void* g,
    int p_is_bf16,
    int g_is_bf16,
    float* exp_avg,
    float* exp_avg_sq,
    int64_t numel,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    float step_size,
    float bc2_sqrt,
    uint64_t seed,
    cudaStream_t stream
) {
    if (numel <= 0) return;
    const int64_t n_blocks = (numel + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (p_is_bf16 && g_is_bf16) {
        adamw_fp32_sr_kernel<__nv_bfloat16, __nv_bfloat16><<<n_blocks, BLOCK_SIZE, 0, stream>>>(
            static_cast<__nv_bfloat16*>(p), static_cast<const __nv_bfloat16*>(g),
            exp_avg, exp_avg_sq, numel, lr, beta1, beta2, eps, wd, step_size, bc2_sqrt, seed);
    } else if (p_is_bf16 && !g_is_bf16) {
        adamw_fp32_sr_kernel<__nv_bfloat16, float><<<n_blocks, BLOCK_SIZE, 0, stream>>>(
            static_cast<__nv_bfloat16*>(p), static_cast<const float*>(g),
            exp_avg, exp_avg_sq, numel, lr, beta1, beta2, eps, wd, step_size, bc2_sqrt, seed);
    } else {
        adamw_fp32_sr_kernel<float, float><<<n_blocks, BLOCK_SIZE, 0, stream>>>(
            static_cast<float*>(p), static_cast<const float*>(g),
            exp_avg, exp_avg_sq, numel, lr, beta1, beta2, eps, wd, step_size, bc2_sqrt, seed);
    }
}
