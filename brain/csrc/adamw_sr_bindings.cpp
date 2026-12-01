#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cstdint>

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
);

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
);

void adamw_blockwise_8bit_sr_step(
    torch::Tensor p,
    torch::Tensor g,
    torch::Tensor m_q,
    torch::Tensor m_s,
    torch::Tensor s_q,
    torch::Tensor s_s,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double wd,
    double step_size,
    double bc2_sqrt,
    int64_t seed
) {
    TORCH_CHECK(p.is_cuda() && g.is_cuda(), "p and g must be CUDA tensors");
    const int64_t numel = p.numel();
    if (numel == 0) return;

    auto p_c = p.is_contiguous() ? p : p.contiguous();
    auto g_c = g.is_contiguous() ? g : g.contiguous();
    const int p_bf16 = p_c.scalar_type() == at::kBFloat16 ? 1 : 0;
    const int g_bf16 = g_c.scalar_type() == at::kBFloat16 ? 1 : 0;
    TORCH_CHECK(
        (p_bf16 && (g_bf16 || g_c.scalar_type() == at::kFloat)) ||
        (p_c.scalar_type() == at::kFloat && g_c.scalar_type() == at::kFloat),
        "Unsupported dtype combination for adamw_blockwise_8bit_sr_step"
    );

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(p_c.get_device()).stream();
    launch_adamw_blockwise_8bit_sr(
        p_c.data_ptr(),
        g_c.data_ptr(),
        p_bf16,
        g_bf16,
        m_q.data_ptr<int8_t>(),
        m_s.data_ptr<float>(),
        s_q.data_ptr<uint8_t>(),
        s_s.data_ptr<float>(),
        numel,
        static_cast<float>(lr),
        static_cast<float>(beta1),
        static_cast<float>(beta2),
        static_cast<float>(eps),
        static_cast<float>(wd),
        static_cast<float>(step_size),
        static_cast<float>(bc2_sqrt),
        static_cast<uint64_t>(seed),
        stream
    );
    if (!p.is_contiguous()) {
        p.copy_(p_c);
    }
}

void adamw_fp32_sr_step(
    torch::Tensor p,
    torch::Tensor g,
    torch::Tensor exp_avg,
    torch::Tensor exp_avg_sq,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double wd,
    double step_size,
    double bc2_sqrt,
    int64_t seed
) {
    TORCH_CHECK(p.is_cuda() && g.is_cuda(), "p and g must be CUDA tensors");
    const int64_t numel = p.numel();
    if (numel == 0) return;

    auto p_c = p.is_contiguous() ? p : p.contiguous();
    auto g_c = g.is_contiguous() ? g : g.contiguous();
    const int p_bf16 = p_c.scalar_type() == at::kBFloat16 ? 1 : 0;
    const int g_bf16 = g_c.scalar_type() == at::kBFloat16 ? 1 : 0;
    TORCH_CHECK(
        (p_bf16 && (g_bf16 || g_c.scalar_type() == at::kFloat)) ||
        (p_c.scalar_type() == at::kFloat && g_c.scalar_type() == at::kFloat),
        "Unsupported dtype combination for adamw_fp32_sr_step"
    );

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(p_c.get_device()).stream();
    launch_adamw_fp32_sr(
        p_c.data_ptr(),
        g_c.data_ptr(),
        p_bf16,
        g_bf16,
        exp_avg.data_ptr<float>(),
        exp_avg_sq.data_ptr<float>(),
        numel,
        static_cast<float>(lr),
        static_cast<float>(beta1),
        static_cast<float>(beta2),
        static_cast<float>(eps),
        static_cast<float>(wd),
        static_cast<float>(step_size),
        static_cast<float>(bc2_sqrt),
        static_cast<uint64_t>(seed),
        stream
    );
    if (!p.is_contiguous()) {
        p.copy_(p_c);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("adamw_blockwise_8bit_sr_step", &adamw_blockwise_8bit_sr_step, "Fused CUDA 8-bit blockwise AdamW with unbiased BF16 stochastic rounding");
    m.def("adamw_fp32_sr_step", &adamw_fp32_sr_step, "Fused CUDA FP32-state AdamW with unbiased BF16 stochastic rounding");
}
