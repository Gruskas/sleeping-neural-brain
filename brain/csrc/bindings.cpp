#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <tuple>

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
);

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
);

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
);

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
);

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
);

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
);

void launch_peer_forward_cuda(
    const void* x_flat,
    bool x_bf16,
    const void* slot_ids,
    bool slots_i64,
    const float* weights,
    const void* cache_u,
    const void* cache_v,
    bool cache_bf16,
    void* out,
    float* pre_act,
    int64_t n_tokens,
    int64_t k_tot,
    int64_t dim,
    cudaStream_t stream
);

void launch_peer_backward_update_cuda(
    const void* grad_out,
    const void* x_flat,
    bool x_bf16,
    const void* slot_ids,
    bool slots_i64,
    const void* uniq_slots,
    const int64_t* inv_slot_ids,
    const float* weights,
    const float* pre_act,
    void* cache_u,
    void* cache_v,
    bool cache_bf16,
    bool* slot_dirty,
    void* grad_x,
    float* grad_weights,
    float* g_u,
    float* g_v,
    int64_t n_tokens,
    int64_t k_tot,
    int64_t u_slots,
    int64_t dim,
    float lr,
    float weight_decay,
    bool do_update,
    uint64_t seed,
    cudaStream_t stream
);

std::tuple<torch::Tensor, int64_t, int64_t, int64_t> peer_cache_ensure_cpp(
    const torch::Tensor& expert_ids,
    const torch::Tensor& uniq_ids,
    torch::Tensor cache_u,
    torch::Tensor cache_v,
    torch::Tensor expert_to_slot,
    torch::Tensor slot_to_expert,
    torch::Tensor slot_last_step,
    torch::Tensor slot_dirty,
    torch::Tensor ram_u_q,
    torch::Tensor ram_u_scale,
    torch::Tensor ram_v_q,
    torch::Tensor ram_v_scale,
    torch::Tensor stage_u_q,
    torch::Tensor stage_u_scale,
    torch::Tensor stage_v_q,
    torch::Tensor stage_v_scale,
    int64_t step_counter,
    int64_t seed
);

int64_t peer_flush_dirty_cpp(
    const torch::Tensor& cache_u,
    const torch::Tensor& cache_v,
    const torch::Tensor& slot_to_expert,
    torch::Tensor slot_dirty,
    torch::Tensor ram_u_q,
    torch::Tensor ram_u_scale,
    torch::Tensor ram_v_q,
    torch::Tensor ram_v_scale,
    torch::Tensor stage_u_q,
    torch::Tensor stage_u_scale,
    torch::Tensor stage_v_q,
    torch::Tensor stage_v_scale,
    int64_t seed
);

// ── New native kernels: Hippocampus DG/CA3, Cortical AdLIF+STP+SWBSR, Byte Packer ──
void launch_procedural_dg_expand_batch_cuda(
    const int32_t* top_idx,
    const float* top_val,
    int32_t* out_idx,
    void* out_val_fp16,
    float* out_val_f32,
    int64_t batch_size,
    int64_t k_in,
    int64_t dg_size,
    int64_t dg_k,
    int64_t num_probes,
    int64_t seed,
    cudaStream_t stream
);

void launch_sparse_dot_sorted_i32_cuda(
    const int32_t* q_idx,
    const float* q_val,
    const int32_t* bank_idx,
    const void* bank_val,
    float* out,
    int64_t q_num,
    int64_t m_num,
    int64_t k_q,
    int64_t k_b,
    cudaStream_t stream
);

void launch_sparse_bank_dense_dot_cuda(
    const float* q_dense,
    const void* bank_idx,
    bool idx_is_i16,
    const void* bank_val,
    float* out,
    int64_t q_num,
    int64_t m_num,
    int64_t k_b,
    int64_t ec_dim,
    cudaStream_t stream
);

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
);

void launch_elig_pool_decay_cuda(
    float* traces,
    float* tags,
    int64_t n,
    float trace_gamma,
    float tag_gamma,
    cudaStream_t stream
);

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
);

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
);

void launch_swbsr_nvfp4_shy_prune_cuda(
    uint8_t* q_packed,
    void* block_scale,
    int64_t n_tile_rows,
    float downscale,
    float eps,
    unsigned long long* pruned_counter,
    cudaStream_t stream
);

torch::Tensor encode_utf8_positional_sdr_batch_cpp(
    const std::vector<std::string>& texts,
    int64_t dim
);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> pack_utf8_sequences_cpp(
    const std::vector<std::string>& texts,
    int64_t max_seq_len,
    int64_t bos_id,
    int64_t eos_id,
    int64_t pad_id,
    bool pin_memory
);

namespace {

std::tuple<torch::Tensor, torch::Tensor> quantize_rows_cuda(
    const torch::Tensor& src,
    int64_t mode_id,
    bool stochastic,
    int64_t seed
) {
    TORCH_CHECK(src.is_cuda(), "quantize_rows_cuda expects a CUDA tensor");
    TORCH_CHECK(src.dim() == 2, "quantize_rows_cuda expects a 2D tensor");
    TORCH_CHECK(mode_id == 0 || mode_id == 1, "quantize_rows_cuda mode_id must be 0 (fp8) or 1 (int8)");

    auto src_c = src.contiguous();
    int64_t rows = src_c.size(0);
    int64_t cols = src_c.size(1);

    auto q_dtype = (mode_id == 0) ? torch::kFloat8_e4m3fn : torch::kInt8;
    auto q_data = torch::empty({rows, cols}, src_c.options().dtype(q_dtype));
    auto row_scale = torch::empty({rows}, src_c.options().dtype(torch::kFloat32));

    if (rows == 0 || cols == 0) {
        row_scale.fill_(1.0f);
        return {q_data, row_scale};
    }

    int src_dtype_id = 0;
    torch::Tensor src_work = src_c;
    if (src_c.scalar_type() == torch::kFloat32) {
        src_dtype_id = 0;
    } else if (src_c.scalar_type() == torch::kBFloat16) {
        src_dtype_id = 1;
    } else if (src_c.scalar_type() == torch::kFloat16) {
        src_dtype_id = 2;
    } else {
        src_work = src_c.to(torch::kFloat32);
        src_dtype_id = 0;
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(src_work.device().index()).stream();
    launch_quantize_rows_cuda(
        src_work.data_ptr(),
        src_dtype_id,
        q_data.data_ptr(),
        row_scale.data_ptr<float>(),
        rows,
        cols,
        static_cast<int>(mode_id),
        stochastic,
        static_cast<uint64_t>(seed),
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_data, row_scale};
}

int64_t shy_prune_rows_cuda(
    torch::Tensor q_data,
    torch::Tensor row_scale,
    double downscale,
    double eps,
    bool zero_diag
) {
    TORCH_CHECK(q_data.is_cuda() && row_scale.is_cuda(), "shy_prune_rows_cuda expects CUDA tensors");
    TORCH_CHECK(q_data.dim() == 2 && row_scale.dim() == 1, "Invalid dimensions for shy_prune_rows_cuda");
    TORCH_CHECK(q_data.is_contiguous() && row_scale.is_contiguous(), "shy_prune_rows_cuda expects contiguous tensors");

    int64_t rows = q_data.size(0);
    int64_t cols = q_data.size(1);
    if (rows == 0 || cols == 0) {
        if (rows > 0) {
            row_scale.mul_(static_cast<float>(downscale)).clamp_min_(1e-8f);
        }
        return 0;
    }

    int mode_id = (q_data.scalar_type() == torch::kFloat8_e4m3fn) ? 0 : 1;
    TORCH_CHECK(
        q_data.scalar_type() == torch::kFloat8_e4m3fn || q_data.scalar_type() == torch::kInt8,
        "shy_prune_rows_cuda expects float8_e4m3fn or int8 q_data"
    );

    auto pruned_counter = torch::zeros({1}, q_data.options().dtype(torch::kInt64));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q_data.device().index()).stream();
    launch_shy_prune_rows_cuda(
        q_data.data_ptr(),
        row_scale.data_ptr<float>(),
        rows,
        cols,
        mode_id,
        static_cast<float>(downscale),
        static_cast<float>(eps),
        zero_diag,
        reinterpret_cast<unsigned long long*>(pruned_counter.data_ptr<int64_t>()),
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return pruned_counter.item<int64_t>();
}

std::tuple<torch::Tensor, torch::Tensor> peer_forward_cuda(
    const torch::Tensor& x_flat,
    const torch::Tensor& slot_ids,
    const torch::Tensor& weights,
    const torch::Tensor& cache_u,
    const torch::Tensor& cache_v
) {
    TORCH_CHECK(x_flat.is_cuda() && slot_ids.is_cuda() && weights.is_cuda(), "peer_forward_cuda expects CUDA inputs");
    TORCH_CHECK(cache_u.is_cuda() && cache_v.is_cuda(), "peer_forward_cuda expects CUDA cache");

    auto x_c = x_flat.contiguous();
    auto slots_c = slot_ids.contiguous();
    auto w_c = weights.to(torch::kFloat32).contiguous();
    auto cu_c = cache_u.contiguous();
    auto cv_c = cache_v.contiguous();

    int64_t n_tokens = x_c.size(0);
    int64_t dim = x_c.size(1);
    int64_t k_tot = slots_c.size(1);

    auto out = torch::empty({n_tokens, dim}, x_c.options());
    auto pre_act = torch::empty({n_tokens, k_tot}, x_c.options().dtype(torch::kFloat32));
    if (n_tokens == 0 || k_tot == 0) {
        out.zero_();
        return {out, pre_act};
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_c.device().index()).stream();
    launch_peer_forward_cuda(
        x_c.data_ptr(),
        x_c.scalar_type() == torch::kBFloat16,
        slots_c.data_ptr(),
        slots_c.scalar_type() == torch::kInt64,
        w_c.data_ptr<float>(),
        cu_c.data_ptr(),
        cv_c.data_ptr(),
        cu_c.scalar_type() == torch::kBFloat16,
        out.data_ptr(),
        pre_act.data_ptr<float>(),
        n_tokens,
        k_tot,
        dim,
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, pre_act};
}

std::tuple<torch::Tensor, torch::Tensor> peer_backward_update_cuda(
    const torch::Tensor& grad_out,
    const torch::Tensor& x_flat,
    const torch::Tensor& slot_ids,
    const torch::Tensor& weights,
    const torch::Tensor& pre_act,
    torch::Tensor cache_u,
    torch::Tensor cache_v,
    torch::Tensor slot_dirty,
    double lr,
    double weight_decay,
    bool do_update,
    int64_t seed
) {
    TORCH_CHECK(grad_out.is_cuda() && x_flat.is_cuda() && slot_ids.is_cuda(), "peer_backward_update_cuda expects CUDA tensors");
    TORCH_CHECK(cache_u.is_contiguous() && cache_v.is_contiguous() && slot_dirty.is_contiguous(), "Cache tensors must be contiguous");

    auto gy_c = grad_out.to(x_flat.scalar_type()).contiguous();
    auto x_c = x_flat.contiguous();
    auto slots_c = slot_ids.contiguous();
    auto w_c = weights.to(torch::kFloat32).contiguous();
    auto pre_c = pre_act.to(torch::kFloat32).contiguous();

    int64_t n_tokens = x_c.size(0);
    int64_t dim = x_c.size(1);
    int64_t k_tot = slots_c.size(1);
    int64_t num_slots = cache_u.size(0);

    auto grad_x = torch::empty({n_tokens, dim}, x_c.options());
    auto grad_weights = torch::empty({n_tokens, k_tot}, x_c.options().dtype(torch::kFloat32));
    if (n_tokens == 0 || k_tot == 0) {
        grad_x.zero_();
        grad_weights.zero_();
        return {grad_x, grad_weights};
    }

    bool active_update = do_update && (lr > 0.0) && (num_slots > 0);
    torch::Tensor uniq_slots, inv_slot_ids, g_u, g_v;
    const void* uniq_ptr = nullptr;
    const int64_t* inv_ptr = nullptr;
    float* gu_ptr = nullptr;
    float* gv_ptr = nullptr;
    int64_t u_slots = 0;
    if (active_update) {
        auto uniq_res = at::_unique2(slots_c.reshape({-1}), false, true, false);
        uniq_slots = std::get<0>(uniq_res).contiguous();
        inv_slot_ids = std::get<1>(uniq_res).to(torch::kInt64).contiguous();
        u_slots = uniq_slots.size(0);
        if (u_slots > 0) {
            g_u = torch::zeros({u_slots, dim}, x_c.options().dtype(torch::kFloat32));
            g_v = torch::zeros({u_slots, dim}, x_c.options().dtype(torch::kFloat32));
            uniq_ptr = uniq_slots.data_ptr();
            inv_ptr = inv_slot_ids.data_ptr<int64_t>();
            gu_ptr = g_u.data_ptr<float>();
            gv_ptr = g_v.data_ptr<float>();
        } else {
            active_update = false;
        }
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_c.device().index()).stream();
    launch_peer_backward_update_cuda(
        gy_c.data_ptr(),
        x_c.data_ptr(),
        x_c.scalar_type() == torch::kBFloat16,
        slots_c.data_ptr(),
        slots_c.scalar_type() == torch::kInt64,
        uniq_ptr,
        inv_ptr,
        w_c.data_ptr<float>(),
        pre_c.data_ptr<float>(),
        cache_u.data_ptr(),
        cache_v.data_ptr(),
        cache_u.scalar_type() == torch::kBFloat16,
        slot_dirty.data_ptr<bool>(),
        grad_x.data_ptr(),
        grad_weights.data_ptr<float>(),
        gu_ptr,
        gv_ptr,
        n_tokens,
        k_tot,
        u_slots,
        dim,
        static_cast<float>(lr),
        static_cast<float>(weight_decay),
        active_update,
        static_cast<uint64_t>(seed),
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_x, grad_weights};
}

int64_t three_factor_sparse_update_cuda(
    torch::Tensor q_data,
    const torch::Tensor& row_scale,
    const torch::Tensor& row_idx,
    const torch::Tensor& col_idx,
    const torch::Tensor& elig,
    c10::optional<torch::Tensor> post_act,
    c10::optional<torch::Tensor> inh_mask,
    double mod_lr,
    double oja_lambda,
    double clamp_max,
    bool zero_diag,
    int64_t seed
) {
    TORCH_CHECK(q_data.is_cuda() && row_scale.is_cuda(), "three_factor_sparse_update_cuda expects CUDA tensors");
    TORCH_CHECK(q_data.dim() == 2 && q_data.is_contiguous(), "q_data must be contiguous 2D");
    int64_t rows = q_data.size(0);
    int64_t cols = q_data.size(1);
    auto r_c = row_idx.to(q_data.device(), torch::kInt32).contiguous();
    auto c_c = col_idx.to(q_data.device(), torch::kInt32).contiguous();
    auto e_c = elig.to(q_data.device(), torch::kFloat32).contiguous();
    auto sc_c = row_scale.to(q_data.device(), torch::kFloat32).contiguous();
    int64_t n_entries = r_c.numel();
    if (n_entries == 0 || rows == 0 || cols == 0) return 0;

    int mode_id = (q_data.scalar_type() == torch::kFloat8_e4m3fn) ? 0 : 1;
    TORCH_CHECK(
        q_data.scalar_type() == torch::kFloat8_e4m3fn || q_data.scalar_type() == torch::kInt8,
        "three_factor_sparse_update_cuda expects float8_e4m3fn or int8"
    );

    torch::Tensor post_c;
    const float* post_ptr = nullptr;
    if (post_act.has_value() && post_act->defined() && post_act->numel() == rows) {
        post_c = post_act->to(q_data.device(), torch::kFloat32).contiguous();
        post_ptr = post_c.data_ptr<float>();
    }
    torch::Tensor inh_c;
    const uint8_t* inh_ptr = nullptr;
    if (inh_mask.has_value() && inh_mask->defined() && inh_mask->numel() == cols) {
        inh_c = inh_mask->to(q_data.device(), torch::kUInt8).contiguous();
        inh_ptr = inh_c.data_ptr<uint8_t>();
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q_data.device().index()).stream();
    launch_three_factor_sparse_update_cuda(
        q_data.data_ptr(),
        sc_c.data_ptr<float>(),
        r_c.data_ptr<int32_t>(),
        c_c.data_ptr<int32_t>(),
        e_c.data_ptr<float>(),
        post_ptr,
        inh_ptr,
        rows,
        cols,
        n_entries,
        mode_id,
        static_cast<float>(mod_lr),
        static_cast<float>(oja_lambda),
        static_cast<float>(clamp_max),
        zero_diag,
        static_cast<uint64_t>(seed),
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return n_entries;
}

torch::Tensor event_driven_synapse_propagate_cuda(
    const torch::Tensor& q_data,
    const torch::Tensor& row_scale,
    const torch::Tensor& active_idx,
    const torch::Tensor& active_val,
    c10::optional<torch::Tensor> inh_mask
) {
    TORCH_CHECK(q_data.is_cuda() && row_scale.is_cuda(), "event_driven_synapse_propagate_cuda expects CUDA tensors");
    TORCH_CHECK(q_data.dim() == 2 && q_data.is_contiguous(), "q_data must be contiguous 2D");
    int64_t rows = q_data.size(0);
    int64_t cols = q_data.size(1);
    auto out = torch::zeros({rows}, q_data.options().dtype(torch::kFloat32));
    int64_t k_active = active_idx.numel();
    if (rows == 0 || cols == 0 || k_active == 0) return out;

    int mode_id = (q_data.scalar_type() == torch::kFloat8_e4m3fn) ? 0 : 1;
    TORCH_CHECK(
        q_data.scalar_type() == torch::kFloat8_e4m3fn || q_data.scalar_type() == torch::kInt8,
        "event_driven_synapse_propagate_cuda expects float8_e4m3fn or int8"
    );

    auto sc_c = row_scale.to(q_data.device(), torch::kFloat32).contiguous();
    auto idx_c = active_idx.to(q_data.device(), torch::kInt32).contiguous();
    auto val_c = active_val.to(q_data.device(), torch::kFloat32).contiguous();
    torch::Tensor inh_c;
    const uint8_t* inh_ptr = nullptr;
    if (inh_mask.has_value() && inh_mask->defined() && inh_mask->numel() == cols) {
        inh_c = inh_mask->to(q_data.device(), torch::kUInt8).contiguous();
        inh_ptr = inh_c.data_ptr<uint8_t>();
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q_data.device().index()).stream();
    launch_event_driven_synapse_propagate_cuda(
        q_data.data_ptr(),
        sc_c.data_ptr<float>(),
        idx_c.data_ptr<int32_t>(),
        val_c.data_ptr<float>(),
        inh_ptr,
        out.data_ptr<float>(),
        rows,
        cols,
        k_active,
        mode_id,
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> quantize_int4_block_cuda(
    const torch::Tensor& src,
    bool stochastic,
    int64_t seed
) {
    TORCH_CHECK(src.is_cuda() && src.dim() == 2, "quantize_int4_block_cuda expects 2D CUDA tensor");
    auto src_f = src.to(torch::kFloat32).contiguous();
    int64_t rows = src_f.size(0);
    int64_t cols = src_f.size(1);
    int64_t n_blocks = (cols + 15) / 16;
    auto q_packed = torch::zeros({rows, n_blocks * 8}, src_f.options().dtype(torch::kUInt8));
    auto block_scale = torch::ones({rows, n_blocks}, src_f.options().dtype(torch::kFloat16));
    if (rows == 0 || cols == 0) return {q_packed, block_scale};

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(src_f.device().index()).stream();
    launch_quantize_int4_block_cuda(
        src_f.data_ptr<float>(),
        q_packed.data_ptr<uint8_t>(),
        block_scale.data_ptr(),
        rows,
        cols,
        n_blocks,
        stochastic,
        static_cast<uint64_t>(seed),
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_packed, block_scale};
}

torch::Tensor event_driven_int4_propagate_cuda(
    const torch::Tensor& q_packed,
    const torch::Tensor& block_scale,
    const torch::Tensor& active_idx,
    const torch::Tensor& active_val,
    c10::optional<torch::Tensor> inh_mask
) {
    TORCH_CHECK(q_packed.is_cuda() && block_scale.is_cuda(), "event_driven_int4_propagate_cuda expects CUDA tensors");
    int64_t rows = q_packed.size(0);
    int64_t n_blocks = block_scale.size(1);
    auto out = torch::zeros({rows}, q_packed.options().dtype(torch::kFloat32));
    int64_t k_active = active_idx.numel();
    if (rows == 0 || n_blocks == 0 || k_active == 0) return out;

    auto qp_c = q_packed.contiguous();
    auto bs_c = block_scale.to(torch::kFloat16).contiguous();
    auto idx_c = active_idx.to(q_packed.device(), torch::kInt32).contiguous();
    auto val_c = active_val.to(q_packed.device(), torch::kFloat32).contiguous();
    torch::Tensor inh_c;
    const uint8_t* inh_ptr = nullptr;
    if (inh_mask.has_value() && inh_mask->defined()) {
        inh_c = inh_mask->to(q_packed.device(), torch::kUInt8).contiguous();
        inh_ptr = inh_c.data_ptr<uint8_t>();
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q_packed.device().index()).stream();
    launch_event_driven_int4_propagate_cuda(
        qp_c.data_ptr<uint8_t>(),
        bs_c.data_ptr(),
        idx_c.data_ptr<int32_t>(),
        val_c.data_ptr<float>(),
        inh_ptr,
        out.data_ptr<float>(),
        rows,
        n_blocks,
        k_active,
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> procedural_dg_expand_batch_cuda(
    const torch::Tensor& top_idx,
    const torch::Tensor& top_val,
    int64_t dg_size,
    int64_t dg_k,
    int64_t num_probes,
    int64_t seed,
    bool out_fp16
) {
    TORCH_CHECK(top_idx.is_cuda() && top_val.is_cuda(), "procedural_dg_expand_batch_cuda expects CUDA tensors");
    TORCH_CHECK(top_idx.dim() == 2 && top_val.dim() == 2, "Expected 2D [B, k_in] inputs");
    auto idx_c = top_idx.to(torch::kInt32).contiguous();
    auto val_c = top_val.to(torch::kFloat32).contiguous();
    int64_t batch_size = idx_c.size(0);
    int64_t k_in = idx_c.size(1);

    auto out_idx = torch::empty({batch_size, dg_k}, idx_c.options().dtype(torch::kInt32));
    auto out_val = torch::empty({batch_size, dg_k}, idx_c.options().dtype(out_fp16 ? torch::kFloat16 : torch::kFloat32));
    if (batch_size == 0) {
        return {out_idx, out_val};
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(idx_c.device().index()).stream();
    launch_procedural_dg_expand_batch_cuda(
        idx_c.data_ptr<int32_t>(),
        val_c.data_ptr<float>(),
        out_idx.data_ptr<int32_t>(),
        out_fp16 ? out_val.data_ptr() : nullptr,
        out_fp16 ? nullptr : out_val.data_ptr<float>(),
        batch_size,
        k_in,
        dg_size,
        dg_k,
        num_probes,
        seed,
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_idx, out_val};
}

torch::Tensor sparse_dot_sorted_i32_cuda(
    const torch::Tensor& q_idx,
    const torch::Tensor& q_val,
    const torch::Tensor& bank_idx,
    const torch::Tensor& bank_val
) {
    TORCH_CHECK(q_idx.is_cuda() && bank_idx.is_cuda(), "sparse_dot_sorted_i32_cuda expects CUDA tensors");
    auto qi = q_idx.to(torch::kInt32).contiguous();
    auto qv = q_val.to(torch::kFloat32).contiguous();
    auto bi = bank_idx.to(torch::kInt32).contiguous();
    auto bv = bank_val.to(torch::kFloat16).contiguous();
    if (qi.dim() == 1) { qi = qi.unsqueeze(0); qv = qv.unsqueeze(0); }
    int64_t q_num = qi.size(0);
    int64_t k_q = qi.size(1);
    int64_t m_num = bi.size(0);
    int64_t k_b = bi.size(1);
    auto out = torch::zeros({q_num, m_num}, qi.options().dtype(torch::kFloat32));
    if (q_num == 0 || m_num == 0) return out;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qi.device().index()).stream();
    launch_sparse_dot_sorted_i32_cuda(
        qi.data_ptr<int32_t>(), qv.data_ptr<float>(),
        bi.data_ptr<int32_t>(), bv.data_ptr(),
        out.data_ptr<float>(), q_num, m_num, k_q, k_b, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor sparse_bank_dense_dot_cuda(
    const torch::Tensor& q_dense,
    const torch::Tensor& bank_idx,
    const torch::Tensor& bank_val
) {
    TORCH_CHECK(q_dense.is_cuda() && bank_idx.is_cuda(), "sparse_bank_dense_dot_cuda expects CUDA tensors");
    auto qd = q_dense.to(torch::kFloat32).contiguous();
    if (qd.dim() == 1) qd = qd.unsqueeze(0);
    auto bi = bank_idx.contiguous();
    auto bv = bank_val.to(torch::kFloat16).contiguous();
    bool is_i16 = (bi.scalar_type() == torch::kInt16);
    if (!is_i16 && bi.scalar_type() != torch::kInt32) {
        bi = bi.to(torch::kInt32).contiguous();
    }
    int64_t q_num = qd.size(0);
    int64_t ec_dim = qd.size(1);
    int64_t m_num = bi.size(0);
    int64_t k_b = bi.size(1);
    auto out = torch::zeros({q_num, m_num}, qd.options().dtype(torch::kFloat32));
    if (q_num == 0 || m_num == 0) return out;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qd.device().index()).stream();
    launch_sparse_bank_dense_dot_cuda(
        qd.data_ptr<float>(), bi.data_ptr(), is_i16, bv.data_ptr(),
        out.data_ptr<float>(), q_num, m_num, k_b, ec_dim, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor adlif_stp_step_cuda(
    const torch::Tensor& basal,
    const torch::Tensor& apical,
    c10::optional<torch::Tensor> inh_current,
    const torch::Tensor& outgoing_weight,
    const torch::Tensor& prev_release,
    torch::Tensor voltage,
    torch::Tensor adaptation,
    torch::Tensor threshold,
    torch::Tensor refractory,
    torch::Tensor rate,
    torch::Tensor resources,
    torch::Tensor utilization,
    torch::Tensor out_release,
    double dt_over_tau,
    double v_rest,
    double apical_beta,
    double target_rate,
    double stp_u0,
    double gain
) {
    TORCH_CHECK(basal.is_cuda() && voltage.is_cuda(), "adlif_stp_step_cuda expects CUDA tensors");
    auto b_c = basal.to(torch::kFloat32).contiguous();
    auto a_c = apical.to(torch::kFloat32).contiguous();
    torch::Tensor inh_c;
    const float* inh_ptr = nullptr;
    if (inh_current.has_value() && inh_current->defined()) {
        inh_c = inh_current->to(torch::kFloat32).contiguous();
        inh_ptr = inh_c.data_ptr<float>();
    }
    int64_t size = voltage.numel();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(voltage.device().index()).stream();
    launch_adlif_stp_step_cuda(
        b_c.data_ptr<float>(),
        a_c.data_ptr<float>(),
        inh_ptr,
        outgoing_weight.data_ptr<float>(),
        prev_release.data_ptr<float>(),
        voltage.data_ptr<float>(),
        adaptation.data_ptr<float>(),
        threshold.data_ptr<float>(),
        refractory.data_ptr<float>(),
        rate.data_ptr<float>(),
        resources.data_ptr<float>(),
        utilization.data_ptr<float>(),
        out_release.data_ptr<float>(),
        size,
        static_cast<float>(dt_over_tau),
        static_cast<float>(v_rest),
        static_cast<float>(apical_beta),
        static_cast<float>(target_rate),
        static_cast<float>(stp_u0),
        static_cast<float>(gain),
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_release;
}

void elig_pool_decay_cuda(
    torch::Tensor traces,
    torch::Tensor tags,
    double trace_gamma,
    double tag_gamma
) {
    TORCH_CHECK(traces.is_cuda() && tags.is_cuda(), "elig_pool_decay_cuda expects CUDA tensors");
    int64_t n = traces.numel();
    if (n == 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(traces.device().index()).stream();
    launch_elig_pool_decay_cuda(
        traces.data_ptr<float>(),
        tags.data_ptr<float>(),
        n,
        static_cast<float>(trace_gamma),
        static_cast<float>(tag_gamma),
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor swbsr_nvfp4_matvec_cuda(
    const torch::Tensor& col_blocks,
    const torch::Tensor& q_packed,
    const torch::Tensor& block_scale,
    const torch::Tensor& x,
    c10::optional<torch::Tensor> inh_mask,
    int64_t rows,
    int64_t cols
) {
    TORCH_CHECK(col_blocks.is_cuda() && q_packed.is_cuda(), "swbsr_nvfp4_matvec_cuda expects CUDA tensors");
    auto cb_c = col_blocks.to(torch::kInt32).contiguous();
    auto qp_c = q_packed.contiguous();
    auto bs_c = block_scale.to(torch::kFloat16).contiguous();
    auto x_c = x.to(torch::kFloat32).contiguous();
    torch::Tensor inh_c;
    const uint8_t* inh_ptr = nullptr;
    if (inh_mask.has_value() && inh_mask->defined()) {
        inh_c = inh_mask->to(col_blocks.device(), torch::kUInt8).contiguous();
        inh_ptr = inh_c.data_ptr<uint8_t>();
    }
    int64_t n_rb = cb_c.size(0);
    int64_t k_per_row = cb_c.size(1);
    auto out = torch::zeros({rows}, x_c.options().dtype(torch::kFloat32));
    if (rows == 0 || cols == 0 || k_per_row == 0) return out;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_c.device().index()).stream();
    launch_swbsr_nvfp4_matvec_cuda(
        cb_c.data_ptr<int32_t>(), qp_c.data_ptr<uint8_t>(), bs_c.data_ptr(),
        x_c.data_ptr<float>(), inh_ptr, out.data_ptr<float>(),
        rows, cols, n_rb, k_per_row, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void swbsr_nvfp4_local_update_cuda(
    const torch::Tensor& col_blocks,
    torch::Tensor q_packed,
    torch::Tensor block_scale,
    const torch::Tensor& y,
    const torch::Tensor& x,
    c10::optional<torch::Tensor> inh_mask,
    int64_t rows,
    int64_t cols,
    int64_t mode,
    double lr,
    double oja_decay,
    double clamp_max,
    bool zero_diag,
    int64_t seed
) {
    TORCH_CHECK(col_blocks.is_cuda() && q_packed.is_cuda(), "swbsr_nvfp4_local_update_cuda expects CUDA tensors");
    auto cb_c = col_blocks.to(torch::kInt32).contiguous();
    auto y_c = y.to(torch::kFloat32).contiguous();
    auto x_c = x.to(torch::kFloat32).contiguous();
    torch::Tensor inh_c;
    const uint8_t* inh_ptr = nullptr;
    if (inh_mask.has_value() && inh_mask->defined()) {
        inh_c = inh_mask->to(col_blocks.device(), torch::kUInt8).contiguous();
        inh_ptr = inh_c.data_ptr<uint8_t>();
    }
    int64_t n_rb = cb_c.size(0);
    int64_t k_per_row = cb_c.size(1);
    if (rows == 0 || cols == 0 || k_per_row == 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q_packed.device().index()).stream();
    launch_swbsr_nvfp4_local_update_cuda(
        cb_c.data_ptr<int32_t>(), q_packed.data_ptr<uint8_t>(), block_scale.data_ptr(),
        y_c.data_ptr<float>(), x_c.data_ptr<float>(), inh_ptr,
        rows, cols, n_rb, k_per_row, static_cast<int>(mode),
        static_cast<float>(lr), static_cast<float>(oja_decay), static_cast<float>(clamp_max),
        zero_diag, static_cast<uint64_t>(seed), stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t swbsr_nvfp4_shy_prune_cuda(
    torch::Tensor q_packed,
    torch::Tensor block_scale,
    double downscale,
    double eps
) {
    TORCH_CHECK(q_packed.is_cuda() && block_scale.is_cuda(), "swbsr_nvfp4_shy_prune_cuda expects CUDA tensors");
    int64_t n_tile_rows = block_scale.numel();
    if (n_tile_rows == 0) return 0;
    auto counter = torch::zeros({1}, q_packed.options().dtype(torch::kInt64));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q_packed.device().index()).stream();
    launch_swbsr_nvfp4_shy_prune_cuda(
        q_packed.data_ptr<uint8_t>(),
        block_scale.data_ptr(),
        n_tile_rows,
        static_cast<float>(downscale),
        static_cast<float>(eps),
        reinterpret_cast<unsigned long long*>(counter.data_ptr<int64_t>()),
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return counter.item<int64_t>();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_rows_cuda", &quantize_rows_cuda, "Fused FP8/INT8 row quantization CUDA kernel");
    m.def("shy_prune_rows_cuda", &shy_prune_rows_cuda, "Fused SHY scaling & pruning CUDA kernel");
    m.def("three_factor_sparse_update_cuda", &three_factor_sparse_update_cuda, "Fused 3-factor Oja-Hebb + Dale + SR CUDA kernel");
    m.def("event_driven_synapse_propagate_cuda", &event_driven_synapse_propagate_cuda, "Event-driven active-set FP8/INT8 propagation CUDA kernel");
    m.def("quantize_int4_block_cuda", &quantize_int4_block_cuda, "4-bit block quantization with Philox stochastic rounding CUDA kernel");
    m.def("event_driven_int4_propagate_cuda", &event_driven_int4_propagate_cuda, "Event-driven active-set 4-bit propagation CUDA kernel");
    m.def("peer_forward_cuda", &peer_forward_cuda, "Fused PEER rank-1 micro-expert forward CUDA kernel");
    m.def("peer_backward_update_cuda", &peer_backward_update_cuda, "Fused PEER backward + stateless RMS-SGD CUDA kernel");
    m.def("peer_cache_ensure_cpp", &peer_cache_ensure_cpp, "C++ LRU cache manager with cudaMemcpyAsync");
    m.def("peer_flush_dirty_cpp", &peer_flush_dirty_cpp, "C++ dirty slot flush to Pinned RAM");
    m.def("procedural_dg_expand_batch_cuda", &procedural_dg_expand_batch_cuda, "Fused ProceduralHashDG batch expansion CUDA kernel");
    m.def("sparse_dot_sorted_i32_cuda", &sparse_dot_sorted_i32_cuda, "Two-pointer sorted sparse DG dot product CUDA kernel");
    m.def("sparse_bank_dense_dot_cuda", &sparse_bank_dense_dot_cuda, "Sparse top-k EC bank x dense query dot CUDA kernel");
    m.def("adlif_stp_step_cuda", &adlif_stp_step_cuda, "Fused AdLIF + Dale + Homeostasis + STP single-kernel CUDA step");
    m.def("elig_pool_decay_cuda", &elig_pool_decay_cuda, "Fused SparseEligibilityTracePool decay CUDA kernel");
    m.def("swbsr_nvfp4_matvec_cuda", &swbsr_nvfp4_matvec_cuda, "Fused SWBSR + NVFP4 block-sparse matvec CUDA kernel");
    m.def("swbsr_nvfp4_local_update_cuda", &swbsr_nvfp4_local_update_cuda, "Fused SWBSR + NVFP4 Oja-Hebb/Predictive update with SR");
    m.def("swbsr_nvfp4_shy_prune_cuda", &swbsr_nvfp4_shy_prune_cuda, "Fused SWBSR + NVFP4 SHY pruning CUDA kernel");
    m.def("encode_utf8_positional_sdr_batch_cpp", &encode_utf8_positional_sdr_batch_cpp, "GIL-free multi-threaded C++ UTF-8 positional SDR batch encoder");
    m.def("pack_utf8_sequences_cpp", &pack_utf8_sequences_cpp, "GIL-free C++ UTF-8 sequence packer with block-diagonal doc_ids in Pinned RAM");
}
