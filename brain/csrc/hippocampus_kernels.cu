#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kHashCap = 2048;
constexpr int kHashMask = kHashCap - 1;
constexpr int kSortCap = 1024;
constexpr int kDgThreads = 256;

__device__ __forceinline__ int64_t splitmix_hash_i64(int64_t x) {
    const int64_t mask = 0x7FFFFFFFFFFFFFFFLL;
    int64_t z = (x ^ (x >> 30)) * 0x1B873593LL + 0x517CC1B7LL;
    z &= mask;
    z = (z ^ (z >> 27)) * 0x2545F491LL + 0x2F6E2B1LL;
    z &= mask;
    return (z ^ (z >> 31)) & mask;
}

__device__ __forceinline__ void smem_hash_add(
    int* s_keys,
    float* s_vals,
    int bucket,
    float delta
) {
    int slot = (bucket * 2654435761U) & kHashMask;
    for (int step = 0; step < 64; ++step) {
        int cur = s_keys[slot];
        if (cur == bucket) {
            atomicAdd(&s_vals[slot], delta);
            return;
        }
        if (cur == -1) {
            int prev = atomicCAS(&s_keys[slot], -1, bucket);
            if (prev == -1 || prev == bucket) {
                atomicAdd(&s_vals[slot], delta);
                return;
            }
        }
        slot = (slot + 1) & kHashMask;
    }
}

__device__ __forceinline__ void bitonic_sort_desc_val(
    int* keys,
    float* vals,
    int n
) {
    int tid = threadIdx.x;
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc_dir = ((i & k) == 0);
                    // We want descending order on vals (largest first) when asc_dir == true
                    float vi = vals[i];
                    float vj = vals[ixj];
                    int ki = keys[i];
                    int kj = keys[ixj];
                    bool swap_cond = asc_dir
                        ? (vi < vj || (vi == vj && ki > kj))
                        : (vi > vj || (vi == vj && ki < kj));
                    if (swap_cond) {
                        vals[i] = vj;
                        vals[ixj] = vi;
                        keys[i] = kj;
                        keys[ixj] = ki;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void bitonic_sort_asc_key(
    int* keys,
    float* vals,
    int n
) {
    int tid = threadIdx.x;
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc_dir = ((i & k) == 0);
                    int ki = keys[i];
                    int kj = keys[ixj];
                    bool swap_cond = asc_dir ? (ki > kj) : (ki < kj);
                    if (swap_cond) {
                        keys[i] = kj;
                        keys[ixj] = ki;
                        float vi = vals[i];
                        vals[i] = vals[ixj];
                        vals[ixj] = vi;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void procedural_dg_expand_batch_kernel(
    const int32_t* __restrict__ top_idx,   // [B, k_in] sorted desc by |val|
    const float* __restrict__ top_val,     // [B, k_in] signed values (0 for padded)
    int32_t* __restrict__ out_idx,         // [B, dg_k] sorted asc by bucket id
    __half* __restrict__ out_val_fp16,     // [B, dg_k] L2-normalized fp16 (nullable if out_val_f32 used)
    float* __restrict__ out_val_f32,       // [B, dg_k] L2-normalized f32 (nullable)
    int64_t batch_size,
    int64_t k_in,
    int64_t dg_size,
    int64_t dg_k,
    int64_t num_probes,
    int64_t seed
) {
    int64_t b = blockIdx.x;
    if (b >= batch_size) return;

    __shared__ int s_hash_keys[kHashCap];
    __shared__ float s_hash_vals[kHashCap];
    __shared__ int s_cand_keys[kSortCap];
    __shared__ float s_cand_vals[kSortCap];
    __shared__ int s_nz_idx[128];
    __shared__ float s_nz_val[128];
    __shared__ int s_n_valid;
    __shared__ int s_n_cand;
    __shared__ int s_has_pos;
    __shared__ float s_norm_sq;

    int tid = threadIdx.x;

    // 1) Clear hash table
    for (int i = tid; i < kHashCap; i += blockDim.x) {
        s_hash_keys[i] = -1;
        s_hash_vals[i] = 0.0f;
    }
    if (tid == 0) {
        s_n_valid = 0;
        s_n_cand = 0;
        s_has_pos = 0;
        s_norm_sq = 0.0f;
    }
    __syncthreads();

    // 2) Load valid non-zero top_idx/top_val into shared memory and normalize
    const int32_t* row_idx = top_idx + b * k_in;
    const float* row_val = top_val + b * k_in;
    int eff_kin = (k_in > 128) ? 128 : static_cast<int>(k_in);

    if (tid == 0) {
        int cnt = 0;
        float nsq = 0.0f;
        for (int i = 0; i < eff_kin; ++i) {
            float v = row_val[i];
            if (fabsf(v) > 1e-6f) {
                s_nz_idx[cnt] = row_idx[i];
                s_nz_val[cnt] = v;
                nsq += v * v;
                cnt++;
            }
        }
        s_n_valid = cnt;
        float inv_n = (nsq > 1e-12f) ? rsqrtf(nsq) : 0.0f;
        for (int i = 0; i < cnt; ++i) {
            s_nz_val[i] *= inv_n;
        }
    }
    __syncthreads();

    int n_valid = s_n_valid;
    if (n_valid == 0) {
        for (int i = tid; i < dg_k; i += blockDim.x) {
            out_idx[b * dg_k + i] = 0;
            if (out_val_fp16 != nullptr) out_val_fp16[b * dg_k + i] = __float2half(0.0f);
            if (out_val_f32 != nullptr) out_val_f32[b * dg_k + i] = 0.0f;
        }
        return;
    }

    // 3) Linear multi-probe projections
    int n_lin = static_cast<int>(num_probes / 3);
    if (n_lin < 2) n_lin = 2;
    int total_lin = n_valid * n_lin;
    for (int idx = tid; idx < total_lin; idx += blockDim.x) {
        int i = idx / n_lin;
        int p = idx % n_lin;
        int64_t key = static_cast<int64_t>(s_nz_idx[i]) * 0x9E3779B1LL
                    + static_cast<int64_t>(p) * 0x85EBCA77LL
                    + seed;
        int64_t h = splitmix_hash_i64(key);
        int bucket = static_cast<int>(h % dg_size);
        float sign = ((h & 1LL) == 0LL) ? 1.0f : -1.0f;
        float delta = s_nz_val[i] * sign * 0.35f;
        smem_hash_add(s_hash_keys, s_hash_vals, bucket, delta);
    }

    // 4) 2-way & 3-way dendritic coincidences on top k_co <= 64 inputs
    int k_co = (n_valid < 64) ? n_valid : 64;
    if (k_co >= 4) {
        const int strides[3] = {1, 3, 7};
        int total_2w = k_co * 3;
        for (int idx = tid; idx < total_2w; idx += blockDim.x) {
            int s_i = idx / k_co;
            int i = idx % k_co;
            int j = (i + strides[s_i]) % k_co;
            int64_t ia = static_cast<int64_t>(s_nz_idx[i]);
            int64_t ib = static_cast<int64_t>(s_nz_idx[j]);
            int64_t lo = (ia < ib) ? ia : ib;
            int64_t hi = (ia < ib) ? ib : ia;
            int64_t pk2 = lo * 0x45D9F3BLL + hi * 0x119DE1F3LL + (seed ^ 0x5A5A5A5ALL);
            int64_t ph2 = splitmix_hash_i64(pk2);
            int bucket = static_cast<int>(ph2 % dg_size);
            float delta = (s_nz_val[i] * s_nz_val[j]) * 2.2f;
            smem_hash_add(s_hash_keys, s_hash_vals, bucket, delta);
        }

        for (int i = tid; i < k_co; i += blockDim.x) {
            int j = (i + 2) % k_co;
            int l = (i + 5) % k_co;
            int64_t a = static_cast<int64_t>(s_nz_idx[i]);
            int64_t b3 = static_cast<int64_t>(s_nz_idx[j]);
            int64_t c = static_cast<int64_t>(s_nz_idx[l]);
            if (a > b3) { int64_t t = a; a = b3; b3 = t; }
            if (b3 > c) { int64_t t = b3; b3 = c; c = t; }
            if (a > b3) { int64_t t = a; a = b3; b3 = t; }
            int64_t pk3 = a * 0x27D4EB2DLL + b3 * 0x165667B1LL + c * 0x9E3779B1LL + (seed ^ 0xA5A5A5A5LL);
            int64_t ph3 = splitmix_hash_i64(pk3);
            int bucket = static_cast<int>(ph3 % dg_size);
            float prod = fabsf(s_nz_val[i] * s_nz_val[j] * s_nz_val[l]);
            float delta = cbrtf(prod) * 3.5f;
            smem_hash_add(s_hash_keys, s_hash_vals, bucket, delta);
        }
    }
    __syncthreads();

    // 5) Check if any positive accumulated bucket exists
    for (int i = tid; i < kHashCap; i += blockDim.x) {
        if (s_hash_keys[i] != -1 && s_hash_vals[i] > 0.0f) {
            atomicExch(&s_has_pos, 1);
        }
    }
    __syncthreads();

    // 6) Compact candidates into s_cand_keys / s_cand_vals (up to kSortCap)
    bool use_pos = (s_has_pos != 0);
    for (int i = tid; i < kHashCap; i += blockDim.x) {
        int k = s_hash_keys[i];
        if (k != -1) {
            float v = s_hash_vals[i];
            if (!use_pos || v > 0.0f) {
                float eff_v = use_pos ? v : fabsf(v);
                int pos = atomicAdd(&s_n_cand, 1);
                if (pos < kSortCap) {
                    s_cand_keys[pos] = k;
                    s_cand_vals[pos] = eff_v;
                }
            }
        }
    }
    __syncthreads();

    int n_cand = s_n_cand;
    if (n_cand > kSortCap) n_cand = kSortCap;
    for (int i = n_cand + tid; i < kSortCap; i += blockDim.x) {
        s_cand_keys[i] = 0x7FFFFFFF;
        s_cand_vals[i] = -1e30f;
    }
    __syncthreads();

    // 7) Bitonic sort descending by value to pick top dg_k
    bitonic_sort_desc_val(s_cand_keys, s_cand_vals, kSortCap);

    int k_sel = (n_cand < dg_k) ? n_cand : static_cast<int>(dg_k);

    // 8) Compute L2 norm of top k_sel
    float local_sq = 0.0f;
    for (int i = tid; i < k_sel; i += blockDim.x) {
        float v = s_cand_vals[i];
        local_sq += v * v;
    }
    atomicAdd(&s_norm_sq, local_sq);
    __syncthreads();

    float inv_norm = (s_norm_sq > 1e-12f) ? rsqrtf(s_norm_sq) : 0.0f;
    int sort_k = 1;
    while (sort_k < dg_k && sort_k < kSortCap) sort_k <<= 1;

    for (int i = tid; i < sort_k; i += blockDim.x) {
        if (i < k_sel) {
            s_cand_vals[i] *= inv_norm;
        } else {
            s_cand_keys[i] = 0x7FFFFFFF;
            s_cand_vals[i] = 0.0f;
        }
    }
    __syncthreads();

    // 9) Sort the top dg_k winners ascending by bucket key so CA3 sparse dot is O(k) two-pointer merge!
    bitonic_sort_asc_key(s_cand_keys, s_cand_vals, sort_k);

    // 10) Write out_idx & out_val
    for (int i = tid; i < dg_k; i += blockDim.x) {
        int key = s_cand_keys[i];
        float val = s_cand_vals[i];
        if (key == 0x7FFFFFFF) {
            key = 0;
            val = 0.0f;
        }
        out_idx[b * dg_k + i] = key;
        if (out_val_fp16 != nullptr) out_val_fp16[b * dg_k + i] = __float2half(val);
        if (out_val_f32 != nullptr) out_val_f32[b * dg_k + i] = val;
    }
}

template <typename IdxT>
__global__ void sparse_dot_sorted_kernel(
    const IdxT* __restrict__ q_idx,       // [Q, k_q] sorted asc (zeros/inactive have val==0)
    const float* __restrict__ q_val,      // [Q, k_q]
    const IdxT* __restrict__ bank_idx,    // [M, k_b] sorted asc
    const __half* __restrict__ bank_val,  // [M, k_b]
    float* __restrict__ out,              // [Q, M]
    int64_t q_num,
    int64_t m_num,
    int64_t k_q,
    int64_t k_b
) {
    int64_t q = blockIdx.y;
    int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (q >= q_num) return;

    extern __shared__ unsigned char smem_raw[];
    int32_t* sq_idx = reinterpret_cast<int32_t*>(smem_raw);
    float* sq_val = reinterpret_cast<float*>(sq_idx + k_q);

    for (int64_t i = threadIdx.x; i < k_q; i += blockDim.x) {
        sq_idx[i] = static_cast<int32_t>(q_idx[q * k_q + i]);
        sq_val[i] = q_val[q * k_q + i];
    }
    __syncthreads();

    if (m >= m_num) return;

    const IdxT* b_idx = bank_idx + m * k_b;
    const __half* b_val = bank_val + m * k_b;

    int64_t i = 0;
    int64_t j = 0;
    float acc = 0.0f;
    // Skip leading zero-value padding if any
    while (i < k_q && sq_val[i] == 0.0f) ++i;
    while (j < k_b && __half2float(b_val[j]) == 0.0f) ++j;

    while (i < k_q && j < k_b) {
        int32_t qi = sq_idx[i];
        int32_t bj = static_cast<int32_t>(b_idx[j]);
        if (qi == bj) {
            acc += sq_val[i] * __half2float(b_val[j]);
            ++i;
            ++j;
        } else if (qi < bj) {
            ++i;
        } else {
            ++j;
        }
    }
    out[q * m_num + m] = acc;
}

template <typename IdxT>
__global__ void sparse_bank_dense_dot_kernel(
    const float* __restrict__ q_dense,    // [Q, ec_dim]
    const IdxT* __restrict__ bank_idx,    // [M, k_b]
    const __half* __restrict__ bank_val,  // [M, k_b]
    float* __restrict__ out,              // [Q, M]
    int64_t q_num,
    int64_t m_num,
    int64_t k_b,
    int64_t ec_dim
) {
    int64_t q = blockIdx.y;
    int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (q >= q_num || m >= m_num) return;

    const float* qrow = q_dense + q * ec_dim;
    const IdxT* b_idx = bank_idx + m * k_b;
    const __half* b_val = bank_val + m * k_b;

    float acc = 0.0f;
    for (int64_t j = 0; j < k_b; ++j) {
        float v = __half2float(b_val[j]);
        if (v != 0.0f) {
            int32_t col = static_cast<int32_t>(b_idx[j]);
            if (col >= 0 && col < ec_dim) {
                acc += qrow[col] * v;
            }
        }
    }
    out[q * m_num + m] = acc;
}

}  // namespace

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
) {
    if (batch_size <= 0) return;
    dim3 grid(static_cast<unsigned int>(batch_size));
    dim3 block(kDgThreads);
    procedural_dg_expand_batch_kernel<<<grid, block, 0, stream>>>(
        top_idx,
        top_val,
        out_idx,
        reinterpret_cast<__half*>(out_val_fp16),
        out_val_f32,
        batch_size,
        k_in,
        dg_size,
        dg_k,
        num_probes,
        seed
    );
}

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
) {
    if (q_num <= 0 || m_num <= 0) return;
    int threads = 256;
    dim3 grid(static_cast<unsigned int>((m_num + threads - 1) / threads), static_cast<unsigned int>(q_num));
    size_t smem_bytes = static_cast<size_t>(k_q) * (sizeof(int32_t) + sizeof(float));
    sparse_dot_sorted_kernel<int32_t><<<grid, threads, smem_bytes, stream>>>(
        q_idx, q_val, bank_idx, reinterpret_cast<const __half*>(bank_val),
        out, q_num, m_num, k_q, k_b
    );
}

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
) {
    if (q_num <= 0 || m_num <= 0) return;
    int threads = 256;
    dim3 grid(static_cast<unsigned int>((m_num + threads - 1) / threads), static_cast<unsigned int>(q_num));
    if (idx_is_i16) {
        sparse_bank_dense_dot_kernel<int16_t><<<grid, threads, 0, stream>>>(
            q_dense, reinterpret_cast<const int16_t*>(bank_idx),
            reinterpret_cast<const __half*>(bank_val), out, q_num, m_num, k_b, ec_dim
        );
    } else {
        sparse_bank_dense_dot_kernel<int32_t><<<grid, threads, 0, stream>>>(
            q_dense, reinterpret_cast<const int32_t*>(bank_idx),
            reinterpret_cast<const __half*>(bank_val), out, q_num, m_num, k_b, ec_dim
        );
    }
}
