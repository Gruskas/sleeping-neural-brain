#include <torch/extension.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

torch::Tensor encode_utf8_positional_sdr_batch_cpp(
    const std::vector<std::string>& texts,
    int64_t dim
) {
    TORCH_CHECK(dim > 0, "encode_utf8_positional_sdr_batch_cpp requires dim > 0");
    const int64_t batch = static_cast<int64_t>(texts.size());
    auto out = torch::zeros({batch, dim}, torch::TensorOptions().dtype(torch::kFloat32));
    if (batch == 0) {
        return out;
    }

    float* out_ptr = out.data_ptr<float>();
    const uint64_t udim = static_cast<uint64_t>(dim);

    {
        py::gil_scoped_release release;
        at::parallel_for(0, batch, 8, [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const std::string& s = texts[static_cast<size_t>(idx)];
                const uint8_t* raw = reinterpret_cast<const uint8_t*>(s.data());
                const int64_t n = static_cast<int64_t>(s.size());
                if (n <= 0) continue;

                float* row = out_ptr + idx * dim;
                for (int64_t i = 0; i < n; ++i) {
                    const uint64_t band = static_cast<uint64_t>(std::min<int64_t>(2, (i * 3) / n));
                    const uint64_t b0 = raw[i];
                    row[(b0 * 131ULL + band * 1009ULL) % udim] += 0.6f;

                    if (i + 1 < n) {
                        const uint64_t bg = (b0 << 8) | static_cast<uint64_t>(raw[i + 1]);
                        row[(bg * 2654435761ULL + band * 4099ULL) % udim] += 1.4f;
                    }
                    if (i + 2 < n) {
                        const uint64_t tg = (b0 << 16)
                                          | (static_cast<uint64_t>(raw[i + 1]) << 8)
                                          | static_cast<uint64_t>(raw[i + 2]);
                        row[(tg * 40503ULL + band * 8191ULL) % udim] += 2.2f;
                    }
                }

                // L2 normalize matching F.normalize(v, dim=0, eps=1e-6)
                double norm_sq = 0.0;
                for (int64_t d = 0; d < dim; ++d) {
                    double val = static_cast<double>(row[d]);
                    norm_sq += val * val;
                }
                float inv_n = 1.0f / std::max(1e-6f, static_cast<float>(std::sqrt(norm_sq)));
                for (int64_t d = 0; d < dim; ++d) {
                    row[d] *= inv_n;
                }
            }
        });
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> pack_utf8_sequences_cpp(
    const std::vector<std::string>& texts,
    int64_t max_seq_len,
    int64_t bos_id,
    int64_t eos_id,
    int64_t pad_id,
    bool pin_memory
) {
    TORCH_CHECK(max_seq_len >= 4, "pack_utf8_sequences_cpp requires max_seq_len >= 4");
    const int64_t n_texts = static_cast<int64_t>(texts.size());

    struct DocEntry {
        int64_t text_idx;
        int64_t len;  // length including BOS + bytes + EOS (capped to max_seq_len)
    };

    std::vector<std::vector<int64_t>> rows_tokens;
    std::vector<std::vector<int32_t>> rows_doc_ids;
    std::vector<std::vector<int64_t>> rows_targets;
    std::vector<int64_t> row_first_text_idx;

    {
        py::gil_scoped_release release;
        std::vector<int64_t> cur_tok;
        std::vector<int32_t> cur_doc;
        std::vector<int64_t> cur_tgt;
        cur_tok.reserve(static_cast<size_t>(max_seq_len));
        cur_doc.reserve(static_cast<size_t>(max_seq_len));
        cur_tgt.reserve(static_cast<size_t>(max_seq_len));
        int32_t doc_counter = 1;
        int64_t first_idx = -1;

        auto flush_row = [&]() {
            if (cur_tok.empty()) return;
            rows_tokens.push_back(std::move(cur_tok));
            rows_doc_ids.push_back(std::move(cur_doc));
            rows_targets.push_back(std::move(cur_tgt));
            row_first_text_idx.push_back(first_idx);
            cur_tok.clear();
            cur_doc.clear();
            cur_tgt.clear();
            cur_tok.reserve(static_cast<size_t>(max_seq_len));
            cur_doc.reserve(static_cast<size_t>(max_seq_len));
            cur_tgt.reserve(static_cast<size_t>(max_seq_len));
            doc_counter = 1;
            first_idx = -1;
        };

        for (int64_t ti = 0; ti < n_texts; ++ti) {
            const std::string& s = texts[static_cast<size_t>(ti)];
            if (s.empty()) continue;
            int64_t max_bytes = max_seq_len - 2;
            int64_t b_len = std::min<int64_t>(static_cast<int64_t>(s.size()), max_bytes);
            int64_t need = b_len + 2;  // [BOS, b_0..b_{k-1}, EOS]

            if (!cur_tok.empty() && static_cast<int64_t>(cur_tok.size()) + need > max_seq_len) {
                flush_row();
            }
            if (first_idx < 0) first_idx = ti;

            // Append [BOS, bytes..., EOS] with shifted next-byte targets.
            // Crucially: target at EOS position is PAD (ignored in CE loss) so there is ZERO
            // cross-document prediction from doc_k's EOS to doc_{k+1}'s BOS!
            const uint8_t* raw = reinterpret_cast<const uint8_t*>(s.data());
            int32_t did = doc_counter++;

            cur_tok.push_back(bos_id);
            cur_doc.push_back(did);
            cur_tgt.push_back(b_len > 0 ? static_cast<int64_t>(raw[0]) : eos_id);

            for (int64_t j = 0; j < b_len; ++j) {
                cur_tok.push_back(static_cast<int64_t>(raw[j]));
                cur_doc.push_back(did);
                cur_tgt.push_back((j + 1 < b_len) ? static_cast<int64_t>(raw[j + 1]) : eos_id);
            }

            cur_tok.push_back(eos_id);
            cur_doc.push_back(did);
            cur_tgt.push_back(pad_id);  // NEVER predict next document's BOS!
        }
        flush_row();
    }

    const int64_t n_rows = static_cast<int64_t>(rows_tokens.size());
    int64_t max_used = 1;
    for (int64_t r = 0; r < n_rows; ++r) {
        max_used = std::max<int64_t>(max_used, static_cast<int64_t>(rows_tokens[static_cast<size_t>(r)].size()));
    }
    const int64_t seq_len = std::min<int64_t>(max_seq_len, max_used);

    bool use_pin = pin_memory && torch::cuda::is_available();
    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).pinned_memory(use_pin);
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(use_pin);

    auto input_ids = torch::full({n_rows, seq_len}, pad_id, i64_opts);
    auto target_ids = torch::full({n_rows, seq_len}, pad_id, i64_opts);
    auto doc_ids = torch::zeros({n_rows, seq_len}, i32_opts);
    auto valid_mask = torch::zeros({n_rows, seq_len}, torch::TensorOptions().dtype(torch::kBool).pinned_memory(use_pin));

    if (n_rows > 0) {
        int64_t* in_p = input_ids.data_ptr<int64_t>();
        int64_t* tgt_p = target_ids.data_ptr<int64_t>();
        int32_t* doc_p = doc_ids.data_ptr<int32_t>();
        bool* val_p = valid_mask.data_ptr<bool>();

        py::gil_scoped_release release;
        at::parallel_for(0, n_rows, 8, [&](int64_t begin, int64_t end) {
            for (int64_t r = begin; r < end; ++r) {
                const auto& rt = rows_tokens[static_cast<size_t>(r)];
                const auto& rd = rows_doc_ids[static_cast<size_t>(r)];
                const auto& ry = rows_targets[static_cast<size_t>(r)];
                int64_t k = std::min<int64_t>(seq_len, static_cast<int64_t>(rt.size()));
                std::memcpy(in_p + r * seq_len, rt.data(), static_cast<size_t>(k) * sizeof(int64_t));
                std::memcpy(tgt_p + r * seq_len, ry.data(), static_cast<size_t>(k) * sizeof(int64_t));
                std::memcpy(doc_p + r * seq_len, rd.data(), static_cast<size_t>(k) * sizeof(int32_t));
                std::memset(val_p + r * seq_len, 1, static_cast<size_t>(k));
            }
        });
    }

    return {input_ids, target_ids, doc_ids, valid_mask};
}
