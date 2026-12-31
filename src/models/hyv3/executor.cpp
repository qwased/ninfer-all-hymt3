#include "models/hyv3/executor.h"

#include "core/paged_kv_storage.h"
#include "models/hyv3/qk_ops.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/softmax_attention.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::models::hyv3 {
namespace {
constexpr std::int32_t kHeadDim = 128;
constexpr std::int32_t kQueryHeads = 32;
constexpr std::int32_t kKvHeads = 4;

void require_tensor(const Tensor& tensor, const char* label, int heads, int tokens) {
    if (tensor.data == nullptr || tensor.dtype != DType::BF16 || !tensor.is_contiguous() ||
        tensor.ne[0] != kHeadDim || tensor.ne[1] != heads || tensor.ne[2] != tokens ||
        tensor.ne[3] != 1) {
        throw std::invalid_argument(std::string("HYV3 ") + label +
                                    " must be contiguous BF16 [128,heads,tokens]");
    }
}

void require_norm(const Tensor& tensor, const char* label) {
    if (tensor.data == nullptr || tensor.dtype != DType::FP32 || !tensor.is_contiguous() ||
        tensor.ne[0] != kHeadDim || tensor.ne[1] != 1 || tensor.ne[2] != 1 || tensor.ne[3] != 1) {
        throw std::invalid_argument(std::string("HYV3 ") + label + " must be FP32 [128]");
    }
}

void validate_config(const TextConfig& config) {
    if (config.head_dim != kHeadDim || config.num_attention_heads != kQueryHeads ||
        config.num_key_value_heads != kKvHeads) {
        throw std::invalid_argument("HYV3 D128 attention requires 32 query and 4 KV heads");
    }
}

void require_positions(const Tensor& positions) {
    if (positions.data == nullptr || positions.dtype != DType::I32 || !positions.is_contiguous() ||
        positions.ne[0] <= 0 || positions.ne[1] != 1 || positions.ne[2] != 1 ||
        positions.ne[3] != 1) {
        throw std::invalid_argument("HYV3 positions must be contiguous I32 [tokens]");
    }
}
} // namespace

void prepare_qk(const TextConfig& config, const Tensor& positions, const Tensor& q,
                const Tensor& k, const Tensor& q_norm, const Tensor& k_norm,
                Tensor& normalized_q, Tensor& normalized_k, cudaStream_t stream) {
    validate_config(config);
    require_positions(positions);
    const int tokens = positions.ne[0];
    require_tensor(q, "query", kQueryHeads, tokens);
    require_tensor(k, "key", kKvHeads, tokens);
    require_tensor(normalized_q, "normalized query", kQueryHeads, tokens);
    require_tensor(normalized_k, "normalized key", kKvHeads, tokens);
    require_norm(q_norm, "query norm");
    require_norm(k_norm, "key norm");

    // The norm of both projections and the rotation that follows them are row-local, so they run
    // as one launch.
    prepare_qk_rows(positions, config.rms_norm_eps, config.rope_theta, q, k, q_norm, k_norm,
                    normalized_q, normalized_k, stream);
}
void d128_attention_step(const TextConfig& config, const Tensor& positions,
                         const Tensor& normalized_q, const Tensor& normalized_k,
                         const Tensor& value, PagedKVLayerView cache, std::uint32_t visible_keys,
                         WorkspaceArena& workspace, Tensor& out,
                         cudaStream_t stream) {
    validate_config(config);
    require_positions(positions);
    const int tokens = positions.ne[0];
    require_tensor(normalized_q, "normalized query", kQueryHeads, tokens);
    require_tensor(normalized_k, "normalized key", kKvHeads, tokens);
    require_tensor(value, "value", kKvHeads, tokens);
    require_tensor(out, "attention output", kQueryHeads, tokens);
    if (cache.head_dim != kHeadDim || cache.num_kv_heads != kKvHeads ||
        (cache.storage != KvCacheStorage::Int8Group64 && cache.storage != KvCacheStorage::BFloat16)) {
        throw std::invalid_argument("HYV3 attention requires D128 BF16 or INT8-G64 paged KV storage");
    }

    ops::kv_cache_append(normalized_k, value, positions, cache, stream);
    ops::causal_softmax_attention_cached(normalized_q, positions, {kHeadDim, kQueryHeads, kKvHeads},
                                          1.0F / std::sqrt(float(kHeadDim)), cache,
                                          {visible_keys, visible_keys}, workspace, out, stream);
}
} // namespace ninfer::models::hyv3
