#pragma once

#include "core/arena.h"
#include "core/paged_kv_view.h"
#include "core/tensor.h"
#include "models/hyv3/config.h"

#include <cuda_runtime_api.h>

namespace ninfer::models::hyv3 {

// HYV3 attention primitives for one sequence. Q, K and V are contiguous BF16
// [128, heads, tokens], with 32 query heads and four key/value heads. Norm weights
// are FP32 [128]. The caller owns all storage and orders these operations on stream.
void prepare_qk(const TextConfig& config, const Tensor& positions, const Tensor& q,
                const Tensor& k, const Tensor& q_norm, const Tensor& k_norm,
                Tensor& normalized_q, Tensor& normalized_k, cudaStream_t stream);

// Store prepared keys and raw values in the D128 BF16 or INT8-G64 paged cache, then
// read causal attention output for the same positions.
void d128_attention_step(const TextConfig& config, const Tensor& positions,
                         const Tensor& normalized_q, const Tensor& normalized_k,
                         const Tensor& value, PagedKVLayerView cache, std::uint32_t visible_keys,
                         WorkspaceArena& workspace, Tensor& out,
                         cudaStream_t stream);

} // namespace ninfer::models::hyv3
