#include "ninfer/ops/kv_cache_append.h"

#include "ops/kv_cache/append/launch.h"
#include "ops/kv_cache/full_view.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kHeadDim       = 128;
constexpr const char* kAppendOp       = "kv_cache_append";
constexpr const char* kPrefixAppendOp = "kv_cache_append_prefix";

void require_shape(const Tensor& tensor, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* op, const char* name) {
    if (tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 || tensor.ne[3] != n3) {
        throw std::invalid_argument(std::string(op) + ": invalid shape for " + name);
    }
}

void require_contiguous_nonnull(const Tensor& tensor, const char* op, const char* name) {
    if (!tensor.is_contiguous() || tensor.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name +
                                    " must be contiguous and non-null");
    }
}

void require_vector_aligned(const Tensor& tensor, const char* name) {
    require_contiguous_nonnull(tensor, kPrefixAppendOp, name);
    if ((reinterpret_cast<std::uintptr_t>(tensor.data) & 15u) != 0u) {
        throw std::invalid_argument("kv_cache_append_prefix: " + std::string(name) +
                                    " must be 16-byte aligned");
    }
}

detail::KVCacheAppendPrefixPlan validate_inputs(const Tensor& k, const Tensor& v,
                                                const Tensor& positions, const Tensor& counts,
                                                const Tensor& selectors,
                                                KVCacheAppendPrefixExecutionEnvelope envelope) {
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("kv_cache_append_prefix: k/v must be BF16");
    }
    if (positions.dtype != DType::I32 || counts.dtype != DType::I32 ||
        selectors.dtype != DType::I32) {
        throw std::invalid_argument(
            "kv_cache_append_prefix: positions/counts/selectors must be I32");
    }
    const std::int32_t tokens = k.ne[2];
    const std::int32_t batch  = k.ne[3];
    if (tokens < 1) { throw std::invalid_argument("kv_cache_append_prefix: T must be positive"); }
    if (batch < 1 || batch > 8) {
        throw std::invalid_argument("kv_cache_append_prefix: B must be 1..8");
    }
    const std::int32_t heads = k.ne[1];
    if (heads != 2 && heads != 4 && heads != 8) {
        throw std::invalid_argument("kv_cache_append_prefix: KV heads must be 2, 4 or 8");
    }
    require_shape(k, kHeadDim, heads, tokens, batch, kPrefixAppendOp, "k");
    require_shape(v, kHeadDim, heads, tokens, batch, kPrefixAppendOp, "v");
    require_shape(positions, tokens, batch, 1, 1, kPrefixAppendOp, "positions");
    require_shape(counts, batch, 1, 1, 1, kPrefixAppendOp, "counts");
    require_shape(selectors, batch, 1, 1, 1, kPrefixAppendOp, "selectors");
    require_vector_aligned(k, "k");
    require_vector_aligned(v, "v");
    require_contiguous_nonnull(positions, kPrefixAppendOp, "positions");
    require_contiguous_nonnull(counts, kPrefixAppendOp, "counts");
    require_contiguous_nonnull(selectors, kPrefixAppendOp, "selectors");
    return detail::kv_cache_append_prefix_resolve_plan(tokens, envelope);
}

void validate_paged_cache(const PagedKVBatchLayerView& cache,
                          KVCacheAppendPrefixExecutionEnvelope envelope, std::int32_t heads) {
    if (cache.storage != KvCacheStorage::BFloat16 || cache.num_kv_heads != heads ||
        cache.head_dim != kHeadDim || cache.k_pages.ne[2] <= 0 ||
        cache.k_pages.ne[2] != cache.v_pages.ne[2] || cache.block_tables.ne[0] <= 0 ||
        envelope.max_count >
            static_cast<std::uint32_t>(cache.block_tables.ne[0]) * kPagedKVPageSize) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid paged cache");
    }
    const std::int32_t physical_pages = cache.k_pages.ne[2];
    if (cache.k_pages.dtype != DType::BF16 || cache.v_pages.dtype != DType::BF16 ||
        cache.k_pages.ne[0] != kHeadDim || cache.k_pages.ne[1] != kPagedKVPageSize ||
        cache.k_pages.ne[3] != heads || cache.v_pages.ne[0] != kHeadDim ||
        cache.v_pages.ne[1] != kPagedKVPageSize || cache.v_pages.ne[2] != physical_pages ||
        cache.v_pages.ne[3] != heads || cache.k_scale_pages.data != nullptr ||
        cache.v_scale_pages.data != nullptr || cache.block_tables.dtype != DType::I32 ||
        cache.block_tables.ne[1] <= 0 || cache.block_tables.ne[2] != 1 ||
        cache.block_tables.ne[3] != 1) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid paged cache tensors");
    }
    require_vector_aligned(cache.k_pages, "cache k pages");
    require_vector_aligned(cache.v_pages, "cache v pages");
    require_contiguous_nonnull(cache.block_tables, kPrefixAppendOp, "cache block tables");
}

void validate_cyclic_cache(const CyclicKVCacheLayerView& cache,
                           KVCacheAppendPrefixExecutionEnvelope envelope, std::int32_t heads) {
    const bool registered_capacity =
        cache.capacity == 2048 || cache.capacity == 4096 || cache.capacity == 8192;
    if (cache.num_kv_heads != heads || cache.head_dim != kHeadDim || !registered_capacity ||
        cache.padded_capacity < cache.capacity ||
        cache.padded_capacity >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        envelope.max_count > cache.capacity) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid cyclic cache");
    }
    const auto padded = static_cast<std::int32_t>(cache.padded_capacity);
    if (cache.k.dtype != DType::BF16 || cache.v.dtype != DType::BF16 || cache.k.ne[0] != kHeadDim ||
        cache.k.ne[1] != padded || cache.k.ne[2] != heads || cache.v.ne[0] != kHeadDim ||
        cache.v.ne[1] != padded || cache.v.ne[2] != heads || cache.v.ne[3] != cache.lane_capacity ||
        cache.lane_capacity <= 0 || cache.k.ne[3] != cache.lane_capacity) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid cyclic cache tensors");
    }
    require_vector_aligned(cache.k, "cache k");
    require_vector_aligned(cache.v, "cache v");
}

} // namespace

void kv_cache_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                     PagedKVLayerView cache, cudaStream_t stream) {
    const auto input_type = cache.storage == KvCacheStorage::Float16 ? DType::FP32 : DType::BF16;
    if (k.dtype != input_type || v.dtype != input_type) {
        throw std::invalid_argument(
            "kv_cache_append: FP16 cache reads FP32 k/v; other caches read BF16");
    }
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument("kv_cache_append: positions must be I32");
    }
    const std::int32_t kv_heads = k.ne[1];
    if (kv_heads < 1 || kv_heads > 4) {
        throw std::invalid_argument("kv_cache_append: unsupported KV head geometry");
    }
    const std::int32_t tokens = k.ne[2];
    if (tokens <= 0) { throw std::invalid_argument("kv_cache_append: T must be positive"); }
    const auto head_dim = cache.head_dim;
    require_shape(k, head_dim, kv_heads, tokens, 1, kAppendOp, "k");
    require_shape(v, head_dim, kv_heads, tokens, 1, kAppendOp, "v");
    require_shape(positions, tokens, 1, 1, 1, kAppendOp, "positions");
    require_contiguous_nonnull(k, kAppendOp, "k");
    require_contiguous_nonnull(v, kAppendOp, "v");
    require_contiguous_nonnull(positions, kAppendOp, "positions");
    const std::uint32_t capacity = detail::validate_full_kv_view(cache, kv_heads, kAppendOp);
    if (static_cast<std::uint32_t>(tokens) > capacity) {
        throw std::invalid_argument("kv_cache_append: T exceeds cache capacity");
    }
    detail::kv_cache_append_launch(k, v, positions, cache, stream);
}

void kv_cache_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                     const Tensor& valid_columns, const Tensor& table_rows,
                     PagedKVBatchLayerView cache, cudaStream_t stream) {
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("kv_cache_append: batched k/v must be BF16");
    }
    if (positions.dtype != DType::I32 || table_rows.dtype != DType::I32 ||
        (valid_columns.data != nullptr && valid_columns.dtype != DType::I32)) {
        throw std::invalid_argument("kv_cache_append: positions/table rows/valid columns are I32");
    }
    const std::int32_t kv_heads = k.ne[1];
    if (kv_heads < 1 || kv_heads > 4) {
        throw std::invalid_argument("kv_cache_append: unsupported KV head geometry");
    }
    const std::int32_t width = k.ne[2];
    const std::int32_t batch = k.ne[3];
    if (width <= 0 || batch <= 0) {
        throw std::invalid_argument("kv_cache_append: W and B must be positive");
    }
    const auto head_dim = cache.head_dim;
    require_shape(k, head_dim, kv_heads, width, batch, kAppendOp, "k");
    require_shape(v, head_dim, kv_heads, width, batch, kAppendOp, "v");
    require_shape(positions, width, batch, 1, 1, kAppendOp, "positions");
    require_shape(table_rows, batch, 1, 1, 1, kAppendOp, "table rows");
    require_contiguous_nonnull(k, kAppendOp, "k");
    require_contiguous_nonnull(v, kAppendOp, "v");
    require_contiguous_nonnull(positions, kAppendOp, "positions");
    require_contiguous_nonnull(table_rows, kAppendOp, "table rows");
    if (valid_columns.data != nullptr) {
        require_shape(valid_columns, batch, 1, 1, 1, kAppendOp, "valid columns");
        require_contiguous_nonnull(valid_columns, kAppendOp, "valid columns");
    }
    if (static_cast<std::uint32_t>(width) > detail::validate_full_kv_view(cache, kv_heads, kAppendOp)) {
        throw std::invalid_argument("kv_cache_append: W exceeds cache capacity");
    }
    detail::kv_cache_append_batch_launch(k, v, positions, valid_columns, table_rows, cache,
                                         stream);
}

void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, const Tensor& table_rows,
                            KVCacheAppendPrefixExecutionEnvelope envelope,
                            PagedKVBatchLayerView cache, cudaStream_t stream) {
    const auto plan = validate_inputs(k, v, positions, counts, table_rows, envelope);
    validate_paged_cache(cache, envelope, k.ne[1]);
    detail::kv_cache_append_prefix_launch(k, v, positions, counts, table_rows, cache, plan, stream);
}

void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, const Tensor& lanes,
                            KVCacheAppendPrefixExecutionEnvelope envelope,
                            CyclicKVCacheLayerView cache, cudaStream_t stream) {
    const auto plan = validate_inputs(k, v, positions, counts, lanes, envelope);
    validate_cyclic_cache(cache, envelope, k.ne[1]);
    detail::kv_cache_append_prefix_launch(k, v, positions, counts, lanes, cache, plan, stream);
}

} // namespace ninfer::ops
