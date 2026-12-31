#pragma once

#include "core/paged_kv_view.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::detail {

// Full attention appends and reads the same page-major cache. Prefix append uses a
// different, head-major view and validates that view separately.
template <typename View>
std::uint32_t validate_full_kv_view(const View& cache, std::int32_t kv_heads, const char* op) {
    constexpr bool batched = std::is_same_v<View, PagedKVBatchLayerView>;
    const auto& tables = [&]() -> const Tensor& {
        if constexpr (batched) { return cache.block_tables; }
        else { return cache.block_table; }
    }();
    if ((cache.head_dim != kD128KVCacheHeadDim && cache.head_dim != kD256KVCacheHeadDim) ||
        cache.num_kv_heads != kv_heads || (batched && cache.storage == KvCacheStorage::Float16)) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or dtype");
    }
    const auto layout = paged_kv_storage_layout(cache.storage, cache.head_dim);
    const int pages = cache.k_pages.ne[3];
    const auto capacity = static_cast<std::int64_t>(tables.ne[0]) * kPagedKVPageSize;
    if (pages <= 0 || capacity <= 0 || capacity > std::numeric_limits<std::int32_t>::max() ||
        tables.ne[1] <= 0 || (!batched && tables.ne[1] != 1) || tables.ne[2] != 1 ||
        tables.ne[3] != 1 || tables.dtype != DType::I32 || !tables.data || !tables.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache capacity or block table");
    }
    const auto check = [&](const Tensor& plane, DType dtype, int extent, const char* name) {
        if (extent == 0 && !plane.data) { return; }
        if (extent == 0 || !plane.data || plane.dtype != dtype || !plane.is_contiguous() ||
            plane.ne[0] != extent || plane.ne[1] != kPagedKVPageSize || plane.ne[2] != kv_heads ||
            plane.ne[3] != pages) {
            throw std::invalid_argument(std::string(op) + ": invalid KV cache " + name);
        }
    };
    check(cache.k_pages, layout.key.data_dtype, layout.key.data_leading_extent, "K pages");
    check(cache.v_pages, layout.value.data_dtype, layout.value.data_leading_extent, "V pages");
    check(cache.k_scale_pages, layout.key.scale_dtype, layout.key.scale_leading_extent, "K scales");
    check(cache.v_scale_pages, layout.value.scale_dtype, layout.value.scale_leading_extent, "V scales");
    return static_cast<std::uint32_t>(capacity);
}

} // namespace ninfer::ops::detail
