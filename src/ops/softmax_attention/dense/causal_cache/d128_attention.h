#pragma once

#include "ninfer/ops/softmax_attention_envelope.h"
#include "core/arena.h"
#include "core/paged_kv_page.h"
#include "ops/common/math.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer {
struct PagedKVBatchLayerView;
}

namespace ninfer::ops::detail {

// Narrow queries split the key axis to expose enough blocks. A larger graph envelope can
// launch empty splits but never changes how any live row is reduced. The key segments beyond
// the split cap wrap back around to split zero, keeping the scratch bounded at all lengths.
struct D128Plan {
    static constexpr int MaxSplits = 128;
    static constexpr int NarrowTokens = 16;
    static constexpr int SegmentKeys = 4 * kPagedKVPageSize;
    static constexpr int PartialFloats = 132; // 128 numerator lanes, max, sum, align to float4
    int segment_keys;
    int splits;

    static D128Plan resolve(int width, CausalAttentionExecutionEnvelope envelope) {
        const auto keys = envelope.max_visible_keys;
        if (envelope.invariant_segment_keys && width <= NarrowTokens) {
            const auto interval = envelope.invariant_segment_keys;
            if (interval % kPagedKVPageSize || interval > kCausalAttentionMaximumVisibleKeys ||
                div_up(keys, interval) > MaxSplits) {
                throw std::invalid_argument("D128 attention: invalid invariant segment length");
            }
            return {static_cast<int>(interval), static_cast<int>(div_up(keys, interval))};
        }
        if (width > NarrowTokens) return {static_cast<int>(kCausalAttentionMaximumVisibleKeys), 1};
        return {SegmentKeys, std::min(MaxSplits, div_up(static_cast<int>(keys), SegmentKeys))};
    }

    std::size_t bytes(int query_heads, int batch, int width) const {
        if (splits <= 1) return 0;
        return sizeof(float) * PartialFloats * query_heads * batch * width * splits;
    }

    static constexpr std::size_t packed_query_bytes(int query_heads, int batch) {
        return static_cast<std::size_t>(query_heads) * batch * (128 + 2 * sizeof(float));
    }
};

// The paged append Op has made all visible rows persistent before the read. For a single
// sequence a null table_rows selects row zero of the one-row view.
void causal_attention_d128_launch(const Tensor& q, const Tensor& positions,
                                  const Tensor* valid_columns, const Tensor* table_rows,
                                  float scale, const PagedKVBatchLayerView& cache,
                                  D128Plan plan, float* partial, Tensor& out, cudaStream_t stream,
                                  void* packed_query);

} // namespace ninfer::ops::detail
