#pragma once

// The block-wide body of moe_sort_routes: count, bounds, active lists and tile lists, then the
// pairs placed by expert. ggml_bridge.cu's moe_sort_kernel<Threads> and the HYV3 fused
// route+sort kernel both call it, so the grouping has one implementation. All prefix sums are
// exact integers and every list is written in ascending expert order, so the block width changes
// neither the arrays nor their values.

#include <cub/block/block_scan.cuh>

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::gguf::detail {

// MoeRouting lists the matrix kernel's work for each of the column tiles (kMatrixColumnTiles).
inline constexpr int kMoeTileWidths = 4;

template <int Threads, bool MatrixTiles = true>
__device__ __forceinline__ void moe_sort_body(
    const std::int32_t* __restrict__ ids, int pairs, int experts,
    std::int32_t* __restrict__ bounds, std::int32_t* __restrict__ sorted,
    std::int32_t* __restrict__ active, std::int32_t* __restrict__ active_count,
    std::int32_t* __restrict__ tile_count, std::int32_t* __restrict__ tiles, int tile_capacity,
    int vector_pairs, std::int32_t* __restrict__ small_active,
    std::int32_t* __restrict__ small_count, std::int32_t* __restrict__ large_tile_count,
    std::int32_t* __restrict__ large_tiles) {
    extern __shared__ int shared[];
    const bool split = small_active != nullptr; // uniform over the block
    int* count  = shared;
    int* cursor = shared + experts;
    for (int e = threadIdx.x; e < experts; e += Threads) { count[e] = 0; }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += Threads) {
        const int e = ids[p];
        if (e >= 0 && e < experts) { atomicAdd(count + e, 1); }
    }
    __syncthreads();
    // Each thread owns a run of consecutive experts; two block scans give every run its first
    // pair and its first active slot.
    using Scan = cub::BlockScan<int, Threads>;
    __shared__ typename Scan::TempStorage scan;
    const int per   = (experts + Threads - 1) / Threads;
    const int first = threadIdx.x * per;
    const auto small = [&](int e) { return count[e] != 0 && count[e] <= vector_pairs; };
    int owned = 0, used = 0, few = 0;
    for (int e = first; e < min(first + per, experts); ++e) {
        owned += count[e];
        used += count[e] != 0;
        few += split && small(e);
    }
    int run = 0, listed = 0, listed_total = 0, small_at = 0, small_total = 0;
    Scan(scan).ExclusiveSum(owned, run);
    __syncthreads();
    Scan(scan).ExclusiveSum(used, listed, listed_total);
    if (split) {
        __syncthreads();
        Scan(scan).ExclusiveSum(few, small_at, small_total);
    }
    for (int e = first; e < min(first + per, experts); ++e) {
        bounds[e] = run;
        cursor[e] = run;
        run += count[e];
        if (count[e] != 0) { active[listed++] = e; }
        if (split && small(e)) { small_active[small_at++] = e; }
    }
    if (threadIdx.x == Threads - 1) {
        bounds[experts] = run;
        *active_count   = listed_total;
        if (split) { *small_count = small_total; }
    }
    // Each width's tiles: a scan over the runs of how many tiles their experts' pairs fill.
#pragma unroll 1
    for (int w = 0; w < (MatrixTiles ? kMoeTileWidths : 0); ++w) {
        const int width = 16 << w;
        int filled = 0, large = 0;
        for (int e = first; e < min(first + per, experts); ++e) {
            const int n = (count[e] + width - 1) / width;
            filled += n;
            large += split && count[e] > vector_pairs ? n : 0;
        }
        int at = 0, total = 0;
        __syncthreads();
        Scan(scan).ExclusiveSum(filled, at, total);
        std::int32_t* list = tiles + std::int64_t(w) * tile_capacity;
        for (int e = first; e < min(first + per, experts); ++e) {
            for (int tile = 0; tile * width < count[e]; ++tile) { list[at++] = e | tile << 16; }
        }
        if (threadIdx.x == Threads - 1) { tile_count[w] = total; }
        if (split) {
            int large_at = 0, large_total = 0;
            __syncthreads();
            Scan(scan).ExclusiveSum(large, large_at, large_total);
            std::int32_t* large_list = large_tiles + std::int64_t(w) * tile_capacity;
            for (int e = first; e < min(first + per, experts); ++e) {
                if (count[e] <= vector_pairs) { continue; }
                for (int tile = 0; tile * width < count[e]; ++tile) {
                    large_list[large_at++] = e | tile << 16;
                }
            }
            if (threadIdx.x == Threads - 1) { large_tile_count[w] = large_total; }
        }
    }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += Threads) {
        const int e = ids[p];
        if (e >= 0 && e < experts) { sorted[atomicAdd(cursor + e, 1)] = p; }
    }
    // Positions past the kept pairs name pair 0, so a consumer that reads every position (the
    // matrix activation's gather) reads a real column.
    for (int p = bounds[experts] + threadIdx.x; p < pairs; p += Threads) { sorted[p] = 0; }
}

} // namespace ninfer::ops::gguf::detail
